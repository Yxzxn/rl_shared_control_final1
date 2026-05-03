#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import csv
import glob
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

# Avoid repeated Matplotlib cache init contention in multiprocessing workers.
_MPL_CFG = "/tmp/mplconfig_subtrain3_reward_landscape"
os.makedirs(_MPL_CFG, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPL_CFG)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

CKPT_RE = re.compile(r"model_step_(\d+)\.pth$")
ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from model.network import SharedControlNet


def _safe_int(x, d=0):
    try:
        return int(float(x))
    except Exception:
        return int(d)


def _safe_float(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return float(d)


@dataclass
class CkptMatch:
    requested_step: int
    actual_step: int
    path: Path


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage2 task B: reward credit landscape (read-only)")
    p.add_argument("--runtime-dir", required=True)
    p.add_argument("--stage1-per-decision", required=True)
    p.add_argument("--oracle-trace", required=True)
    p.add_argument("--checkpoints", nargs="+", type=int, default=[12500000, 18700000, 25000000])
    p.add_argument("--states-per-ckpt", type=int, default=200)
    p.add_argument("--grid-nh", type=int, default=25)
    p.add_argument("--grid-nr", type=int, default=25)
    p.add_argument("--h-min", type=float, default=0.5)
    p.add_argument("--h-max", type=float, default=5.0)
    p.add_argument("--r-min", type=float, default=0.1)
    p.add_argument("--r-max", type=float, default=3.5)
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--oracle-eps", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=20260503)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--progress-every", type=int, default=10)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _collect_ckpts(runtime: Path) -> List[Tuple[int, Path]]:
    out = []
    for p in sorted(glob.glob(str(runtime / "checkpoints" / "model_step_*.pth"))):
        m = CKPT_RE.search(p)
        if m:
            out.append((int(m.group(1)), Path(p)))
    return out


def _nearest(available: List[Tuple[int, Path]], req: int) -> CkptMatch:
    if not available:
        raise RuntimeError("no checkpoints found")
    s, p = min(available, key=lambda x: abs(x[0] - req))
    return CkptMatch(req, s, p)


def _read_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: List[dict], fields: Sequence[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields))
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_cfg(runtime: Path) -> dict:
    with open(runtime / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_bank_indices(bank_dir: Path, target_indices: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
    with open(bank_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    target = sorted(set(int(x) for x in target_indices))
    target_set = set(target)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in target if cursor <= g < (cursor + cnt)]
        if not local:
            cursor += cnt
            continue
        with np.load(bank_dir / str(s.get("file")), allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
            tc = np.asarray(d["human_traj_concat"], dtype=np.float32)
            to = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            tl = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                gi = int(cursor + li)
                off = int(to[li]); ln = int(tl[li])
                tr = np.asarray(tc[off:off + ln], dtype=np.float32)
                out[gi] = {
                    "map": np.asarray(maps[li], dtype=np.uint8).copy(),
                    "inflated_map": np.asarray(inflated[li], dtype=np.uint8).copy(),
                    "human_traj": tr.copy(),
                }
        cursor += cnt
    miss = sorted(target_set - set(out.keys()))
    if miss:
        raise RuntimeError(f"missing map ids in bank: {miss[:8]} total={len(miss)}")
    return out


def _inject(env: SharedEnv, sample: Dict[str, np.ndarray]):
    env.use_disk_map_bank = False
    env.map_pool = [{
        "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
        "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
        "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
    }]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    return env.reset()


def _build_policy(cfg: dict, ckpt: Path, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=int(cfg["env"]["H_h"]), plan_len=int(cfg["env"]["H_r"]))
    net.to(device)
    st = torch.load(str(ckpt), map_location=device)
    if isinstance(st, dict) and "net" in st:
        net.load_state_dict(st["net"])
    else:
        net.load_state_dict(st)
    net.eval()
    return net


def _policy_out(net: SharedControlNet, s_map: np.ndarray, s_vec: np.ndarray, device: torch.device) -> Dict[str, float]:
    mt = torch.as_tensor(s_map, dtype=torch.float32, device=device).unsqueeze(0)
    vt = torch.as_tensor(s_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, _, _ = net(mt, vt)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        p = float(probs[1].item())
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        hr = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        h = float(torch.clamp(hr[0], 0.5, 5.0).item())
        r = float(torch.clamp(hr[1], 0.1, 3.5).item())
    return {
        "prob": p,
        "a": int(p > 0.5),
        "h": h,
        "r": r,
    }


def _eval_action_with_followup(
    env: SharedEnv,
    net: SharedControlNet,
    device: torch.device,
    decision_interval: int,
    gamma: float,
    horizon: int,
    action_d: int,
    h: float,
    r: float,
    w1: float,
    w2: float,
):
    s_map, s_vec, r1, done, info, _, _ = env.rollout_decision(
        action_d=int(action_d),
        h=float(h),
        r=float(r),
        decision_interval=int(decision_interval),
        light_inner_reward=False,
        return_state=True,
    )
    r_task = float(info.get("r_task", 0.0))
    r_term = float(info.get("r_term", 0.0))
    r_reg = float(info.get("r_reg", 0.0))
    R1_task = float(w1 * r_task)
    R1_term = float(w2 * r_term)
    R1_reg = float(r_reg)
    G = float(r1)

    next_decision_replan = -1
    if not done:
        po_n = _policy_out(net, s_map, s_vec, device)
        next_decision_replan = int(po_n["a"])

    for t in range(int(horizon)):
        if done:
            break
        po = _policy_out(net, s_map, s_vec, device)
        s_map, s_vec, rr, done, _info2, _, _ = env.rollout_decision(
            action_d=int(po["a"]),
            h=float(po["h"]),
            r=float(po["r"]),
            decision_interval=int(decision_interval),
            light_inner_reward=False,
            return_state=True,
        )
        G += float((gamma ** (t + 1)) * rr)

    return {
        "R1_total": float(r1),
        "R1_task": float(R1_task),
        "R1_term": float(R1_term),
        "R1_reg": float(R1_reg),
        "G_total": float(G),
        f"G{int(horizon)}_total": float(G),
        "invalid": int(info.get("invalid_trigger", 0)),
        "replan_success": int(info.get("replan_success", 0)),
        "next_decision_replan": int(next_decision_replan),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    if np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _plot_heat(M: np.ndarray, h_grid: np.ndarray, r_grid: np.ndarray, out: Path, title: str, markers: Dict[str, Tuple[float, float]]):
    plt.figure(figsize=(6.8, 5.6))
    X, Y = np.meshgrid(h_grid, r_grid, indexing="xy")
    plt.pcolormesh(h_grid, r_grid, M.T, shading="nearest")
    try:
        cs = plt.contour(X, Y, M.T, colors="white", linewidths=0.8, alpha=0.9)
        plt.clabel(cs, inline=1, fontsize=7)
    except Exception:
        pass
    for k, (hx, ry) in markers.items():
        if np.isfinite(hx) and np.isfinite(ry):
            plt.scatter([hx], [ry], s=45, label=k)
    plt.xlabel("h")
    plt.ylabel("r")
    plt.title(title)
    plt.legend(loc="best", fontsize=8)
    plt.colorbar()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()


def _trace_schema(rows_trace: List[dict]) -> dict:
    if not rows_trace:
        raise RuntimeError("oracle trace is empty")
    cols = set(rows_trace[0].keys())
    improve_col = "oracle_improve" if "oracle_improve" in cols else ("med_improve" if "med_improve" in cols else None)
    if improve_col is None:
        raise RuntimeError(f"oracle trace missing improve column; headers={sorted(cols)}")
    did_col = "decision_id" if "decision_id" in cols else ("decision_idx" if "decision_idx" in cols else None)
    if did_col is None:
        raise RuntimeError(f"oracle trace missing decision column; headers={sorted(cols)}")
    h_col = "oracle_h" if "oracle_h" in cols else ("chosen_h" if "chosen_h" in cols else None)
    r_col = "oracle_r" if "oracle_r" in cols else ("chosen_r" if "chosen_r" in cols else None)
    ang_col = "oracle_angle_deg" if "oracle_angle_deg" in cols else ("chosen_angle_deg" if "chosen_angle_deg" in cols else None)
    map_col = "map_id" if "map_id" in cols else None
    gid_col = "global_idx" if "global_idx" in cols else None
    epi_col = "episode_id" if "episode_id" in cols else None
    return {
        "improve_col": improve_col,
        "decision_col": did_col,
        "h_col": h_col,
        "r_col": r_col,
        "angle_col": ang_col,
        "map_col": map_col,
        "global_col": gid_col,
        "episode_col": epi_col,
        "headers": sorted(cols),
    }


def _build_oracle_views(rows_trace: List[dict], schema: dict):
    imp_by_map: Dict[Tuple[int, int], float] = {}
    imp_by_gid: Dict[Tuple[int, int], float] = {}
    imp_by_epi: Dict[Tuple[int, int], float] = {}
    hr_by_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    hr_by_gid: Dict[Tuple[int, int], Tuple[float, float]] = {}
    hr_by_epi: Dict[Tuple[int, int], Tuple[float, float]] = {}
    ic = schema["improve_col"]
    dc = schema["decision_col"]
    hc = schema["h_col"]
    rc = schema["r_col"]
    mc = schema["map_col"]
    gc = schema["global_col"]
    ec = schema["episode_col"]

    for r in rows_trace:
        did = _safe_int(r.get(dc, -1), -1)
        if did < 0:
            continue
        imp = _safe_float(r.get(ic, 0.0), 0.0)
        hs = str(r.get(hc, "")).strip() if hc is not None else ""
        rs = str(r.get(rc, "")).strip() if rc is not None else ""
        has_hr = (hs != "" and rs != "")
        hrv = (_safe_float(hs), _safe_float(rs)) if has_hr else None

        if mc is not None:
            mv = str(r.get(mc, "")).strip()
            if mv != "":
                mid = _safe_int(mv, -1)
                if mid >= 0:
                    imp_by_map[(mid, did)] = imp
                    if has_hr:
                        hr_by_map[(mid, did)] = hrv  # type: ignore[assignment]
        if gc is not None:
            gv = str(r.get(gc, "")).strip()
            if gv != "":
                gid = _safe_int(gv, -1)
                if gid >= 0:
                    imp_by_gid[(gid, did)] = imp
                    if has_hr:
                        hr_by_gid[(gid, did)] = hrv  # type: ignore[assignment]
        if ec is not None:
            ev = str(r.get(ec, "")).strip()
            if ev != "":
                eid = _safe_int(ev, -1)
                if eid >= 0:
                    imp_by_epi[(eid, did)] = imp
                    if has_hr:
                        hr_by_epi[(eid, did)] = hrv  # type: ignore[assignment]
    return imp_by_map, imp_by_gid, imp_by_epi, hr_by_map, hr_by_gid, hr_by_epi


_G_CFG = None
_G_CKPT = None
_G_SAMPLES = None
_G_DECISION_INTERVAL = None
_G_GAMMA = None
_G_HORIZON = None
_G_W1 = None
_G_W2 = None
_G_HGRID = None
_G_RGRID = None
_G_NET = None
_G_DEVICE = None


def _worker_init(cfg, ckpt_path: str, samples, decision_interval: int, gamma: float, horizon: int, w1: float, w2: float, h_grid, r_grid):
    global _G_CFG, _G_CKPT, _G_SAMPLES, _G_DECISION_INTERVAL, _G_GAMMA, _G_HORIZON, _G_W1, _G_W2, _G_HGRID, _G_RGRID, _G_NET, _G_DEVICE
    _G_CFG = cfg
    _G_CKPT = ckpt_path
    _G_SAMPLES = samples
    _G_DECISION_INTERVAL = int(decision_interval)
    _G_GAMMA = float(gamma)
    _G_HORIZON = int(horizon)
    _G_W1 = float(w1)
    _G_W2 = float(w2)
    _G_HGRID = np.asarray(h_grid, dtype=np.float64)
    _G_RGRID = np.asarray(r_grid, dtype=np.float64)
    _G_DEVICE = torch.device("cpu")
    _G_NET = _build_policy(_G_CFG, Path(_G_CKPT), _G_DEVICE)


def _worker_eval_state(task: dict) -> dict:
    map_id = int(task["map_id"])
    decision_idx = int(task["decision_idx"])
    oimp = float(task["oracle_improve"])
    olbl = int(task["oracle_label"])

    env = SharedEnv(_G_CFG)
    s_map, s_vec = _inject(env, _G_SAMPLES[map_id])
    done = False

    for _d in range(decision_idx):
        po = _policy_out(_G_NET, s_map, s_vec, _G_DEVICE)
        s_map, s_vec, _r, done, _info, _, _ = env.rollout_decision(
            action_d=int(po["a"]), h=float(po["h"]), r=float(po["r"]),
            decision_interval=_G_DECISION_INTERVAL, light_inner_reward=False, return_state=True
        )
        if done:
            break
    if done:
        return {"ok": False, "reason": "done_before_target", "map_id": map_id, "decision_idx": decision_idx}

    po_cur = _policy_out(_G_NET, s_map, s_vec, _G_DEVICE)
    model_h, model_r = float(po_cur["h"]), float(po_cur["r"])
    model_a = int(po_cur["a"])

    env_base = copy.deepcopy(env)
    base = _eval_action_with_followup(
        env_base, _G_NET, _G_DEVICE, _G_DECISION_INTERVAL, _G_GAMMA, _G_HORIZON,
        0, model_h, model_r, _G_W1, _G_W2
    )

    nH, nR = len(_G_HGRID), len(_G_RGRID)
    dR1 = np.zeros((nH, nR), dtype=np.float64)
    dG3 = np.zeros((nH, nR), dtype=np.float64)
    inv = np.zeros((nH, nR), dtype=np.float64)

    for ih, h in enumerate(_G_HGRID):
        for ir, r in enumerate(_G_RGRID):
            env_g = copy.deepcopy(env)
            rs = _eval_action_with_followup(
                env_g, _G_NET, _G_DEVICE, _G_DECISION_INTERVAL, _G_GAMMA, _G_HORIZON,
                1, float(h), float(r), _G_W1, _G_W2
            )
            dR1[ih, ir] = float(rs["R1_total"] - base["R1_total"])
            dG3[ih, ir] = float(rs["G_total"] - base["G_total"])
            inv[ih, ir] = float(rs["invalid"])

    peak_gain = float(np.max(dG3))
    best_idx = np.unravel_index(np.argmax(dG3), dG3.shape)
    best_h = float(_G_HGRID[best_idx[0]])
    best_r = float(_G_RGRID[best_idx[1]])
    mh_idx = int(np.argmin(np.abs(_G_HGRID - model_h)))
    mr_idx = int(np.argmin(np.abs(_G_RGRID - model_r)))
    model_gain = float(dG3[mh_idx, mr_idx])
    percentile = float(np.mean(dG3 <= model_gain))
    dist = float(np.sqrt((model_h - best_h) ** 2 + (model_r - best_r) ** 2))
    corr = _corr(dR1.reshape(-1), dG3.reshape(-1))
    positive_area_ratio = float(np.mean(dG3 > 0.0))

    return {
        "ok": True,
        "map_id": map_id,
        "decision_idx": decision_idx,
        "oracle_improve": oimp,
        "oracle_label": olbl,
        "model_prob_replan": float(po_cur["prob"]),
        "model_action_d": int(model_a),
        "model_h": model_h,
        "model_r": model_r,
        "baseline_R1_total": float(base["R1_total"]),
        "baseline_G_total": float(base["G_total"]),
        "PeakGain": peak_gain,
        "PositiveAreaRatio": positive_area_ratio,
        "ModelActionPercentile": percentile,
        "DistanceToArgmax": dist,
        "Corr_R1_G3": float(corr) if np.isfinite(corr) else np.nan,
        "best_h": best_h,
        "best_r": best_r,
        "dR1": dR1,
        "dG3": dG3,
        "inv": inv,
    }


def main() -> int:
    args = _parse()
    runtime = Path(args.runtime_dir).resolve()
    stage1_pd = Path(args.stage1_per_decision).resolve()
    oracle_trace = Path(args.oracle_trace).resolve()
    out_dir = Path(args.output_dir).resolve()

    cfg = _load_cfg(runtime)
    map_bank = Path(cfg["env"]["disk_map_bank_dir"]).resolve()
    available = _collect_ckpts(runtime)
    matches = [_nearest(available, int(x)) for x in args.checkpoints]

    if args.dry_run:
        print(json.dumps({
            "runtime_dir": str(runtime),
            "map_bank_dir": str(map_bank),
            "oracle_trace": str(oracle_trace),
            "stage1_per_decision": str(stage1_pd),
            "output_dir": str(out_dir),
            "checkpoints": [{"requested": m.requested_step, "actual": m.actual_step, "path": str(m.path)} for m in matches],
            "states_per_ckpt": int(args.states_per_ckpt),
            "grid": [int(args.grid_nh), int(args.grid_nr)],
            "h_range": [float(args.h_min), float(args.h_max)],
            "r_range": [float(args.r_min), float(args.r_max)],
        }, ensure_ascii=False, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=False)
    _set_seed(int(args.seed))

    decision_interval = max(1, int(round(float(cfg["env"].get("T_decision", 0.5)) / max(float(cfg["env"].get("delta_t", 0.1)), 1e-9))))
    gamma = float(cfg.get("train", {}).get("gamma", 0.99))
    w1 = float(cfg.get("reward", {}).get("w1", 2.0))
    w2 = float(cfg.get("reward", {}).get("w2", 10.0))

    rows_pd = _read_csv(stage1_pd)
    rows_trace = _read_csv(oracle_trace)
    trace_schema = _trace_schema(rows_trace)
    imp_by_map, imp_by_gid, imp_by_epi, hr_by_map, hr_by_gid, hr_by_epi = _build_oracle_views(rows_trace, trace_schema)

    # sample cache: load only required map ids per checkpoint selection
    sample_cache: Dict[int, Dict[str, np.ndarray]] = {}

    def ensure_samples(map_ids: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
        ids = sorted({int(x) for x in map_ids if int(x) >= 0})
        miss = [x for x in ids if x not in sample_cache]
        if miss:
            sample_cache.update(_load_bank_indices(map_bank, miss))
        return {i: sample_cache[i] for i in ids if i in sample_cache}

    h_grid = np.linspace(float(args.h_min), float(args.h_max), int(args.grid_nh), dtype=np.float64)
    r_grid = np.linspace(float(args.r_min), float(args.r_max), int(args.grid_nr), dtype=np.float64)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_state_rows: List[dict] = []
    bestgain_compare_rows: List[dict] = []
    summary_rows: List[dict] = []

    t_global0 = time.time()
    total_states_est = max(1, int(len(matches) * int(args.states_per_ckpt)))
    finished_states = 0
    progress_path = out_dir / "progress.json"

    for ck_idx, m in enumerate(matches, start=1):
        # choose candidates from stage1 deterministic can_replan rows for this checkpoint
        cand = [r for r in rows_pd if (r.get("policy_mode", "") == "deterministic"
                                       and _safe_int(r.get("checkpoint_actual_step", -1)) == int(m.actual_step)
                                       and _safe_int(r.get("can_replan", 0)) == 1)]
        if not cand:
            continue

        # detect oracle alignment key space (map_id/global_idx/episode_id)
        map_match = 0
        gid_match = 0
        epi_match = 0
        for r in cand:
            mid = _safe_int(r.get("map_id", -1), -1)
            did = _safe_int(r.get("decision_idx", -1), -1)
            eid = _safe_int(r.get("episode_id", -1), -1)
            if (mid, did) in imp_by_map:
                map_match += 1
            if (mid, did) in imp_by_gid:
                gid_match += 1
            if (eid, did) in imp_by_epi:
                epi_match += 1

        align_mode = "none"
        if map_match >= gid_match and map_match >= epi_match and map_match > 0:
            align_mode = "map_id"
            imp_view = imp_by_map
            hr_view = hr_by_map
        elif gid_match >= map_match and gid_match >= epi_match and gid_match > 0:
            align_mode = "global_idx_as_map"
            imp_view = imp_by_gid
            hr_view = hr_by_gid
        elif epi_match > 0:
            align_mode = "episode_id"
            imp_view = imp_by_epi
            hr_view = hr_by_epi
        else:
            imp_view = {}
            hr_view = {}

        for r in cand:
            mid = _safe_int(r.get("map_id", -1), -1)
            did = _safe_int(r.get("decision_idx", -1), -1)
            eid = _safe_int(r.get("episode_id", -1), -1)
            if align_mode == "map_id":
                imp = float(imp_view.get((mid, did), 0.0))
            elif align_mode == "global_idx_as_map":
                imp = float(imp_view.get((mid, did), 0.0))
            elif align_mode == "episode_id":
                imp = float(imp_view.get((eid, did), 0.0))
            else:
                imp = 0.0
            r["oracle_improve"] = imp
            r["oracle_label"] = int(imp > float(args.oracle_eps))

        pos = [r for r in cand if _safe_int(r.get("oracle_label", 0)) == 1]
        neg = [r for r in cand if _safe_int(r.get("oracle_label", 0)) == 0]
        rng = np.random.default_rng(int(args.seed) + int(m.actual_step % 997))
        rng.shuffle(pos); rng.shuffle(neg)
        half = max(1, int(args.states_per_ckpt) // 2)
        sel = pos[:half] + neg[:half]
        if len(sel) < int(args.states_per_ckpt):
            rest = [r for r in cand if r not in sel]
            rng.shuffle(rest)
            sel += rest[: (int(args.states_per_ckpt) - len(sel))]

        # accumulators
        nH, nR = len(h_grid), len(r_grid)
        A_dR1 = np.zeros((nH, nR), dtype=np.float64)
        A_dG3 = np.zeros((nH, nR), dtype=np.float64)
        A_inv = np.zeros((nH, nR), dtype=np.float64)
        A_dG3_pos = np.zeros((nH, nR), dtype=np.float64)
        A_dG3_neg = np.zeros((nH, nR), dtype=np.float64)
        cnt_all = 0
        cnt_pos = 0
        cnt_neg = 0

        model_h_list, model_r_list = [], []
        oracle_h_list, oracle_r_list = [], []
        argmax_h_list, argmax_r_list = [], []
        oracle_hr = hr_view

        tasks = []
        for rr in sel:
            map_id = _safe_int(rr.get("map_id", -1), -1)
            decision_idx = _safe_int(rr.get("decision_idx", -1), -1)
            if map_id < 0:
                continue
            tasks.append({
                "map_id": map_id,
                "decision_idx": decision_idx,
                "oracle_improve": _safe_float(rr.get("oracle_improve", 0.0)),
                "oracle_label": _safe_int(rr.get("oracle_label", 0)),
            })

        if not tasks:
            continue

        used_map_ids = sorted({int(t["map_id"]) for t in tasks})
        samples = ensure_samples(used_map_ids)
        tasks = [t for t in tasks if int(t["map_id"]) in samples]
        if not tasks:
            continue

        workers = max(1, int(args.workers))
        t_ckpt0 = time.time()
        total_tasks = len(tasks)
        done_tasks = 0

        def _emit_progress(force: bool = False):
            if (not force) and (done_tasks % max(1, int(args.progress_every)) != 0):
                return
            elapsed_ckpt = max(1e-6, time.time() - t_ckpt0)
            rate_ckpt = done_tasks / elapsed_ckpt
            remain_ckpt = max(0, total_tasks - done_tasks)
            eta_ckpt = (remain_ckpt / rate_ckpt) if rate_ckpt > 1e-9 else float("inf")
            elapsed_all = max(1e-6, time.time() - t_global0)
            done_all = finished_states + done_tasks
            rate_all = done_all / elapsed_all
            remain_all = max(0, total_states_est - done_all)
            eta_all = (remain_all / rate_all) if rate_all > 1e-9 else float("inf")
            print(
                f"[reward_landscape] ckpt={int(m.actual_step)} ({ck_idx}/{len(matches)}) "
                f"task={done_tasks}/{total_tasks} align={align_mode} "
                f"match(map/gid/epi)=({map_match}/{gid_match}/{epi_match}) "
                f"rate_ckpt={rate_ckpt:.3f} state/s eta_ckpt={eta_ckpt/60:.1f}m "
                f"rate_all={rate_all:.3f} state/s eta_all={eta_all/60:.1f}m",
                flush=True,
            )
            progress = {
                "checkpoint_index": int(ck_idx),
                "checkpoint_actual_step": int(m.actual_step),
                "align_mode": align_mode,
                "match_map": int(map_match),
                "match_gid": int(gid_match),
                "match_epi": int(epi_match),
                "tasks_done_ckpt": int(done_tasks),
                "tasks_total_ckpt": int(total_tasks),
                "states_done_global": int(done_all),
                "states_total_global": int(total_states_est),
                "rate_ckpt_state_per_sec": float(rate_ckpt),
                "eta_ckpt_sec": float(eta_ckpt),
                "rate_global_state_per_sec": float(rate_all),
                "eta_global_sec": float(eta_all),
                "updated_at_epoch": float(time.time()),
            }
            progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")

        # emit stage-start progress immediately so monitoring has deterministic feedback
        _emit_progress(force=True)

        if workers == 1:
            _worker_init(cfg, str(m.path), samples, decision_interval, gamma, int(args.horizon), w1, w2, h_grid, r_grid)
            results = []
            for t in tasks:
                results.append(_worker_eval_state(t))
                done_tasks += 1
                _emit_progress(force=False)
        else:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=min(workers, len(tasks)),
                initializer=_worker_init,
                initargs=(cfg, str(m.path), samples, decision_interval, gamma, int(args.horizon), w1, w2, h_grid, r_grid),
            ) as ex:
                futs = [ex.submit(_worker_eval_state, t) for t in tasks]
                results = []
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
                    done_tasks += 1
                    _emit_progress(force=False)
        _emit_progress(force=True)
        finished_states += total_tasks

        for sidx, res in enumerate(results):
            if not res.get("ok", False):
                continue
            map_id = int(res["map_id"])
            decision_idx = int(res["decision_idx"])
            olbl = int(res["oracle_label"])

            dR1 = np.asarray(res["dR1"], dtype=np.float64)
            dG3 = np.asarray(res["dG3"], dtype=np.float64)
            inv = np.asarray(res["inv"], dtype=np.float64)

            peak_gain = float(res["PeakGain"])
            should_replan_oracle = int(peak_gain > float(args.oracle_eps))

            per_state_rows.append({
                "checkpoint_requested_step": int(m.requested_step),
                "checkpoint_actual_step": int(m.actual_step),
                "horizon": int(args.horizon),
                "oracle_align_mode": align_mode,
                "oracle_match_count_map": int(map_match),
                "oracle_match_count_gid": int(gid_match),
                "oracle_match_count_epi": int(epi_match),
                "state_local_idx": int(sidx),
                "map_id": map_id,
                "decision_idx": decision_idx,
                "oracle_improve": float(res["oracle_improve"]),
                "oracle_label": olbl,
                "model_prob_replan": float(res["model_prob_replan"]),
                "model_action_d": int(res["model_action_d"]),
                "model_h": float(res["model_h"]),
                "model_r": float(res["model_r"]),
                "baseline_R1_total": float(res["baseline_R1_total"]),
                "baseline_G_total": float(res["baseline_G_total"]),
                "PeakGain": peak_gain,
                "PositiveAreaRatio": float(res["PositiveAreaRatio"]),
                "ModelActionPercentile": float(res["ModelActionPercentile"]),
                "DistanceToArgmax": float(res["DistanceToArgmax"]),
                "Corr_R1_G3": float(res["Corr_R1_G3"]) if np.isfinite(res["Corr_R1_G3"]) else np.nan,
                "best_h": float(res["best_h"]),
                "best_r": float(res["best_r"]),
                "should_replan_oracle": int(should_replan_oracle),
            })

            bestgain_compare_rows.append({
                "checkpoint_actual_step": int(m.actual_step),
                "map_id": map_id,
                "decision_idx": decision_idx,
                "model_action_d": int(res["model_action_d"]),
                "BestGain": peak_gain,
                "should_replan_oracle": int(should_replan_oracle),
            })

            A_dR1 += dR1
            A_dG3 += dG3
            A_inv += inv
            cnt_all += 1
            if olbl == 1:
                A_dG3_pos += dG3
                cnt_pos += 1
            else:
                A_dG3_neg += dG3
                cnt_neg += 1

            model_h_list.append(float(res["model_h"]))
            model_r_list.append(float(res["model_r"]))
            argmax_h_list.append(float(res["best_h"]))
            argmax_r_list.append(float(res["best_r"]))

            key = (map_id, decision_idx)
            if key in oracle_hr:
                oh, orr = oracle_hr[key]
                oracle_h_list.append(float(oh))
                oracle_r_list.append(float(orr))

        if cnt_all <= 0:
            continue

        M_dR1 = A_dR1 / max(cnt_all, 1)
        M_dG3 = A_dG3 / max(cnt_all, 1)
        M_gap = M_dG3 - M_dR1
        M_inv = A_inv / max(cnt_all, 1)
        M_pos = A_dG3_pos / max(cnt_pos, 1)
        M_neg = A_dG3_neg / max(cnt_neg, 1)

        markers = {
            "model_mean": (float(np.mean(model_h_list)) if model_h_list else np.nan,
                           float(np.mean(model_r_list)) if model_r_list else np.nan),
            "argmax_mean": (float(np.mean(argmax_h_list)) if argmax_h_list else np.nan,
                            float(np.mean(argmax_r_list)) if argmax_r_list else np.nan),
            "oracle_mean": (float(np.mean(oracle_h_list)) if oracle_h_list else np.nan,
                            float(np.mean(oracle_r_list)) if oracle_r_list else np.nan),
        }

        ck = int(m.actual_step)
        _plot_heat(M_dR1, h_grid, r_grid, out_dir / f"ckpt_{ck}_mean_delta_R1.png", f"ckpt {ck}: mean ΔR1", markers)
        _plot_heat(M_dG3, h_grid, r_grid, out_dir / f"ckpt_{ck}_mean_delta_G3.png", f"ckpt {ck}: mean ΔG3", markers)
        _plot_heat(M_gap, h_grid, r_grid, out_dir / f"ckpt_{ck}_credit_gap.png", f"ckpt {ck}: CreditGap", markers)
        _plot_heat(M_inv, h_grid, r_grid, out_dir / f"ckpt_{ck}_invalid_rate.png", f"ckpt {ck}: invalid rate", markers)
        _plot_heat(M_pos, h_grid, r_grid, out_dir / f"ckpt_{ck}_delta_G3_oracle_positive.png", f"ckpt {ck}: ΔG3 oracle positive", markers)
        _plot_heat(M_neg, h_grid, r_grid, out_dir / f"ckpt_{ck}_delta_G3_oracle_negative.png", f"ckpt {ck}: ΔG3 oracle negative", markers)

        # best-gain oracle classification
        rows_ck = [x for x in bestgain_compare_rows if _safe_int(x["checkpoint_actual_step"]) == ck]
        y = np.asarray([_safe_int(x["should_replan_oracle"]) for x in rows_ck], dtype=np.int32)
        yp = np.asarray([_safe_int(x["model_action_d"]) for x in rows_ck], dtype=np.int32)
        tp = int(np.sum((y == 1) & (yp == 1)))
        tn = int(np.sum((y == 0) & (yp == 0)))
        fp = int(np.sum((y == 0) & (yp == 1)))
        fn = int(np.sum((y == 1) & (yp == 0)))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)

        summary_rows.append({
            "checkpoint_requested_step": int(m.requested_step),
            "checkpoint_actual_step": int(m.actual_step),
            "horizon": int(args.horizon),
            "oracle_align_mode": align_mode,
            "oracle_match_count_map": int(map_match),
            "oracle_match_count_gid": int(gid_match),
            "oracle_match_count_epi": int(epi_match),
            "oracle_match_rate_selected": float(max(map_match, gid_match, epi_match) / max(len(cand), 1)),
            "sampled_states": int(cnt_all),
            "sampled_pos": int(cnt_pos),
            "sampled_neg": int(cnt_neg),
            "grid_nh": int(args.grid_nh),
            "grid_nr": int(args.grid_nr),
            "oracle_eps": float(args.oracle_eps),
            "peak_gain_mean": float(np.mean([_safe_float(x["PeakGain"]) for x in per_state_rows if _safe_int(x["checkpoint_actual_step"]) == ck])),
            "positive_area_ratio_mean": float(np.mean([_safe_float(x["PositiveAreaRatio"]) for x in per_state_rows if _safe_int(x["checkpoint_actual_step"]) == ck])),
            "model_action_percentile_mean": float(np.mean([_safe_float(x["ModelActionPercentile"]) for x in per_state_rows if _safe_int(x["checkpoint_actual_step"]) == ck])),
            "distance_to_argmax_mean": float(np.mean([_safe_float(x["DistanceToArgmax"]) for x in per_state_rows if _safe_int(x["checkpoint_actual_step"]) == ck])),
            "corr_R1_G3_mean": float(np.nanmean([_safe_float(x["Corr_R1_G3"], np.nan) for x in per_state_rows if _safe_int(x["checkpoint_actual_step"]) == ck])),
            "bestgain_precision": float(prec),
            "bestgain_recall": float(rec),
            "bestgain_f1": float(f1),
            "bestgain_fpr": float(fpr),
            "bestgain_fnr": float(fnr),
        })

    # outputs
    ps_fields = sorted({k for r in per_state_rows for k in r.keys()}) if per_state_rows else []
    if ps_fields:
        _write_csv(out_dir / "per_state_landscape_metrics.csv", per_state_rows, ps_fields)

    bg_fields = sorted({k for r in bestgain_compare_rows for k in r.keys()}) if bestgain_compare_rows else []
    if bg_fields:
        _write_csv(out_dir / "bestgain_oracle_compare.csv", bestgain_compare_rows, bg_fields)

    sm_fields = sorted({k for r in summary_rows for k in r.keys()}) if summary_rows else []
    if sm_fields:
        _write_csv(out_dir / "reward_landscape_summary.csv", summary_rows, sm_fields)

    notes = [
        f"sampled total states: {len(per_state_rows)}",
        f"grid: {args.grid_nh} x {args.grid_nr}",
        "CreditGap = ΔG3 - ΔR1; positive means short-horizon gains are not fully reflected by immediate decision reward.",
    ]
    (out_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "runtime_dir": str(runtime),
        "map_bank_dir": str(map_bank),
        "output_dir": str(out_dir),
        "states_evaluated": len(per_state_rows),
        "checkpoints_done": len(summary_rows),
        "summary_csv": str(out_dir / "reward_landscape_summary.csv"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
