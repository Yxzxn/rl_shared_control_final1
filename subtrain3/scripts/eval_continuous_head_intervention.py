#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import math
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

CKPT_RE = re.compile(r"model_step_(\d+)\.pth$")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from model.network import SharedControlNet


@dataclass
class CkptMatch:
    requested_step: int
    actual_step: int
    path: Path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Continuous-head intervention eval (read-only).")
    p.add_argument("--runtime-dir", required=True)
    p.add_argument("--checkpoints", nargs="+", type=int, required=True)
    p.add_argument("--num-eval-maps", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260503)
    p.add_argument("--oracle-trace", default=None)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--_single", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _load_cfg(runtime_dir: Path) -> dict:
    with open(runtime_dir / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _collect_checkpoints(runtime_dir: Path) -> List[Tuple[int, Path]]:
    ckpt_dir = runtime_dir / "checkpoints"
    out: List[Tuple[int, Path]] = []
    for p in sorted(glob.glob(str(ckpt_dir / "model_step_*.pth"))):
        m = CKPT_RE.search(p)
        if m:
            out.append((int(m.group(1)), Path(p)))
    return out


def _nearest_ckpt(available: List[Tuple[int, Path]], req: int) -> CkptMatch:
    if not available:
        raise RuntimeError("No model_step_*.pth found under runtime/checkpoints")
    step, path = min(available, key=lambda x: abs(x[0] - req))
    return CkptMatch(requested_step=req, actual_step=step, path=path)


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_bank_indices(bank_dir: Path, num_eval_maps: int, seed: int) -> List[int]:
    with open(bank_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    total = int(meta.get("total", meta.get("total_maps", 0)) or 0)
    if total <= 0:
        shards = meta.get("shards", [])
        total = int(sum(int(s.get("count", 0)) for s in shards))
    if total <= 0:
        raise RuntimeError(f"empty map bank: {bank_dir}")
    rng = np.random.default_rng(seed)
    idx = np.arange(total, dtype=np.int64)
    rng.shuffle(idx)
    k = min(int(num_eval_maps), total)
    return [int(x) for x in idx[:k]]


def _load_samples_by_global_indices(bank_dir: Path, target_indices: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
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
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                gi = int(cursor + li)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off: off + ln], dtype=np.float32)
                out[gi] = {
                    "map": np.asarray(maps[li], dtype=np.uint8).copy(),
                    "inflated_map": np.asarray(inflated[li], dtype=np.uint8).copy(),
                    "human_traj": tr.copy(),
                }
        cursor += cnt
    miss = sorted(target_set - set(out.keys()))
    if miss:
        raise RuntimeError(f"Missing global_idx in map bank: {miss[:8]} (total {len(miss)})")
    return out


def _inject_sample_and_reset(env: SharedEnv, sample: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    env.use_disk_map_bank = False
    env.map_pool = [{
        "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
        "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
        "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
    }]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    return env.reset()


def _load_policy(cfg: dict, ckpt_path: Path, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=int(cfg["env"]["H_h"]), plan_len=int(cfg["env"]["H_r"]))
    net.to(device)
    st = torch.load(str(ckpt_path), map_location=device)
    if isinstance(st, dict) and "net" in st:
        net.load_state_dict(st["net"])
    else:
        net.load_state_dict(st)
    net.eval()
    return net


def _policy_output(net: SharedControlNet, state_map: np.ndarray, state_vec: np.ndarray, device: torch.device) -> Dict[str, float]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, _, _ = net(map_t, vec_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        p_replan = float(probs[1].item())
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        hr = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        h = float(torch.clamp(hr[0], 0.5, 5.0).item())
        r = float(torch.clamp(hr[1], 0.1, 3.5).item())
    return {
        "prob_replan": p_replan,
        "action_d": int(p_replan > 0.5),
        "h": h,
        "r": r,
        "angle": float(2.0 * math.degrees(math.atan2(max(r, 1e-8), max(h, 1e-8)))),
    }


def _load_oracle_hr_map(path: Path) -> Dict[Tuple[int, int], Tuple[float, float]]:
    if not path.exists():
        return {}
    out: Dict[Tuple[int, int], Tuple[float, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            mid = int(float(row.get("global_idx", row.get("map_id", -1))))
            did = int(float(row.get("decision_idx", row.get("decision_id", -1))))
            hs = str(row.get("chosen_h", row.get("oracle_h", ""))).strip()
            rs = str(row.get("chosen_r", row.get("oracle_r", ""))).strip()
            if hs == "" or rs == "":
                continue
            out[(mid, did)] = (float(hs), float(rs))
    return out


def _safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _plot_modes(summary_rows: List[dict], key: str, out_path: Path, title: str):
    mode_order = ["R0_model", "R1_fixed_hr", "R2_oracle_hr"]
    x = np.arange(len(mode_order))
    # average over checkpoints for each mode
    vals = []
    for m in mode_order:
        ys = [float(r[key]) for r in summary_rows if r["mode"] == m]
        vals.append(_safe_mean(ys))
    plt.figure(figsize=(8, 4))
    plt.bar(x, vals)
    plt.xticks(x, mode_order, rotation=15)
    plt.title(title)
    plt.ylabel(key)
    plt.grid(axis="y", alpha=0.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def _dry_run(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    oracle_trace = Path(args.oracle_trace).resolve() if args.oracle_trace else None

    available = _collect_checkpoints(runtime_dir)
    matches = [_nearest_ckpt(available, r) for r in args.checkpoints]

    cfg = _load_cfg(runtime_dir)
    map_bank_dir = Path(cfg["env"].get("disk_map_bank_dir", "")).resolve()

    will_read = [
        str(runtime_dir / "config.yaml"),
        str(runtime_dir / "model" / "network.py"),
        str(runtime_dir / "env" / "shared_env.py"),
        str(map_bank_dir),
    ] + [str(m.path) for m in matches]
    if oracle_trace is not None:
        will_read.append(str(oracle_trace))

    will_write = [
        str(output_dir / "per_decision.csv"),
        str(output_dir / "continuous_intervention_summary.csv"),
        str(output_dir / "replan_ratio_by_mode.png"),
        str(output_dir / "eMED_by_mode.png"),
        str(output_dir / "next_replan_after_trigger_by_mode.png"),
        str(output_dir / "angle_by_mode.png"),
        str(output_dir / "summary_notes.txt"),
    ]

    print("[dry-run] eval_continuous_head_intervention")
    print(json.dumps(
        {
            "runtime_dir": str(runtime_dir),
            "map_bank_dir": str(map_bank_dir),
            "num_eval_maps": int(args.num_eval_maps),
            "seed": int(args.seed),
            "oracle_trace": str(oracle_trace) if oracle_trace else None,
            "output_dir": str(output_dir),
            "modes": ["R0_model", "R1_fixed_hr", "R2_oracle_hr"],
            "checkpoint_matches": [
                {
                    "requested_step": m.requested_step,
                    "actual_step": m.actual_step,
                    "checkpoint_path": str(m.path),
                }
                for m in matches
            ],
            "will_read": will_read,
            "will_write": will_write,
            "note": "dry-run does not execute evaluation",
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _run(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    cfg = _load_cfg(runtime_dir)
    map_bank_dir = Path(cfg["env"].get("disk_map_bank_dir", "")).resolve()
    decision_interval = max(1, int(round(float(cfg["env"].get("T_decision", 0.5)) / max(float(cfg["env"].get("delta_t", 0.1)), 1e-6))))

    available = _collect_checkpoints(runtime_dir)
    matches = [_nearest_ckpt(available, r) for r in args.checkpoints]

    workers = max(1, int(getattr(args, "workers", 1)))
    if (not args._single) and workers > 1 and len(matches) > 1:
        parts_dir = output_dir / "_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)
        py = sys.executable
        script = str(Path(__file__).resolve())
        futures: List[Tuple[int, concurrent.futures.Future]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(matches))) as ex:
            for i, m in enumerate(matches):
                sub_out = parts_dir / f"ckpt_{m.requested_step}"
                cmd = [
                    py, "-u", script,
                    "--runtime-dir", str(runtime_dir),
                    "--checkpoints", str(m.requested_step),
                    "--num-eval-maps", str(int(args.num_eval_maps)),
                    "--seed", str(int(args.seed)),
                    "--output-dir", str(sub_out),
                    "--workers", "1",
                    "--_single",
                ]
                if args.oracle_trace:
                    cmd += ["--oracle-trace", str(args.oracle_trace)]
                futures.append((i, ex.submit(subprocess.run, cmd, capture_output=True, text=True)))
            for i, f in futures:
                proc = f.result()
                if proc.returncode != 0:
                    (output_dir / f"subjob_{i}.stderr.log").write_text(proc.stderr or "", encoding="utf-8")
                    (output_dir / f"subjob_{i}.stdout.log").write_text(proc.stdout or "", encoding="utf-8")
                    raise RuntimeError(f"subjob {i} failed, see {output_dir}/subjob_{i}.stderr.log")

        per_rows: List[dict] = []
        summary_rows: List[dict] = []
        per_fields: List[str] = []
        sum_fields: List[str] = []
        for m in matches:
            sub_out = parts_dir / f"ckpt_{m.requested_step}"
            per_csv = sub_out / "per_decision.csv"
            sum_csv = sub_out / "continuous_intervention_summary.csv"
            with open(per_csv, "r", encoding="utf-8", newline="") as f:
                r = csv.DictReader(f)
                if not per_fields:
                    per_fields = list(r.fieldnames or [])
                for row in r:
                    per_rows.append(row)
            with open(sum_csv, "r", encoding="utf-8", newline="") as f:
                r = csv.DictReader(f)
                if not sum_fields:
                    sum_fields = list(r.fieldnames or [])
                for row in r:
                    summary_rows.append(row)

        _write_csv(output_dir / "per_decision.csv", per_rows, per_fields)
        _write_csv(output_dir / "continuous_intervention_summary.csv", summary_rows, sum_fields)
        _plot_modes(summary_rows, "replan_ratio", output_dir / "replan_ratio_by_mode.png", "replan ratio by mode")
        _plot_modes(summary_rows, "paper_path_eMED", output_dir / "eMED_by_mode.png", "paper_path_eMED by mode")
        _plot_modes(summary_rows, "next_decision_replan_rate_after_trigger", output_dir / "next_replan_after_trigger_by_mode.png", "next replan after trigger")
        _plot_modes(summary_rows, "angle_trig_mean", output_dir / "angle_by_mode.png", "angle by mode")
        notes = [
            "A. If R1/R2 reduce subsequent replan_ratio, small continuous intention domains likely under-improve path and feed back into discrete instability.",
            "B. If R1/R2 keep high replan_ratio, discrete head is likely over-triggering by itself.",
        ]
        (output_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")
        print(json.dumps({
            "ok": True,
            "parallel_workers": min(workers, len(matches)),
            "output_dir": str(output_dir),
            "summary_csv": str(output_dir / "continuous_intervention_summary.csv"),
            "per_decision_csv": str(output_dir / "per_decision.csv"),
            "rows_per_decision": len(per_rows),
            "rows_summary": len(summary_rows),
        }, ensure_ascii=False, indent=2))
        return 0

    map_ids = _load_bank_indices(map_bank_dir, int(args.num_eval_maps), int(args.seed))
    samples = _load_samples_by_global_indices(map_bank_dir, map_ids)

    oracle_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    if args.oracle_trace:
        oracle_map = _load_oracle_hr_map(Path(args.oracle_trace).resolve())

    _set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_rows: List[dict] = []
    summary_rows: List[dict] = []

    for m in matches:
        net = _load_policy(cfg, m.path, device)

        for mode in ["R0_model", "R1_fixed_hr", "R2_oracle_hr"]:
            env = SharedEnv(cfg)
            st = {k: [] for k in ["trig", "can", "prob", "angle", "h", "r", "emed", "next_after", "impr"]}
            missing_oracle_count = 0

            for gid in map_ids:
                s_map, s_vec = _inject_sample_and_reset(env, samples[gid])
                done = False
                decision_idx = 0
                prev_trigger = None
                max_decisions = max(1, int(cfg["env"].get("max_episode_steps", 800)) // decision_interval + 3)

                while (not done) and (decision_idx < max_decisions):
                    po = _policy_output(net, s_map, s_vec, device)
                    a_d = int(po["action_d"])
                    h_used = float(po["h"])
                    r_used = float(po["r"])
                    if mode == "R1_fixed_hr" and a_d == 1:
                        h_used, r_used = 2.0, 1.0
                    elif mode == "R2_oracle_hr" and a_d == 1:
                        k = (int(gid), int(decision_idx))
                        if k in oracle_map:
                            h_used, r_used = oracle_map[k]
                        else:
                            missing_oracle_count += 1

                    pre_emed = float(env._compute_emed_paper_local())
                    s_map, s_vec, _, done, info, _, _ = env.rollout_decision(
                        action_d=a_d,
                        h=float(h_used),
                        r=float(r_used),
                        decision_interval=decision_interval,
                        light_inner_reward=False,
                        return_state=True,
                    )
                    post_emed = float(env._compute_emed_paper_local())
                    impr = float(pre_emed - post_emed)

                    can_replan = int(info.get("can_replan", 0))
                    triggered = int(info.get("triggered", 0))
                    next_decision_replan = -1
                    if prev_trigger is not None and prev_trigger == 1:
                        next_decision_replan = int(triggered)
                        st["next_after"].append(float(next_decision_replan))

                    angle_used = float(2.0 * math.degrees(math.atan2(max(r_used, 1e-8), max(h_used, 1e-8))))
                    emed = float(info.get("eMED_paper", 0.0))
                    per_rows.append({
                        "checkpoint_requested_step": int(m.requested_step),
                        "checkpoint_actual_step": int(m.actual_step),
                        "mode": mode,
                        "map_id": int(gid),
                        "decision_idx": int(decision_idx),
                        "prob_replan": float(po["prob_replan"]),
                        "action_d": int(a_d),
                        "h_used": float(h_used),
                        "r_used": float(r_used),
                        "angle_used": float(angle_used),
                        "paper_path_eMED": emed,
                        "post_replan_eMED_improvement": float(impr),
                        "next_decision_replan": int(next_decision_replan),
                        "can_replan": int(can_replan),
                    })

                    st["trig"].append(float(triggered))
                    st["can"].append(float(can_replan))
                    st["prob"].append(float(po["prob_replan"]))
                    st["angle"].append(float(angle_used))
                    st["h"].append(float(h_used))
                    st["r"].append(float(r_used))
                    st["emed"].append(emed)
                    st["impr"].append(float(impr))

                    prev_trigger = int(triggered)
                    decision_idx += 1

            summary_rows.append({
                "checkpoint_requested_step": int(m.requested_step),
                "checkpoint_actual_step": int(m.actual_step),
                "mode": mode,
                "replan_ratio": _safe_mean(st["trig"]),
                "trigger_given_can": float(np.sum(st["trig"]) / max(np.sum(st["can"]), 1e-8)),
                "paper_path_eMED": _safe_mean(st["emed"]),
                "mean_prob_replan": _safe_mean(st["prob"]),
                "angle_trig_mean": _safe_mean(st["angle"]),
                "h_mean": _safe_mean(st["h"]),
                "r_mean": _safe_mean(st["r"]),
                "next_decision_replan_rate_after_trigger": _safe_mean(st["next_after"]),
                "post_replan_eMED_improvement_mean": _safe_mean(st["impr"]),
                "missing_oracle_count": int(missing_oracle_count),
            })

    per_fields = [
        "checkpoint_requested_step", "checkpoint_actual_step", "mode", "map_id", "decision_idx",
        "prob_replan", "action_d", "h_used", "r_used", "angle_used", "paper_path_eMED",
        "post_replan_eMED_improvement", "next_decision_replan", "can_replan",
    ]
    _write_csv(output_dir / "per_decision.csv", per_rows, per_fields)

    sum_fields = [
        "checkpoint_requested_step", "checkpoint_actual_step", "mode", "replan_ratio", "trigger_given_can",
        "paper_path_eMED", "mean_prob_replan", "angle_trig_mean", "h_mean", "r_mean",
        "next_decision_replan_rate_after_trigger", "post_replan_eMED_improvement_mean", "missing_oracle_count",
    ]
    _write_csv(output_dir / "continuous_intervention_summary.csv", summary_rows, sum_fields)

    _plot_modes(summary_rows, "replan_ratio", output_dir / "replan_ratio_by_mode.png", "replan ratio by mode")
    _plot_modes(summary_rows, "paper_path_eMED", output_dir / "eMED_by_mode.png", "paper_path_eMED by mode")
    _plot_modes(summary_rows, "next_decision_replan_rate_after_trigger", output_dir / "next_replan_after_trigger_by_mode.png", "next replan after trigger")
    _plot_modes(summary_rows, "angle_trig_mean", output_dir / "angle_by_mode.png", "angle by mode")

    notes = [
        "A. If R1/R2 reduce subsequent replan_ratio, small continuous intention domains likely under-improve path and feed back into discrete instability.",
        "B. If R1/R2 keep high replan_ratio, discrete head is likely over-triggering by itself.",
    ]
    (output_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "output_dir": str(output_dir),
        "summary_csv": str(output_dir / "continuous_intervention_summary.csv"),
        "per_decision_csv": str(output_dir / "per_decision.csv"),
        "rows_per_decision": len(per_rows),
        "rows_summary": len(summary_rows),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = _parse_args()
    if args.dry_run:
        return _dry_run(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
