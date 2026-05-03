#!/usr/bin/env python3
"""
Isolated A/B validation for "early plateau" potentially caused by map/trajectory homogeneity.

No existing training code is modified. The script copies a runtime tree and only
changes copied config.yaml for each variant.

Variant A (baseline):
  - Use existing disk map bank (current training style)

Variant B (paper-aligned diversity probe):
  - Disable disk bank
  - Build online map pool
  - Align key environment settings with paper text:
      map_size=10, resolution=0.1, delta/control=0.1, T_decision=0.5,
      local_map=5, H_r=100, H_h=20, human_traj_mode=paper
  - Auto-search obstacle ranges to maximize trajectory-diversity qualification
    based on paper-style notions of global + local uncertainty.

Outputs:
  - per-variant run dirs + logs
  - variant_metrics.json
  - variant_summary.csv
  - comparison.json (plateau-step delta and simple verdict)
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = [
    "train.py",
    "config.yaml",
    "env",
    "planner",
    "model",
    "utils",
]


def _to_float(value) -> Optional[float]:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _safe_mean(xs: List[float]) -> Optional[float]:
    vals = [x for x in xs if x is not None]
    if not vals:
        return None
    return float(sum(vals) / float(len(vals)))


def _resample_polyline(traj: np.ndarray, n: int = 64) -> np.ndarray:
    tr = np.asarray(traj, dtype=np.float32)
    if len(tr) <= 1:
        if len(tr) <= 0:
            return np.zeros((n, 2), dtype=np.float32)
        return np.repeat(tr[:1], int(max(1, n)), axis=0)
    seg = np.linalg.norm(np.diff(tr, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    n = int(max(2, n))
    if total <= 1e-9:
        return np.repeat(tr[:1], n, axis=0)
    t = np.linspace(0.0, total, n)
    out = np.zeros((n, 2), dtype=np.float32)
    j = 0
    for i, ti in enumerate(t):
        while j < len(s) - 2 and s[j + 1] < ti:
            j += 1
        s0, s1 = s[j], s[j + 1]
        a, b = tr[j], tr[j + 1]
        if s1 - s0 <= 1e-9:
            out[i] = a
        else:
            w = (ti - s0) / (s1 - s0)
            out[i] = a * (1.0 - w) + b * w
    return out


def _traj_signature(traj: np.ndarray, round_m: float = 0.1, resample_n: int = 64) -> bytes:
    rr = _resample_polyline(np.asarray(traj, dtype=np.float32), n=int(max(8, resample_n)))
    q = np.round(rr / float(max(1e-4, round_m))).astype(np.int16)
    return q.tobytes()


def _traj_pairwise_rms(trajs: List[np.ndarray], max_pairs: int = 300, resample_n: int = 64) -> Optional[float]:
    if len(trajs) <= 1:
        return None
    arr = [_resample_polyline(t, n=resample_n) for t in trajs]
    n = len(arr)
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
    if len(pairs) > int(max(1, max_pairs)):
        idx = np.random.choice(len(pairs), size=int(max_pairs), replace=False)
        pairs = [pairs[int(k)] for k in idx.tolist()]
    vals = []
    for i, j in pairs:
        d = arr[i] - arr[j]
        rms = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
        if np.isfinite(rms):
            vals.append(rms)
    if not vals:
        return None
    return float(np.mean(vals))


def _traj_bidir_flag(trajs: List[np.ndarray], lat_eps: float = 0.15) -> bool:
    start = np.asarray([-4.0, -4.0], dtype=np.float32)
    goal = np.asarray([4.0, 4.0], dtype=np.float32)
    diag = goal - start
    nrm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.asarray([-diag[1], diag[0]], dtype=np.float32) / nrm
    pos = 0
    neg = 0
    for tr in trajs:
        t = np.asarray(tr, dtype=np.float32)
        if len(t) <= 0:
            continue
        mid = t[len(t) // 2]
        lat = float(np.dot(mid - start, perp))
        if lat > float(lat_eps):
            pos += 1
        elif lat < -float(lat_eps):
            neg += 1
    return bool(pos > 0 and neg > 0)


def _diverse_path_metrics(inflated_map, start, goal, res, max_iter):
    # Reused from paper-style diagnostics script.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from planner.astar import astar_grid, world_to_grid  # pylint: disable=import-error

    p0 = astar_grid(
        inflated_map,
        start,
        goal,
        res,
        inflate_obstacles=False,
        max_iter=max_iter,
    )
    if p0 is None or len(p0) <= 1:
        return {"path_count_est": 0, "overlap_ratio": 1.0, "path1_len": 0, "path2_len": 0}

    diag = (np.asarray(goal, dtype=np.float32) - np.asarray(start, dtype=np.float32)).astype(np.float32)
    dnorm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.array([-diag[1], diag[0]], dtype=np.float32) / dnorm
    center = 0.5 * (np.asarray(start, dtype=np.float32) + np.asarray(goal, dtype=np.float32))
    offset = 1.8
    wps = [center + offset * perp, center - offset * perp]

    routes = []
    for wp in wps:
        p_a = astar_grid(inflated_map, start, wp, res, inflate_obstacles=False, max_iter=max_iter)
        if p_a is None or len(p_a) <= 1:
            continue
        p_b = astar_grid(inflated_map, wp, goal, res, inflate_obstacles=False, max_iter=max_iter)
        if p_b is None or len(p_b) <= 1:
            continue
        routes.append(np.vstack((np.asarray(p_a), np.asarray(p_b)[1:])))

    if len(routes) == 0:
        return {"path_count_est": 1, "overlap_ratio": 1.0, "path1_len": len(p0), "path2_len": 0}
    if len(routes) == 1:
        return {"path_count_est": 1, "overlap_ratio": 1.0, "path1_len": len(routes[0]), "path2_len": 0}

    grid_size = inflated_map.shape[0]
    idx1 = np.asarray([world_to_grid(p, res, grid_size) for p in routes[0]], dtype=np.int32)
    idx2 = np.asarray([world_to_grid(p, res, grid_size) for p in routes[1]], dtype=np.int32)
    s1 = set(map(tuple, idx1.tolist()))
    s2 = set(map(tuple, idx2.tolist()))
    overlap = float(len(s1.intersection(s2))) / float(max(1, min(len(s1), len(s2))))
    path_count_est = 2 if overlap < 0.84 else 1
    return {
        "path_count_est": int(path_count_est),
        "overlap_ratio": float(overlap),
        "path1_len": int(len(routes[0])),
        "path2_len": int(len(routes[1])),
    }


def _copy_runtime_tree(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = ROOT / item
        out = dst / item
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _read_train_log(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({str(k).replace("\ufeff", "").replace("\r", ""): v for k, v in row.items()})
    return rows


def _extract_step_med(rows: List[Dict[str, str]]) -> Tuple[np.ndarray, np.ndarray]:
    steps = []
    meds = []
    for r in rows:
        s = _to_float(r.get("step"))
        m = _to_float(r.get("MED"))
        if s is None or m is None or (not np.isfinite(s)) or (not np.isfinite(m)):
            continue
        steps.append(float(s))
        meds.append(float(m))
    if not steps:
        return np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.asarray(steps, dtype=np.float64), np.asarray(meds, dtype=np.float64)


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    w = int(max(1, window))
    if x.size <= 0:
        return x
    if w <= 1 or x.size < w:
        return x.copy()
    kernel = np.ones((w,), dtype=np.float64) / float(w)
    return np.convolve(x, kernel, mode="valid")


def _detect_plateau(
    steps: np.ndarray,
    meds: np.ndarray,
    smooth_window: int,
    warmup_frac: float,
    patience_rows: int,
    eps_med: float,
    qualify_med: float,
) -> Dict[str, Optional[float]]:
    out = {
        "plateau_step": None,
        "plateau_best_med": None,
        "plateau_future_improve": None,
        "plateau_smooth_window": int(max(1, smooth_window)),
        "plateau_patience_rows": int(max(1, patience_rows)),
    }
    if steps.size <= 0 or meds.size <= 0:
        return out

    sm_med = _moving_average(meds, smooth_window)
    if sm_med.size <= 0:
        return out
    if smooth_window <= 1 or meds.size < smooth_window:
        sm_step = steps
    else:
        sm_step = steps[smooth_window - 1 :]

    if sm_med.size <= int(max(1, patience_rows)):
        return out

    best_prefix = np.minimum.accumulate(sm_med)
    patience = int(max(1, patience_rows))
    warm_frac = float(np.clip(warmup_frac, 0.0, 0.95))
    warmup_step = sm_step[0] + warm_frac * (sm_step[-1] - sm_step[0])
    start_idx = int(np.searchsorted(sm_step, warmup_step, side="left"))
    start_idx = int(np.clip(start_idx, 0, max(0, sm_med.size - patience - 1)))

    for i in range(start_idx, int(sm_med.size - patience)):
        best_now = float(best_prefix[i])
        if best_now > float(qualify_med):
            continue
        best_future = float(best_prefix[i + patience])
        improve = float(best_now - best_future)
        if improve <= float(eps_med):
            out["plateau_step"] = int(sm_step[i])
            out["plateau_best_med"] = best_now
            out["plateau_future_improve"] = improve
            return out
    return out


def _first_step_med_leq(steps: np.ndarray, meds: np.ndarray, thr: float) -> Optional[int]:
    if steps.size <= 0:
        return None
    mask = meds <= float(thr)
    if not np.any(mask):
        return None
    idx = int(np.argmax(mask))
    return int(steps[idx])


def _summarize_train_log(
    rows: List[Dict[str, str]],
    smooth_window: int,
    warmup_frac: float,
    patience_rows: int,
    eps_med: float,
    qualify_med: float,
) -> Dict[str, Optional[float]]:
    summary: Dict[str, Optional[float]] = {}
    summary["rows_total"] = int(len(rows))
    if not rows:
        return summary

    steps, meds = _extract_step_med(rows)
    summary["step_first"] = int(steps[0]) if steps.size > 0 else None
    summary["step_last"] = int(steps[-1]) if steps.size > 0 else None
    summary["med_final"] = float(meds[-1]) if meds.size > 0 else None
    summary["med_best"] = float(np.min(meds)) if meds.size > 0 else None
    summary["med_tail20_mean"] = float(np.mean(meds[-20:])) if meds.size > 0 else None
    summary["med_tail20_std"] = float(np.std(meds[-20:])) if meds.size > 0 else None

    for thr in (1.0, 0.9, 0.8, 0.7, 0.6):
        summary[f"step_med_leq_{str(thr).replace('.', '_')}"] = _first_step_med_leq(steps, meds, thr)

    plateau = _detect_plateau(
        steps=steps,
        meds=meds,
        smooth_window=smooth_window,
        warmup_frac=warmup_frac,
        patience_rows=patience_rows,
        eps_med=eps_med,
        qualify_med=qualify_med,
    )
    summary.update(plateau)

    # selected tail metrics from logger
    def _tail_mean(key: str, n_last: int = 20) -> Optional[float]:
        if not rows:
            return None
        seg = rows[-min(len(rows), max(1, int(n_last))) :]
        vals = [_to_float(r.get(key)) for r in seg]
        return _safe_mean(vals)

    for k in (
        "entropy_d",
        "entropy_c",
        "approx_kl_d",
        "approx_kl_c",
        "replan_ratio",
        "can_replan_ratio",
        "trigger_given_can",
        "invalid_trigger_rate",
        "update_early_stop",
        "update_epochs_ran",
    ):
        summary[f"{k}_tail20"] = _tail_mean(k, 20)
    return summary


def _apply_common_train_overrides(cfg: dict, args: argparse.Namespace) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train = cfg["train"]
    env = cfg["env"]

    train["total_steps"] = int(args.total_steps)
    train["resume_from_checkpoint"] = False
    train["resume_max_step"] = 0
    train["save_interval"] = int(args.save_interval)
    train["log_csv_path"] = "logs/train_log.csv"
    train["checkpoint_dir"] = "checkpoints"
    train["rebuild_map_bank_before_train"] = False
    train["seed"] = int(args.seed)

    if int(args.num_envs) > 0:
        train["num_envs"] = int(args.num_envs)
        train["auto_num_envs"] = False

    if int(args.batch_size) > 0:
        train["batch_size"] = int(args.batch_size)
    if int(args.mini_batch_size) > 0:
        train["mini_batch_size"] = int(args.mini_batch_size)

    # keep disk map bank path absolute in baseline for cwd isolation
    env.setdefault("disk_map_bank_dir", str((ROOT / "data" / "map_bank_20k").resolve()))


def _apply_variant_overrides(cfg: dict, variant: str, args: argparse.Namespace) -> None:
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})
    env = cfg["env"]
    rew = cfg["reward"]

    if variant == "baseline_disk":
        env["use_disk_map_bank"] = True
        env["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())
        env["map_pool_require_diverse_routes"] = False
    elif variant == "diverse_online":
        # Paper-aligned environment core settings (Sec.V simulation setup).
        env["map_size"] = 10.0
        env["resolution"] = 0.1
        env["local_map_size"] = 5.0
        env["delta_t"] = 0.1
        env["control_step_m"] = 0.1
        env["T_decision"] = 0.5
        env["H_r"] = 100
        env["H_h"] = 20
        env["human_traj_mode"] = "paper"
        env["follow_human_traj_motion"] = True
        env["human_involvement_gate_enabled"] = False

        # Paper reward weights (kept in variant B only, to increase fidelity
        # of generated-trajectory behavior when we probe diversity).
        rew["eta"] = 1.0
        rew["lambda_val"] = 0.98
        rew["w1"] = 2.0
        rew["w2"] = 10.0

        env["use_disk_map_bank"] = False
        env["map_pool_size"] = int(args.diverse_map_pool_size)
        env["map_pool_in_memory_total"] = int(args.diverse_map_pool_size)
        env["map_pool_reload_episodes"] = int(max(1, args.diverse_reload_episodes))
        # Do not force hard route filter here; paper diversity stems from
        # sampling multiple simple/loop trajectories in Voronoi graph.
        env["map_pool_require_diverse_routes"] = False
        env["obstacle_count_min"] = int(args.diverse_obstacle_min)
        env["obstacle_count_max"] = int(args.diverse_obstacle_max)
        env["obstacle_count"] = int(
            round((float(args.diverse_obstacle_min) + float(args.diverse_obstacle_max)) * 0.5)
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


def _probe_route_diversity(cfg: dict, episodes: int, seed: int, args: argparse.Namespace) -> Dict[str, Optional[float]]:
    if episodes <= 0:
        return {
            "probe_episodes": 0,
            "probe_diverse_ratio": None,
            "probe_path_count2_ratio": None,
            "probe_occ_inner_mean": None,
            "probe_occ_inner_std": None,
            "probe_traj_unique_mean": None,
            "probe_traj_unique_ratio_mean": None,
            "probe_traj_pair_rms_mean": None,
            "probe_traj_bidir_ratio": None,
            "probe_traj_qual_ratio": None,
            "probe_elapsed_sec": 0.0,
        }

    # Lazy import to keep script usable even when only dry-run is requested.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from env.shared_env import SharedEnv  # pylint: disable=import-error
    from env.trajectory_gen import VoronoiTrajectoryGenerator  # pylint: disable=import-error

    random.seed(int(seed))
    np.random.seed(int(seed))

    t0 = time.perf_counter()
    env = SharedEnv(copy.deepcopy(cfg))
    diverse = []
    path_count2 = []
    occ_inner = []
    traj_unique = []
    traj_unique_ratio = []
    traj_pair_rms = []
    traj_bidir = []
    traj_qual = []
    traj_samples = int(max(2, args.probe_traj_samples_per_map))
    sig_round_m = float(max(1e-3, args.probe_signature_round_m))
    sig_n = int(max(8, args.probe_signature_resample_n))
    rms_n = int(max(8, args.probe_pairwise_resample_n))
    rms_pairs = int(max(1, args.probe_pairwise_max_pairs))

    for _ in range(int(episodes)):
        env.reset()
        im = np.asarray(env.inflated_map, dtype=np.uint8)
        occ_inner.append(float(np.mean(im[1:-1, 1:-1])))
        route_flag = float(bool(env._has_diverse_routes(im)))
        diverse.append(route_flag)

        pm = _diverse_path_metrics(
            im,
            env.start_pos_template.copy(),
            env.goal_pos_template.copy(),
            float(env.res),
            int(getattr(env, "replan_astar_max_iter", 3000)),
        )
        path_count2.append(float(int(pm.get("path_count_est", 0)) >= 2))

        gen = VoronoiTrajectoryGenerator(
            np.asarray(env.map, dtype=np.uint8),
            resolution=float(env.res),
            via_attraction_level=5,
            paper_exact_mode=True,
            teb_backend="teb_like",
            route_switch_fallback_enabled=False,
        )
        trajs = []
        for _k in range(traj_samples):
            tr = gen.generate_human_like_trajectory(
                env.start_pos_template.copy(),
                env.goal_pos_template.copy(),
            )
            tr = np.asarray(tr, dtype=np.float32)
            if len(tr) > 1:
                trajs.append(tr)
        if len(trajs) <= 0:
            traj_unique.append(0.0)
            traj_unique_ratio.append(0.0)
            traj_pair_rms.append(0.0)
            traj_bidir.append(0.0)
            traj_qual.append(0.0)
            continue

        sigs = {_traj_signature(t, round_m=sig_round_m, resample_n=sig_n) for t in trajs}
        uniq = float(len(sigs))
        uniq_ratio = float(uniq / max(1, len(trajs)))
        rms = _traj_pairwise_rms(trajs, max_pairs=rms_pairs, resample_n=rms_n)
        rms_val = float(rms) if rms is not None else 0.0
        bidir = float(_traj_bidir_flag(trajs, lat_eps=float(max(0.0, args.probe_bidir_lat_eps))))

        qual = (
            (int(pm.get("path_count_est", 0)) >= int(max(1, args.probe_min_path_count_est)))
            and (uniq >= float(max(1, args.probe_min_unique_trajectories)))
            and (rms_val >= float(max(0.0, args.probe_min_pair_rms)))
        )
        if bool(args.probe_require_bidir):
            qual = qual and (bidir > 0.5)

        traj_unique.append(uniq)
        traj_unique_ratio.append(uniq_ratio)
        traj_pair_rms.append(rms_val)
        traj_bidir.append(bidir)
        traj_qual.append(float(bool(qual)))

    elapsed = float(time.perf_counter() - t0)
    return {
        "probe_episodes": int(episodes),
        "probe_diverse_ratio": float(np.mean(diverse)) if diverse else None,
        "probe_path_count2_ratio": float(np.mean(path_count2)) if path_count2 else None,
        "probe_occ_inner_mean": float(np.mean(occ_inner)) if occ_inner else None,
        "probe_occ_inner_std": float(np.std(occ_inner)) if occ_inner else None,
        "probe_traj_unique_mean": float(np.mean(traj_unique)) if traj_unique else None,
        "probe_traj_unique_ratio_mean": float(np.mean(traj_unique_ratio)) if traj_unique_ratio else None,
        "probe_traj_pair_rms_mean": float(np.mean(traj_pair_rms)) if traj_pair_rms else None,
        "probe_traj_bidir_ratio": float(np.mean(traj_bidir)) if traj_bidir else None,
        "probe_traj_qual_ratio": float(np.mean(traj_qual)) if traj_qual else None,
        "probe_elapsed_sec": elapsed,
    }


def _parse_obstacle_ranges(text: str) -> List[Tuple[int, int]]:
    raw = str(text or "").strip()
    if raw == "":
        return []
    out: List[Tuple[int, int]] = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            lo = int(float(a.strip()))
            hi = int(float(b.strip()))
        else:
            lo = int(float(p))
            hi = int(float(p))
        if hi < lo:
            lo, hi = hi, lo
        out.append((int(lo), int(hi)))
    return out


def _auto_search_paper_diversity(
    cfg: dict,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[dict, Optional[dict], dict]:
    ranges = _parse_obstacle_ranges(args.diverse_obstacle_ranges)
    if len(ranges) <= 0:
        ranges = [(8, 10), (10, 12), (12, 14), (14, 16)]

    best_probe = None
    best_cfg = copy.deepcopy(cfg)
    tries = int(max(1, args.diverse_max_search_tries))
    search_eps = int(max(1, args.search_probe_episodes))
    target = float(max(0.0, args.target_probe_traj_qual_ratio))
    history = []
    for i, (omin, omax) in enumerate(ranges[:tries]):
        cand = copy.deepcopy(cfg)
        cand.setdefault("env", {})
        ce = cand["env"]
        ce["obstacle_count_min"] = int(omin)
        ce["obstacle_count_max"] = int(omax)
        ce["obstacle_count"] = int(round(0.5 * (float(omin) + float(omax))))
        probe = _probe_route_diversity(cand, episodes=search_eps, seed=int(seed + 1000 + i), args=args)
        qual = _to_float(probe.get("probe_traj_qual_ratio")) or 0.0
        history.append(
            {
                "obstacle_min": int(omin),
                "obstacle_max": int(omax),
                "probe_traj_qual_ratio": float(qual),
                "probe_path_count2_ratio": _to_float(probe.get("probe_path_count2_ratio")),
                "probe_traj_unique_mean": _to_float(probe.get("probe_traj_unique_mean")),
                "probe_traj_pair_rms_mean": _to_float(probe.get("probe_traj_pair_rms_mean")),
            }
        )
        if (best_probe is None) or (qual > float(_to_float(best_probe.get("probe_traj_qual_ratio")) or 0.0)):
            best_probe = probe
            best_cfg = cand
        if qual >= target:
            break
    meta = {
        "search_episodes": int(search_eps),
        "target_probe_traj_qual_ratio": float(target),
        "history": history,
        "selected_obstacle_min": int(best_cfg.get("env", {}).get("obstacle_count_min", 0)),
        "selected_obstacle_max": int(best_cfg.get("env", {}).get("obstacle_count_max", 0)),
    }
    return best_cfg, best_probe, meta


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path, dry_run: bool) -> int:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        with open(stdout_path, "w", encoding="utf-8") as f:
            f.write("[dry-run] skip training\n")
        return 0

    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            [python_exec, "-u", "train.py"],
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        return int(proc.wait())


def _run_variant(
    output_root: Path,
    label: str,
    variant: str,
    args: argparse.Namespace,
    seed_offset: int,
) -> Dict[str, Optional[float]]:
    variant_root = output_root / label
    runtime_dir = variant_root / "runtime_copy"
    logs_dir = variant_root / "logs"
    variant_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _copy_runtime_tree(runtime_dir)
    cfg_path = runtime_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    _apply_common_train_overrides(cfg, args)
    _apply_variant_overrides(cfg, variant, args)
    search_meta = {}
    probe = None
    if variant == "diverse_online" and bool(args.diverse_auto_search):
        cfg, probe, search_meta = _auto_search_paper_diversity(
            cfg=cfg,
            args=args,
            seed=int(args.seed + seed_offset),
        )
    _save_cfg(cfg_path, cfg)

    if probe is None or int(probe.get("probe_episodes", -1) or -1) != int(args.probe_episodes):
        probe = _probe_route_diversity(
            cfg=cfg,
            episodes=int(args.probe_episodes),
            seed=int(args.seed + seed_offset),
            args=args,
        )

    stdout_log = logs_dir / "train.stdout.log"
    t0 = time.perf_counter()
    exit_code = _run_train(runtime_dir, args.python_exec, stdout_log, bool(args.dry_run or args.probe_only))
    train_elapsed = float(time.perf_counter() - t0)

    train_log = runtime_dir / "logs" / "train_log.csv"
    rows = _read_train_log(train_log)
    stats = _summarize_train_log(
        rows=rows,
        smooth_window=int(args.plateau_smooth_window),
        warmup_frac=float(args.plateau_warmup_frac),
        patience_rows=int(args.plateau_patience_rows),
        eps_med=float(args.plateau_eps_med),
        qualify_med=float(args.plateau_qualify_med),
    )

    result: Dict[str, Optional[float]] = {
        "label": label,
        "variant": variant,
        "status": "ok" if exit_code == 0 else "fail",
        "exit_code": int(exit_code),
        "run_dir": str(variant_root),
        "runtime_dir": str(runtime_dir),
        "stdout_log": str(stdout_log),
        "train_log": str(train_log),
        "train_elapsed_sec": train_elapsed,
    }
    result.update(probe)
    if search_meta:
        result["search_selected_obstacle_min"] = int(search_meta.get("selected_obstacle_min", 0))
        result["search_selected_obstacle_max"] = int(search_meta.get("selected_obstacle_max", 0))
        result["search_target_probe_traj_qual_ratio"] = float(
            search_meta.get("target_probe_traj_qual_ratio", 0.0)
        )
        result["search_episodes"] = int(search_meta.get("search_episodes", 0))
    result.update(stats)

    with open(variant_root / "variant_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if search_meta:
        with open(variant_root / "search_history.json", "w", encoding="utf-8") as f:
            json.dump(search_meta, f, ensure_ascii=False, indent=2)
    return result


def _write_variant_summary_csv(results: List[Dict[str, Optional[float]]], path: Path) -> None:
    if not results:
        return
    fields = [
        "label",
        "variant",
        "status",
        "exit_code",
        "probe_episodes",
        "probe_diverse_ratio",
        "probe_path_count2_ratio",
        "probe_occ_inner_mean",
        "probe_occ_inner_std",
        "probe_traj_unique_mean",
        "probe_traj_unique_ratio_mean",
        "probe_traj_pair_rms_mean",
        "probe_traj_bidir_ratio",
        "probe_traj_qual_ratio",
        "search_selected_obstacle_min",
        "search_selected_obstacle_max",
        "step_first",
        "step_last",
        "med_best",
        "med_final",
        "med_tail20_mean",
        "med_tail20_std",
        "plateau_step",
        "plateau_best_med",
        "plateau_future_improve",
        "step_med_leq_1_0",
        "step_med_leq_0_9",
        "step_med_leq_0_8",
        "step_med_leq_0_7",
        "step_med_leq_0_6",
        "entropy_d_tail20",
        "entropy_c_tail20",
        "replan_ratio_tail20",
        "can_replan_ratio_tail20",
        "trigger_given_can_tail20",
        "invalid_trigger_rate_tail20",
        "update_early_stop_tail20",
        "update_epochs_ran_tail20",
        "rows_total",
        "train_elapsed_sec",
        "run_dir",
        "stdout_log",
        "train_log",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in fields})


def _build_comparison(
    a: Dict[str, Optional[float]],
    b: Dict[str, Optional[float]],
    shift_min_steps: int,
    min_diversity_gain: float,
) -> dict:
    def _delta(key: str) -> Optional[float]:
        av = _to_float(a.get(key))
        bv = _to_float(b.get(key))
        if av is None or bv is None:
            return None
        return float(bv - av)

    cmp = {
        "baseline_label": a.get("label"),
        "diverse_label": b.get("label"),
        "baseline_plateau_step": a.get("plateau_step"),
        "diverse_plateau_step": b.get("plateau_step"),
        "delta_plateau_step": _delta("plateau_step"),
        "delta_med_best": _delta("med_best"),
        "delta_med_tail20_mean": _delta("med_tail20_mean"),
        "delta_step_med_leq_0_8": _delta("step_med_leq_0_8"),
        "delta_probe_traj_qual_ratio": _delta("probe_traj_qual_ratio"),
        "delta_probe_path_count2_ratio": _delta("probe_path_count2_ratio"),
        "delta_probe_diverse_ratio": _delta("probe_diverse_ratio"),
    }
    probe_a = _to_float(a.get("probe_traj_qual_ratio"))
    probe_b = _to_float(b.get("probe_traj_qual_ratio"))
    if probe_a is None or probe_b is None:
        probe_a = _to_float(a.get("probe_diverse_ratio"))
        probe_b = _to_float(b.get("probe_diverse_ratio"))
    cmp["min_diversity_gain_required"] = float(max(0.0, min_diversity_gain))
    cmp["diversity_gain_ok"] = (
        None
        if (probe_a is None or probe_b is None)
        else bool((probe_b - probe_a) >= float(max(0.0, min_diversity_gain)))
    )

    if cmp["diversity_gain_ok"] is False:
        cmp["shift_verdict"] = "inconclusive_no_diversity_gain_between_variants"
        cmp["shift_min_steps"] = int(max(1, shift_min_steps))
        return cmp

    dps = cmp.get("delta_plateau_step")
    if dps is None:
        verdict = "inconclusive_missing_plateau"
    elif dps >= float(max(1, shift_min_steps)):
        verdict = "plateau_delayed_in_diverse_variant"
    elif dps <= -float(max(1, shift_min_steps)):
        verdict = "plateau_earlier_in_diverse_variant"
    else:
        verdict = "no_clear_shift_within_tolerance"
    cmp["shift_verdict"] = verdict
    cmp["shift_min_steps"] = int(max(1, shift_min_steps))
    return cmp


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Validate whether increasing map-route diversity shifts PPO MED plateau later."
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--total-steps", type=int, default=1_200_000)
    p.add_argument("--save-interval", type=int, default=300_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=0)
    p.add_argument("--mini-batch-size", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--probe-episodes", type=int, default=24)
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--probe-traj-samples-per-map", type=int, default=24)
    p.add_argument("--probe-signature-round-m", type=float, default=0.10)
    p.add_argument("--probe-signature-resample-n", type=int, default=64)
    p.add_argument("--probe-pairwise-resample-n", type=int, default=64)
    p.add_argument("--probe-pairwise-max-pairs", type=int, default=240)
    p.add_argument("--probe-bidir-lat-eps", type=float, default=0.15)
    p.add_argument("--probe-min-path-count-est", type=int, default=1)
    p.add_argument("--probe-min-unique-trajectories", type=int, default=6)
    p.add_argument("--probe-min-pair-rms", type=float, default=0.40)
    p.add_argument("--probe-require-bidir", action="store_true")

    p.add_argument("--diverse-map-pool-size", type=int, default=60)
    p.add_argument("--diverse-reload-episodes", type=int, default=64)
    p.add_argument("--diverse-obstacle-min", type=int, default=8)
    p.add_argument("--diverse-obstacle-max", type=int, default=12)
    p.add_argument("--diverse-auto-search", dest="diverse_auto_search", action="store_true")
    p.add_argument("--no-diverse-auto-search", dest="diverse_auto_search", action="store_false")
    p.set_defaults(diverse_auto_search=True)
    p.add_argument("--search-probe-episodes", type=int, default=8)
    p.add_argument("--diverse-max-search-tries", type=int, default=6)
    p.add_argument(
        "--diverse-obstacle-ranges",
        type=str,
        default="4-6,6-8,8-10,10-12,12-14,14-16",
    )
    p.add_argument("--target-probe-traj-qual-ratio", type=float, default=0.35)

    p.add_argument("--plateau-smooth-window", type=int, default=9)
    p.add_argument("--plateau-warmup-frac", type=float, default=0.20)
    p.add_argument("--plateau-patience-rows", type=int, default=35)
    p.add_argument("--plateau-eps-med", type=float, default=0.010)
    p.add_argument("--plateau-qualify-med", type=float, default=1.00)
    p.add_argument("--plateau-shift-min-steps", type=int, default=80_000)
    p.add_argument("--min-diversity-gain", type=float, default=0.10)
    return p


def main() -> int:
    args = _parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        Path(args.output_root).resolve()
        if str(args.output_root).strip()
        else (ROOT / "experiments" / f"plateau_shift_map_homogeneity_{ts}").resolve()
    )
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"[AB] output_root={output_root}")
    print(
        "[AB] setup: "
        f"total_steps={int(args.total_steps)} num_envs={int(args.num_envs)} "
        f"probe_episodes={int(args.probe_episodes)} "
        f"auto_search={bool(args.diverse_auto_search)}"
    )

    baseline = _run_variant(
        output_root=output_root,
        label="variant_a_baseline_disk",
        variant="baseline_disk",
        args=args,
        seed_offset=0,
    )
    diverse = _run_variant(
        output_root=output_root,
        label="variant_b_diverse_online",
        variant="diverse_online",
        args=args,
        seed_offset=1,
    )

    results = [baseline, diverse]
    _write_variant_summary_csv(results, output_root / "variant_summary.csv")

    comparison = _build_comparison(
        a=baseline,
        b=diverse,
        shift_min_steps=int(args.plateau_shift_min_steps),
        min_diversity_gain=float(args.min_diversity_gain),
    )
    with open(output_root / "comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    print("[AB] baseline probe_diverse_ratio=", baseline.get("probe_diverse_ratio"))
    print("[AB] diverse  probe_diverse_ratio=", diverse.get("probe_diverse_ratio"))
    print("[AB] baseline probe_traj_qual_ratio=", baseline.get("probe_traj_qual_ratio"))
    print("[AB] diverse  probe_traj_qual_ratio=", diverse.get("probe_traj_qual_ratio"))
    print("[AB] baseline plateau_step=", baseline.get("plateau_step"))
    print("[AB] diverse  plateau_step=", diverse.get("plateau_step"))
    print("[AB] delta_plateau_step=", comparison.get("delta_plateau_step"))
    print("[AB] verdict=", comparison.get("shift_verdict"))
    print(f"[AB] summary_csv={output_root / 'variant_summary.csv'}")
    print(f"[AB] comparison_json={output_root / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
