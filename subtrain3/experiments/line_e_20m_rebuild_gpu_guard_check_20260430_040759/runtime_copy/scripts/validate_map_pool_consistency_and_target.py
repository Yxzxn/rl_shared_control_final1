#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from planner.astar import astar_grid


def _polyline_len(tr):
    arr = np.asarray(tr, dtype=np.float32)
    if arr is None or len(arr) <= 1:
        return 0.0
    d = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    return float(np.sum(d))


def _map_key(sample_map, sample_inflated, sample_traj):
    m = np.asarray(sample_map, dtype=np.uint8)
    im = np.asarray(sample_inflated, dtype=np.uint8)
    ht = np.asarray(sample_traj, dtype=np.float32)
    # Small deterministic key; enough to cache metrics in validation runs.
    return (
        int(zlib_crc32(m)),
        int(zlib_crc32(im)),
        int(zlib_crc32(ht.view(np.uint8))),
    )


def zlib_crc32(arr):
    import zlib

    return zlib.crc32(np.ascontiguousarray(arr).tobytes()) & 0xFFFFFFFF


def _difficulty_proxy(env, cache):
    m = env.map
    im = env.inflated_map
    ht = env.human_traj
    key = _map_key(m, im, ht)
    if key in cache:
        return cache[key], key

    shortest = astar_grid(
        im,
        env.start_pos_template,
        env.goal_pos_template,
        env.res,
        inflate_obstacles=False,
        max_iter=max(3000, int(getattr(env, "replan_astar_max_iter", 3000))),
    )
    shortest_len = _polyline_len(shortest) if shortest is not None and len(shortest) > 1 else np.nan
    human_len = _polyline_len(ht)
    if np.isfinite(shortest_len) and shortest_len > 1e-6:
        ratio = float(human_len / shortest_len)
    else:
        ratio = np.nan
    cache[key] = ratio
    return ratio, key


def _build_worker_envs(base_cfg, bank_dir, num_envs, legacy_mode):
    envs = []
    for i in range(int(num_envs)):
        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("env", {})
        env_cfg = cfg["env"]
        env_cfg["use_disk_map_bank"] = True
        env_cfg["disk_map_bank_dir"] = str(bank_dir)
        env_cfg["worker_rank"] = int(i)
        env_cfg["worker_count"] = int(num_envs)
        if legacy_mode:
            env_cfg["disk_map_bank_strict_reload_by_episodes"] = False
            env_cfg["disk_map_bank_balanced_worker_walk"] = False
        else:
            env_cfg["disk_map_bank_strict_reload_by_episodes"] = True
            env_cfg["disk_map_bank_balanced_worker_walk"] = True
        envs.append(SharedEnv(cfg))
    return envs


def _sample_ep_len(rng, mean_decisions):
    mean_decisions = max(5.0, float(mean_decisions))
    # Keep variance moderate to mimic episode length spread.
    v = rng.gammavariate(4.0, mean_decisions / 4.0)
    return int(max(3, round(v)))


def _simulate_update_windows(base_cfg, bank_dir, num_envs, batch_size, num_updates, ep_decisions_mean, seed, legacy_mode):
    rng = random.Random(int(seed))
    np.random.seed(int(seed))

    envs = _build_worker_envs(base_cfg, bank_dir, num_envs, legacy_mode)
    metric_cache = {}

    rounds_per_update = int(max(1, math.ceil(float(batch_size) / float(num_envs))))
    remaining = [_sample_ep_len(rng, ep_decisions_mean) for _ in envs]

    rows = []
    for up in range(int(num_updates)):
        vals = []
        keys = set()
        for _ in range(rounds_per_update):
            for i, env in enumerate(envs):
                if remaining[i] <= 0:
                    env.reset()
                    remaining[i] = _sample_ep_len(rng, ep_decisions_mean)
                remaining[i] -= 1
                v, k = _difficulty_proxy(env, metric_cache)
                if np.isfinite(v):
                    vals.append(float(v))
                keys.add(k)

        if len(vals) > 0:
            wm = float(np.mean(vals))
            ws = float(np.std(vals))
            p10 = float(np.percentile(vals, 10))
            p90 = float(np.percentile(vals, 90))
        else:
            wm, ws, p10, p90 = np.nan, np.nan, np.nan, np.nan

        rows.append(
            {
                "update_idx": int(up),
                "window_samples": int(len(vals)),
                "window_mean_len_ratio": wm,
                "window_std_len_ratio": ws,
                "window_p10_len_ratio": p10,
                "window_p90_len_ratio": p90,
                "window_unique_maps": int(len(keys)),
            }
        )

    means = [r["window_mean_len_ratio"] for r in rows if np.isfinite(r["window_mean_len_ratio"])]
    uniqs = [r["window_unique_maps"] for r in rows]
    summary = {
        "mode": "legacy" if legacy_mode else "optimized",
        "bank_dir": str(bank_dir),
        "num_updates": int(num_updates),
        "rounds_per_update": int(rounds_per_update),
        "window_mean_of_means": float(np.mean(means)) if means else np.nan,
        "window_std_of_means": float(np.std(means)) if means else np.nan,
        "window_p95_minus_p05": float(np.percentile(means, 95) - np.percentile(means, 5)) if len(means) >= 2 else np.nan,
        "avg_unique_maps_per_window": float(np.mean(uniqs)) if uniqs else np.nan,
        "metric_cache_size": int(len(metric_cache)),
    }
    return rows, summary


def _write_csv(path, rows, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _run_baseline_eval(config_path, bank_dir, out_dir, seeds):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "continual_trigger_baseline_med.py"),
        "--config",
        str(config_path),
        "--output-dir",
        str(out_dir),
        "--use-disk-map-bank",
        "--disk-map-bank-dir",
        str(bank_dir),
        "--no-intention-planner",
        "gvd_v5",
        "--no-report",
        "--follow-human-traj-motion",
        "--seeds",
    ] + [str(int(s)) for s in seeds]
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))
    overall = os.path.join(out_dir, "overall_stats.csv")
    with open(overall, "r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    return {
        "avg_emed_paper_over_seeds": float(row["avg_emed_paper_over_seeds"]),
        "std_emed_paper_over_seeds": float(row["std_emed_paper_over_seeds"]),
        "avg_human_len_ratio_vs_shortest": float(row["avg_human_len_ratio_vs_shortest"]),
        "std_human_len_ratio_vs_shortest": float(row["std_human_len_ratio_vs_shortest"]),
        "overall_csv": overall,
    }


def main():
    ap = argparse.ArgumentParser(description="Validate map-pool sampling consistency (issue1) and target eMED gap (issue2).")
    ap.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    ap.add_argument("--current-bank", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    ap.add_argument(
        "--target-bank",
        type=str,
        default=str(ROOT / "diagnostics" / "trajgen_target132_sweep_20260427_031226" / "cand_03_strong_cap240_v4" / "map_bank"),
    )
    ap.add_argument("--output-dir", type=str, default=str(ROOT / "diagnostics" / f"map_sampling_validate_{datetime.now().strftime('%Y%m%d_%H%M%S')}"))
    ap.add_argument("--num-envs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--num-updates", type=int, default=48)
    ap.add_argument("--episode-decisions-mean", type=float, default=80.0)
    ap.add_argument("--seed", type=int, default=20260427)
    ap.add_argument("--target-mean", type=float, default=1.330484)
    ap.add_argument("--target-std", type=float, default=0.195986)
    ap.add_argument("--eval-seeds", type=int, nargs="+", default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426, 20260427, 20260428])
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    num_envs = int(args.num_envs if args.num_envs > 0 else cfg.get("train", {}).get("num_envs", 24))
    batch_size = int(args.batch_size if args.batch_size > 0 else cfg.get("train", {}).get("batch_size", 4096))

    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # ---------- Issue 1: consistency simulation (legacy vs optimized) ----------
    rows_legacy, sum_legacy = _simulate_update_windows(
        base_cfg=cfg,
        bank_dir=args.current_bank,
        num_envs=num_envs,
        batch_size=batch_size,
        num_updates=int(args.num_updates),
        ep_decisions_mean=float(args.episode_decisions_mean),
        seed=int(args.seed),
        legacy_mode=True,
    )
    rows_opt, sum_opt = _simulate_update_windows(
        base_cfg=cfg,
        bank_dir=args.current_bank,
        num_envs=num_envs,
        batch_size=batch_size,
        num_updates=int(args.num_updates),
        ep_decisions_mean=float(args.episode_decisions_mean),
        seed=int(args.seed),
        legacy_mode=False,
    )

    _write_csv(
        str(out_root / "issue1_window_stats_legacy.csv"),
        rows_legacy,
        [
            "update_idx",
            "window_samples",
            "window_mean_len_ratio",
            "window_std_len_ratio",
            "window_p10_len_ratio",
            "window_p90_len_ratio",
            "window_unique_maps",
        ],
    )
    _write_csv(
        str(out_root / "issue1_window_stats_optimized.csv"),
        rows_opt,
        [
            "update_idx",
            "window_samples",
            "window_mean_len_ratio",
            "window_std_len_ratio",
            "window_p10_len_ratio",
            "window_p90_len_ratio",
            "window_unique_maps",
        ],
    )

    # ---------- Issue 2: dynamic baseline eMED simulation ----------
    cur_eval_dir = out_root / "issue2_eval_current_bank"
    tgt_eval_dir = out_root / "issue2_eval_target_bank"
    cur_eval = _run_baseline_eval(args.config, args.current_bank, cur_eval_dir, args.eval_seeds)
    tgt_eval = _run_baseline_eval(args.config, args.target_bank, tgt_eval_dir, args.eval_seeds)

    issue2 = {
        "target_mean": float(args.target_mean),
        "target_std": float(args.target_std),
        "current_bank": cur_eval,
        "target_bank": tgt_eval,
        "current_abs_err_mean": float(abs(cur_eval["avg_emed_paper_over_seeds"] - float(args.target_mean))),
        "current_abs_err_std": float(abs(cur_eval["std_emed_paper_over_seeds"] - float(args.target_std))),
        "target_abs_err_mean": float(abs(tgt_eval["avg_emed_paper_over_seeds"] - float(args.target_mean))),
        "target_abs_err_std": float(abs(tgt_eval["std_emed_paper_over_seeds"] - float(args.target_std))),
    }

    report = {
        "issue1": {
            "legacy": sum_legacy,
            "optimized": sum_opt,
            "delta_window_std_of_means": (
                float(sum_opt["window_std_of_means"] - sum_legacy["window_std_of_means"])
                if np.isfinite(sum_opt["window_std_of_means"]) and np.isfinite(sum_legacy["window_std_of_means"])
                else np.nan
            ),
            "delta_window_p95m5": (
                float(sum_opt["window_p95_minus_p05"] - sum_legacy["window_p95_minus_p05"])
                if np.isfinite(sum_opt["window_p95_minus_p05"]) and np.isfinite(sum_legacy["window_p95_minus_p05"])
                else np.nan
            ),
        },
        "issue2": issue2,
    }

    with open(out_root / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # flat csv summary
    summary_rows = [
        {
            "section": "issue1",
            "name": "legacy_window_std_of_means",
            "value": sum_legacy.get("window_std_of_means", np.nan),
        },
        {
            "section": "issue1",
            "name": "optimized_window_std_of_means",
            "value": sum_opt.get("window_std_of_means", np.nan),
        },
        {
            "section": "issue1",
            "name": "legacy_window_p95_minus_p05",
            "value": sum_legacy.get("window_p95_minus_p05", np.nan),
        },
        {
            "section": "issue1",
            "name": "optimized_window_p95_minus_p05",
            "value": sum_opt.get("window_p95_minus_p05", np.nan),
        },
        {
            "section": "issue2",
            "name": "current_avg_emed_paper_over_seeds",
            "value": cur_eval.get("avg_emed_paper_over_seeds", np.nan),
        },
        {
            "section": "issue2",
            "name": "current_std_emed_paper_over_seeds",
            "value": cur_eval.get("std_emed_paper_over_seeds", np.nan),
        },
        {
            "section": "issue2",
            "name": "targetbank_avg_emed_paper_over_seeds",
            "value": tgt_eval.get("avg_emed_paper_over_seeds", np.nan),
        },
        {
            "section": "issue2",
            "name": "targetbank_std_emed_paper_over_seeds",
            "value": tgt_eval.get("std_emed_paper_over_seeds", np.nan),
        },
    ]
    _write_csv(str(out_root / "validation_summary.csv"), summary_rows, ["section", "name", "value"])

    print("[issue1] legacy:", sum_legacy)
    print("[issue1] optimized:", sum_opt)
    print("[issue2] current bank eMED:", cur_eval)
    print("[issue2] target bank eMED:", tgt_eval)
    print("saved:", out_root)


if __name__ == "__main__":
    main()
