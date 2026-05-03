#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import math
import os
import random
import secrets
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import yaml
from scipy import ndimage

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv


def _pool_to_arrays(pool):
    if len(pool) <= 0:
        return {
            "maps": np.zeros((0, 1, 1), dtype=np.uint8),
            "inflated_maps": np.zeros((0, 1, 1), dtype=np.uint8),
            "human_traj_concat": np.zeros((0, 2), dtype=np.float32),
            "human_traj_offsets": np.zeros((0,), dtype=np.int64),
            "human_traj_lengths": np.zeros((0,), dtype=np.int64),
        }
    maps = np.stack([np.asarray(s["map"], dtype=np.uint8) for s in pool], axis=0)
    inflated_maps = np.stack([np.asarray(s["inflated_map"], dtype=np.uint8) for s in pool], axis=0)
    traj_list = [np.asarray(s["human_traj"], dtype=np.float32) for s in pool]
    traj_lengths = np.asarray([len(t) for t in traj_list], dtype=np.int64)
    traj_offsets = np.zeros((len(traj_lengths),), dtype=np.int64)
    if len(traj_lengths) > 1:
        traj_offsets[1:] = np.cumsum(traj_lengths[:-1], dtype=np.int64)
    human_traj_concat = np.vstack(traj_list).astype(np.float32, copy=False) if int(np.sum(traj_lengths)) > 0 else np.zeros((0, 2), dtype=np.float32)
    return {
        "maps": maps,
        "inflated_maps": inflated_maps,
        "human_traj_concat": human_traj_concat,
        "human_traj_offsets": traj_offsets,
        "human_traj_lengths": traj_lengths,
    }


def _save_shard(pool, shard_path):
    packed = _pool_to_arrays(pool)
    np.savez_compressed(
        shard_path,
        maps=packed["maps"],
        inflated_maps=packed["inflated_maps"],
        human_traj_concat=packed["human_traj_concat"],
        human_traj_offsets=packed["human_traj_offsets"],
        human_traj_lengths=packed["human_traj_lengths"],
    )
    return int(packed["maps"].shape[0])


def _world_to_grid(env, p):
    idx = np.rint((np.asarray(p, dtype=np.float32) + env.half_map_size) / float(env.res)).astype(np.int32)
    idx = np.clip(idx, 0, env.grid_size - 1)
    return int(idx[0]), int(idx[1])


def _draw_circle(base_map, env, p, r_m):
    cx, cy = _world_to_grid(env, p)
    yy, xx = np.ogrid[: env.grid_size, : env.grid_size]
    r = max(3, int(np.rint(float(r_m) / float(env.res))))
    mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (r ** 2)
    base_map[mask] = 1


def _too_close(a, b, min_clear):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b))) < float(min_clear)


def _sample_parametric_map(env, cfg):
    # No post-hoc difficulty filtering; only parametric generation + feasibility checks.
    base_map = np.zeros((env.grid_size, env.grid_size), dtype=np.uint8)

    s = env.start_pos_template.astype(np.float32)
    g = env.goal_pos_template.astype(np.float32)
    d = g - s
    dnorm = float(np.linalg.norm(d) + 1e-9)
    tdir = d / dnorm
    n = np.array([-tdir[1], tdir[0]], dtype=np.float32)

    circles = []
    keepout = float(cfg["start_goal_keepout"])

    # Corridor pairs along the main path: raises overall difficulty uniformly.
    anchors = np.linspace(float(cfg["anchor_t_min"]), float(cfg["anchor_t_max"]), int(cfg["anchor_count"]))
    for t in anchors:
        c = s + float(t) * d
        width = float(np.random.uniform(cfg["corridor_w_min"], cfg["corridor_w_max"]))
        tang_j = float(np.random.uniform(-cfg["anchor_tang_jitter"], cfg["anchor_tang_jitter"]))
        norm_j = float(np.random.uniform(-cfg["anchor_norm_jitter"], cfg["anchor_norm_jitter"]))
        c = c + tang_j * tdir + norm_j * n

        r1 = float(np.random.uniform(cfg["pair_r_min"], cfg["pair_r_max"]))
        r2 = float(np.random.uniform(cfg["pair_r_min"], cfg["pair_r_max"]))
        p1 = c + (0.5 * width + r1) * n
        p2 = c - (0.5 * width + r2) * n

        for p, r in ((p1, r1), (p2, r2)):
            if _too_close(p, s, keepout + r) or _too_close(p, g, keepout + r):
                continue
            circles.append((p, r))

    target = int(cfg["obstacle_target"])
    remain = max(0, target - len(circles))

    # Background obstacles: distributed away from the centerline corridor.
    for _ in range(remain * 20):
        if len(circles) >= target:
            break
        x = float(np.random.uniform(-env.half_map_size + 0.8, env.half_map_size - 0.8))
        y = float(np.random.uniform(-env.half_map_size + 0.8, env.half_map_size - 0.8))
        p = np.array([x, y], dtype=np.float32)
        r = float(np.random.uniform(cfg["bg_r_min"], cfg["bg_r_max"]))

        # Push background obstacles away from the centerline to keep corridor shape stable.
        rel = p - s
        signed = float(np.dot(rel, n))
        if abs(signed) < float(cfg["corridor_clear_half_width"]):
            continue
        if _too_close(p, s, keepout + r) or _too_close(p, g, keepout + r):
            continue

        ok = True
        for pc, rc in circles:
            if _too_close(p, pc, float(cfg["pair_min_clear"]) + r + rc):
                ok = False
                break
        if not ok:
            continue
        circles.append((p, r))

    if len(circles) < target:
        return None

    for p, r in circles[:target]:
        _draw_circle(base_map, env, p, r)

    env._apply_boundary_obstacles(base_map)
    env._sanitize_start_goal_zones(base_map)
    inflated = ndimage.binary_dilation(base_map, iterations=2).astype(np.uint8)
    env._apply_boundary_obstacles(inflated)
    env._sanitize_start_goal_zones(base_map, inflated)

    if not env._path_exists_for_pool(inflated):
        return None

    gen = env._new_human_traj_generator(base_map)
    human_traj = gen.generate_human_like_trajectory(env.start_pos_template.copy(), env.goal_pos_template.copy())
    if human_traj is None or len(human_traj) <= 1:
        return None

    return {
        "map": base_map,
        "inflated_map": inflated,
        "human_traj": np.asarray(human_traj, dtype=np.float32),
    }


def _worker(config_path, output_dir, jobs, seed, gen_cfg, max_attempts_per_map):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["robot_path_smoothing"] = False
    cfg["env"]["worker_rank"] = 0
    cfg["env"]["worker_count"] = 1
    cfg["env"]["obstacle_count_min"] = int(gen_cfg["obstacle_target"])
    cfg["env"]["obstacle_count_max"] = int(gen_cfg["obstacle_target"])
    cfg["env"]["obstacle_count"] = int(gen_cfg["obstacle_target"])
    cfg["env"]["replan_astar_max_iter"] = int(max(int(cfg["env"].get("replan_astar_max_iter", 3000)), 12000))
    # Style lock: keep trajectory style fixed. We only tune topology/layout.
    cfg["env"]["human_traj_mode"] = str(cfg["env"].get("human_traj_mode", "paper"))
    cfg["env"]["human_paper_exact_mode"] = bool(cfg["env"].get("human_paper_exact_mode", True))
    cfg["env"]["human_via_attraction_level"] = str(cfg["env"].get("human_via_attraction_level", "medium"))
    cfg["env"]["human_teb_backend"] = str(cfg["env"].get("human_teb_backend", "teblike"))
    cfg["env"]["human_route_switch_fallback_enabled"] = bool(
        cfg["env"].get("human_route_switch_fallback_enabled", True)
    )

    random.seed(int(seed))
    np.random.seed(int(seed))
    env = SharedEnv(cfg)

    out = []
    for shard_idx, shard_count in jobs:
        cur_seed = int(seed + 9973 * (int(shard_idx) + 1))
        random.seed(cur_seed)
        np.random.seed(cur_seed)

        pool = []
        for _ in range(int(shard_count)):
            sample = None
            for _try in range(int(max_attempts_per_map)):
                sample = _sample_parametric_map(env, gen_cfg)
                if sample is not None:
                    break
            if sample is None:
                raise RuntimeError(
                    f"parametric generation failed at shard={shard_idx}: attempts>{max_attempts_per_map}"
                )
            pool.append(sample)

        shard_file = f"shard_{int(shard_idx):05d}.npz"
        shard_path = os.path.join(output_dir, shard_file)
        count = _save_shard(pool, shard_path)
        out.append({"shard_idx": int(shard_idx), "file": shard_file, "count": int(count)})
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Parametric no-filter map-bank generator (homogeneous difficulty by construction).")
    p.add_argument("--config", type=str, default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--total-maps", type=int, default=256)
    p.add_argument("--shard-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-attempts-per-map", type=int, default=220)

    # Generation parameters (algorithmic control, not post-filtering)
    p.add_argument("--obstacle-target", type=int, default=16)
    p.add_argument("--anchor-count", type=int, default=4)
    p.add_argument("--anchor-t-min", type=float, default=0.22)
    p.add_argument("--anchor-t-max", type=float, default=0.78)
    p.add_argument("--corridor-w-min", type=float, default=0.78)
    p.add_argument("--corridor-w-max", type=float, default=1.08)
    p.add_argument("--anchor-tang-jitter", type=float, default=0.24)
    p.add_argument("--anchor-norm-jitter", type=float, default=0.12)
    p.add_argument("--pair-r-min", type=float, default=0.34)
    p.add_argument("--pair-r-max", type=float, default=0.54)
    p.add_argument("--bg-r-min", type=float, default=0.30)
    p.add_argument("--bg-r-max", type=float, default=0.50)
    p.add_argument("--pair-min-clear", type=float, default=0.12)
    p.add_argument("--corridor-clear-half-width", type=float, default=0.60)
    p.add_argument("--start-goal-keepout", type=float, default=0.82)

    p.add_argument("--run-baseline-eval", action="store_true", default=True)
    p.add_argument("--no-run-baseline-eval", action="store_true")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426])
    return p.parse_args()


def _read_overall(csv_path):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    runtime_seed = int(args.seed) if args.seed is not None else int(secrets.randbelow(2**31 - 1))

    gen_cfg = {
        "obstacle_target": int(args.obstacle_target),
        "anchor_count": int(args.anchor_count),
        "anchor_t_min": float(args.anchor_t_min),
        "anchor_t_max": float(args.anchor_t_max),
        "corridor_w_min": float(args.corridor_w_min),
        "corridor_w_max": float(args.corridor_w_max),
        "anchor_tang_jitter": float(args.anchor_tang_jitter),
        "anchor_norm_jitter": float(args.anchor_norm_jitter),
        "pair_r_min": float(args.pair_r_min),
        "pair_r_max": float(args.pair_r_max),
        "bg_r_min": float(args.bg_r_min),
        "bg_r_max": float(args.bg_r_max),
        "pair_min_clear": float(args.pair_min_clear),
        "corridor_clear_half_width": float(args.corridor_clear_half_width),
        "start_goal_keepout": float(args.start_goal_keepout),
    }

    total_maps = max(1, int(args.total_maps))
    shard_size = max(1, int(args.shard_size))
    shard_count = int(math.ceil(float(total_maps) / float(shard_size)))
    shard_sizes = [shard_size] * shard_count
    shard_sizes[-1] = int(total_maps - shard_size * (shard_count - 1))
    jobs = [(i, int(c)) for i, c in enumerate(shard_sizes)]

    workers = max(1, min(int(args.workers), len(jobs)))
    buckets = [[] for _ in range(workers)]
    for i, job in enumerate(jobs):
        buckets[i % workers].append(job)

    print(f"⏳ Parametric no-filter map bank: total={total_maps}, shard_size={shard_size}, shards={len(jobs)}, workers={workers}")
    print(f"🎲 runtime_seed={runtime_seed}")
    print(f"⚙️ gen_cfg={gen_cfg}")
    t0 = time.perf_counter()

    results = []
    if workers == 1:
        results.extend(
            _worker(args.config, args.output_dir, buckets[0], runtime_seed, gen_cfg, int(args.max_attempts_per_map))
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for wi, bj in enumerate(buckets):
                if len(bj) <= 0:
                    continue
                futs.append(
                    ex.submit(
                        _worker,
                        args.config,
                        args.output_dir,
                        bj,
                        int(runtime_seed + 104729 * wi),
                        gen_cfg,
                        int(args.max_attempts_per_map),
                    )
                )
            for fut in as_completed(futs):
                results.extend(fut.result())

    results = sorted(results, key=lambda x: int(x["shard_idx"]))
    built_total = int(sum(int(x["count"]) for x in results))
    elapsed = float(time.perf_counter() - t0)

    meta = {
        "version": 1,
        "mode": "parametric_no_filter",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(runtime_seed),
        "total_maps": int(built_total),
        "target_total_maps": int(total_maps),
        "shard_size": int(shard_size),
        "num_shards": int(len(results)),
        "elapsed_sec": elapsed,
        "max_attempts_per_map": int(args.max_attempts_per_map),
        "gen_cfg": gen_cfg,
        "style_lock": {
            "difficulty_source": "topology/layout only",
            "human_traj_mode": "locked_from_config",
            "human_paper_exact_mode": "locked_from_config",
            "human_via_attraction_level": "locked_from_config",
            "human_teb_backend": "locked_from_config",
            "human_route_switch_fallback_enabled": "locked_from_config",
        },
        "shards": [{"file": x["file"], "count": int(x["count"])} for x in results],
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)

    print(f"✅ Parametric no-filter map bank built: total={built_total}, elapsed={elapsed:.2f}s")
    print(f"metadata: {meta_path}")

    do_eval = bool(args.run_baseline_eval) and (not bool(args.no_run_baseline_eval))
    if do_eval:
        eval_dir = os.path.join(args.output_dir, "baseline_eval")
        cmd = [
            sys.executable,
            os.path.join(ROOT, "scripts", "continual_trigger_baseline_med.py"),
            "--config", args.config,
            "--output-dir", eval_dir,
            "--use-disk-map-bank",
            "--disk-map-bank-dir", args.output_dir,
            "--no-intention-planner", "gvd_v5",
            "--no-report",
            "--follow-human-traj-motion",
            "--seeds", *[str(int(s)) for s in args.eval_seeds],
        ]
        print("[cmd]", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=ROOT)
        overall = _read_overall(os.path.join(eval_dir, "overall_stats.csv"))
        print(
            "baseline_eMED_paper="
            f"{float(overall['avg_emed_paper_over_seeds']):.6f} ± {float(overall['std_emed_paper_over_seeds']):.6f}"
        )


if __name__ == "__main__":
    main()
