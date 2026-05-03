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
from planner.replanning import astar_grid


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
    if int(np.sum(traj_lengths)) > 0:
        human_traj_concat = np.vstack(traj_list).astype(np.float32, copy=False)
    else:
        human_traj_concat = np.zeros((0, 2), dtype=np.float32)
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


def _path_len(path):
    p = np.asarray(path, dtype=np.float32)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(p[1:] - p[:-1], axis=1)))


def _route_metrics(env, inflated_map, human_traj, offset_m=1.8):
    iters = int(max(int(env.replan_astar_max_iter), 12000))
    s = env.start_pos_template
    g = env.goal_pos_template

    direct = astar_grid(inflated_map, s, g, env.res, inflate_obstacles=False, max_iter=iters)
    if direct is None or len(direct) <= 1:
        return None

    diag = (g - s).astype(np.float32)
    dnorm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.array([-diag[1], diag[0]], dtype=np.float32) / dnorm
    center = 0.5 * (s + g)
    low = -env.half_map_size + env.res
    high = env.half_map_size - env.res

    routes = []
    for sign in (+1.0, -1.0):
        wp = np.clip(center + sign * float(offset_m) * perp, low, high)
        p1 = astar_grid(inflated_map, s, wp, env.res, inflate_obstacles=False, max_iter=iters)
        if p1 is None or len(p1) <= 1:
            continue
        p2 = astar_grid(inflated_map, wp, g, env.res, inflate_obstacles=False, max_iter=iters)
        if p2 is None or len(p2) <= 1:
            continue
        routes.append(np.vstack((np.asarray(p1), np.asarray(p2)[1:])))

    if len(routes) < 2:
        return None

    idx_a = env._paths_to_grid(routes[0])
    idx_b = env._paths_to_grid(routes[1])
    set_a = set(map(tuple, idx_a.tolist()))
    set_b = set(map(tuple, idx_b.tolist()))
    overlap = float(len(set_a.intersection(set_b))) / float(max(1, min(len(set_a), len(set_b))))

    l0 = _path_len(direct)
    l1 = _path_len(routes[0])
    l2 = _path_len(routes[1])
    if l0 <= 1e-6:
        return None
    detour = float(min(l1, l2) / l0)
    asym = float(abs(l1 - l2) / max(1e-6, min(l1, l2)))

    straight = float(np.linalg.norm(g - s) + 1e-6)
    human_len = _path_len(human_traj)
    human_len_ratio = float(human_len / straight)

    # normalized difficulty score for distribution diagnostics
    s_detour = float(np.clip((detour - 1.0) / 0.7, 0.0, 1.0))
    s_split = float(np.clip((1.0 - overlap) / 0.7, 0.0, 1.0))
    s_human = float(np.clip((human_len_ratio - 1.0) / 0.9, 0.0, 1.0))
    score = 0.45 * s_detour + 0.35 * s_split + 0.20 * s_human

    return {
        "overlap": overlap,
        "detour_ratio": detour,
        "route_asym": asym,
        "human_len_ratio": human_len_ratio,
        "difficulty_score": float(score),
    }


def _accept(metrics, bands):
    return (
        bands["overlap_min"] <= metrics["overlap"] <= bands["overlap_max"]
        and bands["detour_min"] <= metrics["detour_ratio"] <= bands["detour_max"]
        and metrics["route_asym"] <= bands["asym_max"]
        and bands["human_len_min"] <= metrics["human_len_ratio"] <= bands["human_len_max"]
        and bands["score_min"] <= metrics["difficulty_score"] <= bands["score_max"]
    )


def _worker_build(config_path, output_dir, jobs, seed, bands, max_attempts_per_map, force_min, force_max, waypoint_offset):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["robot_path_smoothing"] = False
    cfg["env"]["worker_rank"] = 0
    cfg["env"]["worker_count"] = 1
    cfg["env"]["obstacle_count_min"] = int(force_min)
    cfg["env"]["obstacle_count_max"] = int(force_max)
    cfg["env"]["obstacle_count"] = int(round(0.5 * (float(force_min) + float(force_max))))
    cfg["env"]["replan_astar_max_iter"] = int(max(int(cfg["env"].get("replan_astar_max_iter", 3000)), 12000))

    random.seed(int(seed))
    np.random.seed(int(seed))
    env = SharedEnv(cfg)

    out = []
    for shard_idx, shard_count in jobs:
        cur_seed = int(seed + 9973 * (int(shard_idx) + 1))
        random.seed(cur_seed)
        np.random.seed(cur_seed)

        pool = []
        metrics_rows = []
        for _ in range(int(shard_count)):
            accepted = None
            accepted_m = None
            for _try in range(int(max_attempts_per_map)):
                base_map = np.zeros((env.grid_size, env.grid_size), dtype=np.uint8)
                env._generate_obstacles(base_map, target_count=int(force_min))
                env._apply_boundary_obstacles(base_map)
                env._sanitize_start_goal_zones(base_map)

                inflated_map = ndimage.binary_dilation(base_map, iterations=2).astype(np.uint8)
                env._apply_boundary_obstacles(inflated_map)
                env._sanitize_start_goal_zones(base_map, inflated_map)

                if not env._path_exists_for_pool(inflated_map):
                    continue

                gen = env._new_human_traj_generator(base_map)
                human_traj = gen.generate_human_like_trajectory(env.start_pos_template.copy(), env.goal_pos_template.copy())
                if human_traj is None or len(human_traj) <= 1:
                    continue

                m = _route_metrics(env, inflated_map, np.asarray(human_traj, dtype=np.float32), offset_m=float(waypoint_offset))
                if m is None:
                    continue
                if not _accept(m, bands):
                    continue

                accepted = {
                    "map": base_map,
                    "inflated_map": inflated_map,
                    "human_traj": np.asarray(human_traj, dtype=np.float32),
                }
                accepted_m = m
                break

            if accepted is None:
                raise RuntimeError(
                    f"homogeneous generation failed at shard={shard_idx}: attempts>{max_attempts_per_map}"
                )
            pool.append(accepted)
            metrics_rows.append(accepted_m)

        shard_file = f"shard_{int(shard_idx):05d}.npz"
        shard_path = os.path.join(output_dir, shard_file)
        count = _save_shard(pool, shard_path)

        m_file = f"metrics_{int(shard_idx):05d}.csv"
        m_path = os.path.join(output_dir, m_file)
        with open(m_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["overlap", "detour_ratio", "route_asym", "human_len_ratio", "difficulty_score"])
            w.writeheader()
            w.writerows(metrics_rows)

        out.append({"shard_idx": int(shard_idx), "file": shard_file, "metrics_file": m_file, "count": int(count)})
    return out


def _read_overall_stats(csv_path):
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def parse_args():
    p = argparse.ArgumentParser(description="Build homogeneous-difficulty map bank targeting eMED 1.3~1.4 without easy/hard mixture.")
    p.add_argument("--config", type=str, default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--total-maps", type=int, default=256)
    p.add_argument("--shard-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--force-obstacle-min", type=int, default=16)
    p.add_argument("--force-obstacle-max", type=int, default=16)
    p.add_argument("--waypoint-offset", type=float, default=1.9)
    p.add_argument("--max-attempts-per-map", type=int, default=320)

    # Homogeneous moderate-hard bands (not tail-heavy)
    p.add_argument("--overlap-min", type=float, default=0.48)
    p.add_argument("--overlap-max", type=float, default=0.82)
    p.add_argument("--detour-min", type=float, default=1.08)
    p.add_argument("--detour-max", type=float, default=1.55)
    p.add_argument("--asym-max", type=float, default=0.28)
    p.add_argument("--human-len-min", type=float, default=1.22)
    p.add_argument("--human-len-max", type=float, default=1.95)
    p.add_argument("--score-min", type=float, default=0.32)
    p.add_argument("--score-max", type=float, default=0.78)

    p.add_argument("--run-baseline-eval", action="store_true", default=True)
    p.add_argument("--no-run-baseline-eval", action="store_true")
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426])
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    runtime_seed = int(args.seed) if args.seed is not None else int(secrets.randbelow(2**31 - 1))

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

    bands = {
        "overlap_min": float(args.overlap_min),
        "overlap_max": float(args.overlap_max),
        "detour_min": float(args.detour_min),
        "detour_max": float(args.detour_max),
        "asym_max": float(args.asym_max),
        "human_len_min": float(args.human_len_min),
        "human_len_max": float(args.human_len_max),
        "score_min": float(args.score_min),
        "score_max": float(args.score_max),
    }

    print(f"⏳ Homogeneous map bank: total={total_maps}, shard_size={shard_size}, shards={len(jobs)}, workers={workers}")
    print(f"🎲 runtime_seed={runtime_seed}")
    print(f"🎯 bands={bands}")
    t0 = time.perf_counter()

    results = []
    if workers == 1:
        results.extend(
            _worker_build(
                args.config,
                args.output_dir,
                buckets[0],
                runtime_seed,
                bands,
                int(args.max_attempts_per_map),
                int(args.force_obstacle_min),
                int(args.force_obstacle_max),
                float(args.waypoint_offset),
            )
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for wi, bj in enumerate(buckets):
                if len(bj) <= 0:
                    continue
                futs.append(
                    ex.submit(
                        _worker_build,
                        args.config,
                        args.output_dir,
                        bj,
                        int(runtime_seed + 104729 * wi),
                        bands,
                        int(args.max_attempts_per_map),
                        int(args.force_obstacle_min),
                        int(args.force_obstacle_max),
                        float(args.waypoint_offset),
                    )
                )
            for fut in as_completed(futs):
                results.extend(fut.result())

    results = sorted(results, key=lambda x: int(x["shard_idx"]))
    built_total = int(sum(int(x["count"]) for x in results))
    elapsed = float(time.perf_counter() - t0)

    # Aggregate per-map metrics
    metric_files = [os.path.join(args.output_dir, x["metrics_file"]) for x in results]
    vals = {k: [] for k in ["overlap", "detour_ratio", "route_asym", "human_len_ratio", "difficulty_score"]}
    for mf in metric_files:
        with open(mf, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                for k in vals.keys():
                    vals[k].append(float(r[k]))

    def _stat(a):
        arr = np.asarray(a, dtype=np.float64)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "p10": float(np.percentile(arr, 10)),
            "p90": float(np.percentile(arr, 90)),
        }

    metric_stats = {k: _stat(v) for k, v in vals.items() if len(v) > 0}

    meta = {
        "version": 1,
        "mode": "homogeneous_target_emed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(runtime_seed),
        "total_maps": int(built_total),
        "target_total_maps": int(total_maps),
        "shard_size": int(shard_size),
        "num_shards": int(len(results)),
        "elapsed_sec": elapsed,
        "force_obstacle_min": int(args.force_obstacle_min),
        "force_obstacle_max": int(args.force_obstacle_max),
        "waypoint_offset": float(args.waypoint_offset),
        "bands": bands,
        "metric_stats": metric_stats,
        "shards": [{"file": x["file"], "count": int(x["count"]), "metrics_file": x["metrics_file"]} for x in results],
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=True, indent=2)

    print(f"✅ Homogeneous map bank built: total={built_total}, elapsed={elapsed:.2f}s")
    print(f"metadata: {meta_path}")

    do_eval = bool(args.run_baseline_eval) and (not bool(args.no_run_baseline_eval))
    if do_eval:
        eval_dir = os.path.join(args.output_dir, "baseline_eval")
        cmd = [
            sys.executable,
            os.path.join(ROOT, "scripts", "continual_trigger_baseline_med.py"),
            "--config",
            args.config,
            "--output-dir",
            eval_dir,
            "--use-disk-map-bank",
            "--disk-map-bank-dir",
            args.output_dir,
            "--no-intention-planner",
            "gvd_v5",
            "--no-report",
            "--follow-human-traj-motion",
            "--seeds",
            *[str(int(s)) for s in args.eval_seeds],
        ]
        print("[cmd]", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=ROOT)
        overall = _read_overall_stats(os.path.join(eval_dir, "overall_stats.csv"))
        print(
            "baseline_eMED_paper="
            f"{float(overall['avg_emed_paper_over_seeds']):.6f} ± {float(overall['std_emed_paper_over_seeds']):.6f}"
        )


if __name__ == "__main__":
    main()
