#!/usr/bin/env python3
import argparse
import copy
import json
import math
import os
import random
import secrets
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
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


def _path_len(path: np.ndarray) -> float:
    if path is None or len(path) < 2:
        return 0.0
    d = np.linalg.norm(np.asarray(path)[1:] - np.asarray(path)[:-1], axis=1)
    return float(np.sum(d))


@dataclass
class GateCfg:
    mode: str
    overlap_max: float
    detour_min: float
    waypoint_offset: float


def _route_gate(env: SharedEnv, inflated_map: np.ndarray, gate: GateCfg) -> bool:
    if str(gate.mode) == "env_diverse":
        return bool(env._has_diverse_routes(inflated_map))

    direct = astar_grid(
        inflated_map,
        env.start_pos_template,
        env.goal_pos_template,
        env.res,
        inflate_obstacles=False,
        max_iter=env.replan_astar_max_iter,
    )
    if direct is None or len(direct) <= 1:
        return False

    diag = (env.goal_pos_template - env.start_pos_template).astype(np.float32)
    dnorm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.array([-diag[1], diag[0]], dtype=np.float32) / dnorm
    center = 0.5 * (env.start_pos_template + env.goal_pos_template)
    offset = float(gate.waypoint_offset)
    waypoints = [center + offset * perp, center - offset * perp]
    low = -env.half_map_size + env.res
    high = env.half_map_size - env.res
    waypoints = [np.clip(wp, low, high) for wp in waypoints]

    routes = []
    for wp in waypoints:
        p_a = astar_grid(inflated_map, env.start_pos_template, wp, env.res, inflate_obstacles=False, max_iter=env.replan_astar_max_iter)
        if p_a is None or len(p_a) <= 1:
            continue
        p_b = astar_grid(inflated_map, wp, env.goal_pos_template, env.res, inflate_obstacles=False, max_iter=env.replan_astar_max_iter)
        if p_b is None or len(p_b) <= 1:
            continue
        routes.append(np.vstack((np.asarray(p_a), np.asarray(p_b)[1:])))

    if len(routes) < 2:
        return False

    idx_a = env._paths_to_grid(routes[0])
    idx_b = env._paths_to_grid(routes[1])
    set_a = set(map(tuple, idx_a.tolist()))
    set_b = set(map(tuple, idx_b.tolist()))
    overlap = float(len(set_a.intersection(set_b))) / float(max(1, min(len(set_a), len(set_b))))

    direct_len = _path_len(np.asarray(direct, dtype=np.float32))
    ra_len = _path_len(np.asarray(routes[0], dtype=np.float32))
    rb_len = _path_len(np.asarray(routes[1], dtype=np.float32))
    best_alt = min(ra_len, rb_len)
    if direct_len <= 1e-6:
        return False
    detour_ratio = best_alt / direct_len

    return (overlap <= float(gate.overlap_max)) and (detour_ratio >= float(gate.detour_min))


def _build_one_map_strict(env: SharedEnv, gate: GateCfg, max_attempts: int):
    for _ in range(int(max_attempts)):
        # Use the environment's native map generation as candidate source, but
        # accept into final bank only if it passes one unified strict gate.
        env.map_pool = []
        env._build_map_pool(1)
        if len(env.map_pool) <= 0:
            continue
        cand = env.map_pool[0]
        base_map = np.asarray(cand["map"], dtype=np.uint8)
        inflated_map = np.asarray(cand["inflated_map"], dtype=np.uint8)
        human_traj = np.asarray(cand["human_traj"], dtype=np.float32)

        if not _route_gate(env, inflated_map, gate):
            continue
        if human_traj is None or len(human_traj) <= 1:
            continue

        return {
            "map": base_map,
            "inflated_map": inflated_map,
            "human_traj": np.asarray(human_traj, dtype=np.float32),
        }

    return None


def _worker_build_shards_strict(
    config_path,
    output_dir,
    jobs,
    seed,
    gate_cfg: GateCfg,
    max_attempts_per_map: int,
    force_obstacle_min: int,
    force_obstacle_max: int,
):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["robot_path_smoothing"] = False
    cfg["env"]["worker_rank"] = 0
    cfg["env"]["worker_count"] = 1
    cfg["env"]["replan_astar_max_iter"] = int(max(int(cfg["env"].get("replan_astar_max_iter", 3000)), 12000))
    # Enforce a unified obstacle-count regime to avoid mixed easy/hard map modes.
    cfg["env"]["obstacle_count_min"] = int(force_obstacle_min)
    cfg["env"]["obstacle_count_max"] = int(force_obstacle_max)
    cfg["env"]["obstacle_count"] = int(
        round(0.5 * (float(cfg["env"]["obstacle_count_min"]) + float(cfg["env"]["obstacle_count_max"])))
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
        total_attempts = 0
        for _ in range(int(shard_count)):
            sample = _build_one_map_strict(env, gate_cfg, int(max_attempts_per_map))
            total_attempts += int(max_attempts_per_map)
            if sample is None:
                raise RuntimeError(
                    f"strict generation failed at shard={shard_idx}: exceeded max_attempts_per_map={max_attempts_per_map}"
                )
            pool.append(sample)

        shard_file = f"shard_{int(shard_idx):05d}.npz"
        shard_path = os.path.join(output_dir, shard_file)
        count = _save_shard(pool, shard_path)
        out.append({"shard_idx": int(shard_idx), "file": shard_file, "count": int(count), "attempt_budget": int(total_attempts)})
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Build strict-uniform-diverse map bank without fallback mixing.")
    p.add_argument("--config", type=str, default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--total-maps", type=int, default=256)
    p.add_argument("--shard-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--route-gate-mode", type=str, default="env_diverse", choices=["env_diverse", "enhanced"])
    p.add_argument("--force-obstacle-min", type=int, default=16)
    p.add_argument("--force-obstacle-max", type=int, default=16)
    p.add_argument("--overlap-max", type=float, default=0.74)
    p.add_argument("--detour-min", type=float, default=1.10)
    p.add_argument("--waypoint-offset", type=float, default=1.9)
    p.add_argument("--max-attempts-per-map", type=int, default=140)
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

    gate = GateCfg(
        mode=str(args.route_gate_mode),
        overlap_max=float(args.overlap_max),
        detour_min=float(args.detour_min),
        waypoint_offset=float(args.waypoint_offset),
    )

    print(
        f"⏳ Strict map bank: total={total_maps}, shard_size={shard_size}, shards={len(jobs)}, workers={workers}"
    )
    print(
        f"🎲 runtime_seed={runtime_seed} | gate_mode={gate.mode} "
        f"| gate(overlap<={gate.overlap_max}, detour>={gate.detour_min}, offset={gate.waypoint_offset})"
    )
    print(
        f"🧱 obstacle_count forced to [{int(args.force_obstacle_min)}, {int(args.force_obstacle_max)}]"
    )
    t0 = time.perf_counter()

    results = []
    if workers == 1:
        results.extend(
            _worker_build_shards_strict(
                args.config,
                args.output_dir,
                buckets[0],
                runtime_seed,
                gate,
                int(args.max_attempts_per_map),
                int(args.force_obstacle_min),
                int(args.force_obstacle_max),
            )
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for wi, bj in enumerate(buckets):
                if not bj:
                    continue
                futs.append(
                    ex.submit(
                        _worker_build_shards_strict,
                        args.config,
                        args.output_dir,
                        bj,
                        int(runtime_seed + 104729 * wi),
                        gate,
                        int(args.max_attempts_per_map),
                        int(args.force_obstacle_min),
                        int(args.force_obstacle_max),
                    )
                )
            for fut in as_completed(futs):
                results.extend(fut.result())

    results = sorted(results, key=lambda x: int(x["shard_idx"]))
    built_total = int(sum(int(x["count"]) for x in results))
    elapsed = float(time.perf_counter() - t0)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg.get("env", {})
    metadata = {
        "version": 2,
        "mode": "strict_uniform_diverse",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_maps": int(built_total),
        "target_total_maps": int(total_maps),
        "shard_size": int(shard_size),
        "num_shards": int(len(results)),
        "seed": int(runtime_seed),
        "elapsed_sec": elapsed,
        "gate": {
            "mode": str(gate.mode),
            "overlap_max": float(gate.overlap_max),
            "detour_min": float(gate.detour_min),
            "waypoint_offset": float(gate.waypoint_offset),
            "max_attempts_per_map": int(args.max_attempts_per_map),
        },
        "env": {
            "map_size": float(env_cfg.get("map_size", 10.0)),
            "resolution": float(env_cfg.get("resolution", 0.1)),
            "obstacle_count_min": int(env_cfg.get("obstacle_count_min", 14)),
            "obstacle_count_max": int(env_cfg.get("obstacle_count_max", 16)),
        },
        "shards": [{"file": x["file"], "count": int(x["count"])} for x in results],
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=True, indent=2)

    print(f"✅ Strict map bank built: total={built_total}, shards={len(results)}, elapsed={elapsed:.2f}s")
    print(f"metadata: {meta_path}")


if __name__ == "__main__":
    main()
