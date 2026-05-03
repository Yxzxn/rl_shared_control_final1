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
from datetime import datetime, timezone

import numpy as np
import yaml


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


def _worker_build_shards(config_path, output_dir, jobs, seed):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["paper_strict_mapgen"] = True
    cfg["env"]["paper_semantic_strict"] = True
    cfg["env"]["map_pool_require_diverse_routes"] = False
    cfg["env"]["boundary_obstacle_thickness_m"] = 0.0
    cfg["env"]["human_paper_path_len_ratio_cap"] = None
    # Build-time hard isolation: disable robot execution-path smoothing to
    # avoid any coupling with training-only path post-processing settings.
    # Human trajectory generation still comes exclusively from trajectory_gen.
    cfg["env"]["robot_path_smoothing"] = False
    cfg["env"]["worker_rank"] = 0
    cfg["env"]["worker_count"] = 1

    random.seed(int(seed))
    np.random.seed(int(seed))
    env = SharedEnv(cfg)

    out = []
    for shard_idx, shard_count in jobs:
        cur_seed = int(seed + 9973 * (int(shard_idx) + 1))
        random.seed(cur_seed)
        np.random.seed(cur_seed)
        env.map_pool = []
        env._build_map_pool(int(shard_count))
        shard_file = f"shard_{int(shard_idx):05d}.npz"
        shard_path = os.path.join(output_dir, shard_file)
        count = _save_shard(env.map_pool, shard_path)
        out.append(
            {
                "shard_idx": int(shard_idx),
                "file": shard_file,
                "count": int(count),
            }
        )
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Build disk-backed map bank shards for training.")
    parser.add_argument("--config", type=str, default=os.path.join(ROOT, "config.yaml"))
    parser.add_argument("--output-dir", type=str, default=os.path.join(ROOT, "data", "map_bank_20k"))
    parser.add_argument("--total-maps", type=int, default=20000)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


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

    print(
        f"⏳ Building map bank: total={total_maps}, shard_size={shard_size}, "
        f"shards={len(jobs)}, workers={workers}"
    )
    print(f"🎲 runtime_seed={runtime_seed}")
    t0 = time.perf_counter()

    results = []
    if workers == 1:
        results.extend(_worker_build_shards(args.config, args.output_dir, buckets[0], runtime_seed))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = []
            for wi, bj in enumerate(buckets):
                if len(bj) <= 0:
                    continue
                fut = ex.submit(
                    _worker_build_shards,
                    args.config,
                    args.output_dir,
                    bj,
                    int(runtime_seed + 104729 * wi),
                )
                futs.append(fut)
            for fut in as_completed(futs):
                results.extend(fut.result())

    results = sorted(results, key=lambda x: int(x["shard_idx"]))
    built_total = int(sum(int(x["count"]) for x in results))
    elapsed = float(time.perf_counter() - t0)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    env_cfg = cfg.get("env", {})
    metadata = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_maps": int(built_total),
        "target_total_maps": int(total_maps),
        "shard_size": int(shard_size),
        "num_shards": int(len(results)),
        "map_size": float(env_cfg.get("map_size", 10.0)),
        "resolution": float(env_cfg.get("resolution", 0.1)),
        "grid_size": int(round(float(env_cfg.get("map_size", 10.0)) / float(env_cfg.get("resolution", 0.1)))),
        "shards": [{"file": x["file"], "count": int(x["count"])} for x in results],
        "elapsed_sec": elapsed,
        "seed": int(runtime_seed),
    }
    meta_path = os.path.join(args.output_dir, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=True, indent=2)

    print(
        f"✅ Map bank built: total={built_total}, shards={len(results)}, "
        f"elapsed={elapsed:.2f}s, out={args.output_dir}"
    )
    print(f"metadata: {meta_path}")


if __name__ == "__main__":
    main()
