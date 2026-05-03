#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.trajectory_gen import VoronoiTrajectoryGenerator  # noqa: E402


def _path_len(path: np.ndarray) -> float:
    p = np.asarray(path, dtype=np.float32)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _curv_mean(path: np.ndarray) -> float:
    p = np.asarray(path, dtype=np.float32)
    if len(p) < 3:
        return 0.0
    d = np.diff(p, axis=0)
    n = np.linalg.norm(d, axis=1) + 1e-9
    u = d / n[:, None]
    dot = np.sum(u[:-1] * u[1:], axis=1)
    dot = np.clip(dot, -1.0, 1.0)
    ang = np.arccos(dot)
    return float(np.mean(np.abs(ang))) if len(ang) > 0 else 0.0


def _to_keyset(idx_path: np.ndarray) -> set:
    arr = np.asarray(idx_path, dtype=np.int32)
    return set(map(tuple, arr.tolist()))


def _topology_overlap(a_idx: np.ndarray, b_idx: np.ndarray) -> float:
    if len(a_idx) == 0 or len(b_idx) == 0:
        return 0.0
    sa = _to_keyset(a_idx)
    sb = _to_keyset(b_idx)
    return float(len(sa.intersection(sb))) / float(max(1, min(len(sa), len(sb))))


def _idx_to_world(idx_path: np.ndarray, gen: VoronoiTrajectoryGenerator) -> np.ndarray:
    arr = np.asarray(idx_path, dtype=np.int32)
    if len(arr) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray([gen._idx_to_pos(p) for p in arr], dtype=np.float32)


def _load_maps(pool_dir: Path, max_maps: int) -> List[Tuple[str, int, np.ndarray]]:
    maps: List[Tuple[str, int, np.ndarray]] = []
    for shard in sorted(pool_dir.glob("shard_*.npz")):
        d = np.load(shard, allow_pickle=False)
        mm = d["maps"]
        for i in range(mm.shape[0]):
            maps.append((shard.name, i, np.asarray(mm[i], dtype=np.uint8)))
            if max_maps > 0 and len(maps) >= max_maps:
                return maps
    return maps


def _gen_one(
    base_map: np.ndarray,
    seed: int,
    res: float,
    start: np.ndarray,
    goal: np.ndarray,
    params: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(int(seed))
    g = VoronoiTrajectoryGenerator(
        base_map,
        res,
        via_attraction_level=5,
        paper_exact_mode=True,
        teb_backend="teb_like",
        route_switch_fallback_enabled=False,
        paper_path_len_ratio_cap=params["cap"],
        paper_force_via_level=params["via"],
        paper_sigma_scale=params["sigma"],
        paper_fair_iters=params["fair_iters"],
        paper_fair_alpha=params["fair_alpha"],
    )
    traj = g.generate_human_like_trajectory(start, goal)
    sel_idx = np.asarray(g.last_debug.get("selected_path_idx", np.zeros((0, 2), dtype=np.int32)), dtype=np.int32)
    sel_world = _idx_to_world(sel_idx, g)
    return np.asarray(traj, dtype=np.float32), sel_idx, sel_world


def main():
    ap = argparse.ArgumentParser(description="Plot old/new human trajectories on SAME map with topology-consistent route.")
    ap.add_argument("--pool-dir", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    ap.add_argument("--output-dir", type=str, default=str(ROOT / "diagnostics" / "old_new_human_same_topology"))
    ap.add_argument("--max-maps-search", type=int, default=80)
    ap.add_argument("--seed-start", type=int, default=20260427)
    ap.add_argument("--seed-tries-per-map", type=int, default=64)
    ap.add_argument("--topo-overlap-thresh", type=float, default=0.92)
    ap.add_argument("--resolution", type=float, default=0.05)
    args = ap.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = Path(args.pool_dir).resolve()

    start = np.array([-4.0, -4.0], dtype=np.float32)
    goal = np.array([4.0, 4.0], dtype=np.float32)
    res = float(args.resolution)
    half = (200 * res) / 2.0

    old_params = {"cap": 1.65, "via": 5, "sigma": 0.35, "fair_iters": 12, "fair_alpha": 0.06}
    new_params = {"cap": 2.4, "via": 4, "sigma": 0.42, "fair_iters": 10, "fair_alpha": 0.08}

    maps = _load_maps(pool_dir, max_maps=int(args.max_maps_search))
    chosen: Optional[Tuple[str, int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = None

    seed_base = int(args.seed_start)
    for mi, (shard_name, local_idx, base_map) in enumerate(maps):
        for k in range(int(args.seed_tries_per_map)):
            seed = seed_base + mi * 1000 + k
            old_traj, old_sel_idx, old_sel_w = _gen_one(base_map, seed, res, start, goal, old_params)
            new_traj, new_sel_idx, new_sel_w = _gen_one(base_map, seed, res, start, goal, new_params)
            ov = _topology_overlap(old_sel_idx, new_sel_idx)
            if ov >= float(args.topo_overlap_thresh) and len(old_traj) >= 2 and len(new_traj) >= 2:
                chosen = (
                    shard_name,
                    local_idx,
                    seed,
                    base_map,
                    old_traj,
                    new_traj,
                    old_sel_w,
                    new_sel_w,
                    ov,
                )
                break
        if chosen is not None:
            break

    if chosen is None:
        raise RuntimeError("No topology-consistent pair found. Increase --max-maps-search or --seed-tries-per-map.")

    shard_name, local_idx, seed, base_map, old_traj, new_traj, old_sel_w, new_sel_w, ov = chosen

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 9.5), dpi=130)
    ax.imshow(
        np.asarray(base_map, dtype=np.uint8).T,
        origin="lower",
        extent=[-half, half, -half, half],
        cmap="gray_r",
        alpha=0.30,
    )
    if len(old_sel_w) > 1:
        ax.plot(old_sel_w[:, 0], old_sel_w[:, 1], "--", color="#1f77b4", lw=1.8, alpha=0.9, label="Old selected topology")
    if len(new_sel_w) > 1:
        ax.plot(new_sel_w[:, 0], new_sel_w[:, 1], "--", color="#ff7f0e", lw=1.8, alpha=0.9, label="New selected topology")
    ax.plot(old_traj[:, 0], old_traj[:, 1], color="#1f77b4", lw=2.8, label="Old human traj")
    ax.plot(new_traj[:, 0], new_traj[:, 1], color="#ff7f0e", lw=2.8, label="New human traj")
    ax.scatter([start[0]], [start[1]], c="green", s=60, marker="o", label="Start")
    ax.scatter([goal[0]], [goal[1]], c="red", s=60, marker="*", label="Goal")
    ax.set_aspect("equal")
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.grid(alpha=0.18)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(
        f"Same map old/new human traj (topology-aligned)\n"
        f"shard={shard_name}, idx={local_idx}, seed={seed}, overlap={ov:.3f}\n"
        f"old_len={_path_len(old_traj):.3f}, new_len={_path_len(new_traj):.3f}, "
        f"old_curv={_curv_mean(old_traj):.4f}, new_curv={_curv_mean(new_traj):.4f}"
    )

    out_png = out_dir / "old_new_human_same_topology.png"
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    out_csv = out_dir / "old_new_human_same_topology_metrics.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "shard",
                "local_idx",
                "seed",
                "topology_overlap",
                "old_len",
                "new_len",
                "old_curv_mean",
                "new_curv_mean",
            ]
        )
        w.writerow(
            [
                shard_name,
                local_idx,
                seed,
                ov,
                _path_len(old_traj),
                _path_len(new_traj),
                _curv_mean(old_traj),
                _curv_mean(new_traj),
            ]
        )

    print("output_png:", out_png)
    print("output_csv:", out_csv)
    print("picked:", shard_name, local_idx, seed, "overlap=", ov)


if __name__ == "__main__":
    main()

