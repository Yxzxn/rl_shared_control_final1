#!/usr/bin/env python3
import argparse
import csv
import os
import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
import scipy.ndimage as ndimage

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _run(cmd: List[str], cwd: Path):
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _read_seeds(path: Path) -> List[int]:
    seeds: List[int] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seeds.append(int(r["seed"]))
    return seeds


def _nearest_label_ridge_mask(
    grid_map: np.ndarray,
    resolution: float,
    ridge_sigma: float = 0.75,
    ridge_clear_min: float = 0.10,
    center_refine_min_clear: float = 0.12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build obstacle-labeled GVD ridge mask (same spirit as planner/replanning.py):
    free cells where nearest obstacle label differs across neighbors.
    Returns (hard_ridge_mask, soft_score).
    """
    grid = np.asarray(grid_map, dtype=np.uint8)
    occ = grid == 1
    free = grid == 0
    clear = ndimage.distance_transform_edt(free.astype(np.uint8)).astype(np.float32) * float(resolution)

    labels, num_labels = ndimage.label(occ)
    if int(num_labels) < 2:
        # Fallback to EDT local-max ridge.
        local_max = ndimage.maximum_filter(clear, size=3, mode="nearest")
        ridge = (clear >= (local_max - 1e-6)) & free
        ridge &= (clear >= float(max(ridge_clear_min, center_refine_min_clear, 1.8 * float(resolution))))
        ridge_soft = ndimage.gaussian_filter(ridge.astype(np.float32), sigma=float(max(ridge_sigma, 0.1)))
        return ridge.astype(bool), ridge_soft.astype(np.float32)

    free01 = free.astype(np.uint8)
    _, idx = ndimage.distance_transform_edt(free01, return_indices=True)
    nearest_lbl = labels[idx[0], idx[1]]

    ridge = np.zeros_like(free, dtype=bool)
    nbrs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for dx, dy in nbrs:
        nb_lbl = np.roll(nearest_lbl, shift=(dx, dy), axis=(0, 1))
        nb_free = np.roll(free, shift=(dx, dy), axis=(0, 1))
        diff = free & nb_free & (nearest_lbl > 0) & (nb_lbl > 0) & (nearest_lbl != nb_lbl)
        ridge |= diff

    ridge &= clear >= float(max(ridge_clear_min, center_refine_min_clear, 1.8 * float(resolution)))
    ridge_soft = ndimage.gaussian_filter(ridge.astype(np.float32), sigma=float(max(ridge_sigma, 0.1)))
    return ridge.astype(bool), ridge_soft.astype(np.float32)


def _grid_to_world(mask: np.ndarray, resolution: float) -> np.ndarray:
    h = int(mask.shape[0])
    half = (float(h) * float(resolution)) / 2.0
    gx, gy = np.where(mask)
    if len(gx) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    x = gx.astype(np.float32) * float(resolution) - half
    y = gy.astype(np.float32) * float(resolution) - half
    return np.stack([x, y], axis=1).astype(np.float32)


def _load_replan_paths(npz_obj) -> List[np.ndarray]:
    if "replan_path_stack" not in npz_obj or "replan_path_len" not in npz_obj:
        return []
    stack = np.asarray(npz_obj["replan_path_stack"], dtype=np.float32)
    lens = np.asarray(npz_obj["replan_path_len"], dtype=np.int32)
    out: List[np.ndarray] = []
    for i in range(len(lens)):
        n = int(lens[i])
        if n <= 1:
            continue
        p = np.asarray(stack[i, :n], dtype=np.float32)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) > 1:
            out.append(p)
    return out


def _plot_overlay(
    npz_path: Path,
    out_png: Path,
    resolution: float,
    ridge_sigma: float,
    ridge_soft_thr: float,
):
    with np.load(npz_path, allow_pickle=False) as d:
        grid_map = np.asarray(d["map"], dtype=np.uint8)
        robot = np.asarray(d["robot_traj"], dtype=np.float32)
        human = np.asarray(d["human_traj"], dtype=np.float32)
        start = np.asarray(d["start_world"], dtype=np.float32)
        goal = np.asarray(d["goal_world"], dtype=np.float32)
        replan_points = np.asarray(d["replan_points"], dtype=np.float32) if "replan_points" in d.files else np.zeros((0, 2), dtype=np.float32)
        invalid_points = np.asarray(d["invalid_replan_points"], dtype=np.float32) if "invalid_replan_points" in d.files else np.zeros((0, 2), dtype=np.float32)
        replan_paths = _load_replan_paths(d)

    ridge_hard, ridge_soft = _nearest_label_ridge_mask(
        grid_map=grid_map,
        resolution=float(resolution),
        ridge_sigma=float(ridge_sigma),
    )
    ridge_vis = ridge_soft >= float(ridge_soft_thr)
    ridge_pts = _grid_to_world(ridge_vis, float(resolution))

    half_map = (float(grid_map.shape[0]) * float(resolution)) / 2.0
    extent = [-half_map, half_map, -half_map, half_map]

    fig, ax = plt.subplots(1, 1, figsize=(8.8, 8.2), constrained_layout=True)
    ax.imshow(grid_map.T, origin="lower", extent=extent, cmap="gray_r", alpha=1.0)

    if len(ridge_pts) > 0:
        ax.scatter(
            ridge_pts[:, 0],
            ridge_pts[:, 1],
            s=3.0,
            c="#00bcd4",
            alpha=0.42,
            linewidths=0.0,
            label="GVD skeleton",
            zorder=2,
        )
    if len(human) > 0:
        ax.plot(human[:, 0], human[:, 1], color="#1f77b4", lw=1.9, alpha=0.95, label="human traj", zorder=4)
    if len(robot) > 0:
        ax.plot(robot[:, 0], robot[:, 1], color="#2ca02c", lw=1.6, alpha=0.95, label="robot traj", zorder=5)
    for i, p in enumerate(replan_paths):
        ax.plot(
            p[:, 0],
            p[:, 1],
            color="#d62728",
            lw=1.1,
            alpha=0.70,
            label="replan path" if i == 0 else None,
            zorder=6,
        )
    if len(replan_points) > 0:
        ax.scatter(replan_points[:, 0], replan_points[:, 1], c="#d62728", s=18, label="replan points", zorder=7)
    if len(invalid_points) > 0:
        ax.scatter(invalid_points[:, 0], invalid_points[:, 1], c="#ff7f0e", s=22, marker="x", label="invalid replans", zorder=7)

    ax.scatter([float(start[0])], [float(start[1])], c="green", s=45, label="start", zorder=8)
    ax.scatter([float(goal[0])], [float(goal[1])], c="red", s=45, label="goal", zorder=8)

    ax.set_title("Rollout with GVD Skeleton Overlay")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.18)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=180)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Run fincompare-like rollout and export report with GVD skeleton overlay.")
    p.add_argument(
        "--base-fincompare-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "fincompare_20260427_final"),
        help="Directory containing selected_seeds.csv from fincompare.",
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            ROOT
            / "experiments"
            / "subtrain3_20m_rebuild_official_20260427_050320"
            / "runtime_copy"
            / "checkpoints"
            / "model_step_20000000.pth"
        ),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "fincompare_gvd_overlay"),
    )
    p.add_argument(
        "--resolution",
        type=float,
        default=0.05,
    )
    p.add_argument(
        "--ridge-sigma",
        type=float,
        default=0.75,
    )
    p.add_argument(
        "--ridge-soft-thr",
        type=float,
        default=0.08,
        help="Threshold on gaussian-smoothed ridge score for drawing.",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        default=[],
        help="Optional explicit seed list. If empty, use selected_seeds.csv in base-fincompare-dir.",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional rollout truncation for faster diagnostics.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    base_dir = Path(args.base_fincompare_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    rollout_dir = out_dir / "rollout"
    ckpt = Path(args.checkpoint).resolve()

    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    if args.seeds:
        seeds = [int(s) for s in args.seeds]
    else:
        seeds_csv = base_dir / "selected_seeds.csv"
        if not seeds_csv.exists():
            raise FileNotFoundError(f"selected_seeds.csv not found: {seeds_csv}")
        seeds = _read_seeds(seeds_csv)

    # 1) rollout with existing script
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "model_policy_rollout_batch.py"),
        "--output-dir",
        str(rollout_dir),
        "--checkpoint",
        str(ckpt),
        "--deterministic",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    if args.max_frames is not None:
        cmd.extend(["--max-frames", str(int(args.max_frames))])
    _run(cmd, cwd=ROOT)

    # 2) draw overlay for each seed
    drawn = 0
    for s in seeds:
        npz = rollout_dir / f"map_seed_{s}" / "arrays.npz"
        if not npz.exists():
            continue
        out_png = rollout_dir / f"map_seed_{s}" / "report_gvd.png"
        _plot_overlay(
            npz_path=npz,
            out_png=out_png,
            resolution=float(args.resolution),
            ridge_sigma=float(args.ridge_sigma),
            ridge_soft_thr=float(args.ridge_soft_thr),
        )
        drawn += 1

    # index csv
    idx_csv = out_dir / "gvd_overlay_index.csv"
    with open(idx_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "report_png", "report_gvd_png", "arrays_npz"])
        for s in seeds:
            seed_dir = rollout_dir / f"map_seed_{s}"
            w.writerow(
                [
                    s,
                    str(seed_dir / "report.png"),
                    str(seed_dir / "report_gvd.png"),
                    str(seed_dir / "arrays.npz"),
                ]
            )

    print("\n=== fincompare_gvd_overlay done ===")
    print("output_dir:", out_dir)
    print("rollout_dir:", rollout_dir)
    print("drawn_gvd_reports:", drawn)
    print("index_csv:", idx_csv)


if __name__ == "__main__":
    main()
