import argparse
import csv
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Visualize continual-trigger baseline trajectories from "
            "continual_trigger_baseline_med.py outputs."
        )
    )
    p.add_argument(
        "--baseline-dir",
        type=str,
        required=True,
        help=(
            "Directory produced by continual_trigger_baseline_med.py, "
            "containing map_seed_*/arrays.npz"
        ),
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for rendered figures. Default: <baseline-dir>/plots",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="*",
        default=None,
        help="Optional subset of seeds to render. Default: all map_seed_* folders.",
    )
    p.add_argument(
        "--gallery-cols",
        type=int,
        default=3,
        help="Number of columns for gallery image.",
    )
    p.add_argument(
        "--show-all-replans",
        action="store_true",
        default=True,
        help="Render all replanned paths (default true).",
    )
    p.add_argument(
        "--no-show-all-replans",
        action="store_true",
        help="Render only the last few replanned paths.",
    )
    p.add_argument(
        "--last-replans",
        type=int,
        default=8,
        help="When not showing all replans, render last N replanned paths.",
    )
    return p.parse_args()


def _discover_seed_dirs(baseline_dir: Path, picked: Optional[List[int]]) -> List[Path]:
    subs = sorted([p for p in baseline_dir.glob("map_seed_*") if p.is_dir()])
    if picked is None or len(picked) == 0:
        return subs
    picked_set = {int(s) for s in picked}
    out = []
    for p in subs:
        m = re.match(r"map_seed_(\d+)$", p.name)
        if m is None:
            continue
        sid = int(m.group(1))
        if sid in picked_set:
            out.append(p)
    return out


def _safe_npz_get(z: np.lib.npyio.NpzFile, key: str, fallback):
    if key in z.files:
        return z[key]
    return fallback


def _split_replan_paths(
    concat: np.ndarray, offsets: np.ndarray, lengths: np.ndarray
) -> List[np.ndarray]:
    paths: List[np.ndarray] = []
    if concat.ndim != 2 or concat.shape[1] != 2:
        return paths
    if offsets.ndim != 1 or lengths.ndim != 1:
        return paths
    n = min(int(len(offsets)), int(len(lengths)))
    for i in range(n):
        st = int(offsets[i])
        ln = int(lengths[i])
        if st < 0 or ln <= 0 or (st + ln) > len(concat):
            continue
        seg = np.asarray(concat[st : st + ln], dtype=np.float32)
        if len(seg) >= 2:
            paths.append(seg)
    return paths


def _render_one(
    arrays_npz: Path,
    out_png: Path,
    show_all_replans: bool,
    last_replans: int,
):
    z = np.load(str(arrays_npz))
    occ_map = np.asarray(_safe_npz_get(z, "map", np.zeros((0, 0), dtype=np.uint8)))
    human = np.asarray(_safe_npz_get(z, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    robot = np.asarray(_safe_npz_get(z, "robot_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    concat = np.asarray(
        _safe_npz_get(z, "replan_paths_concat", np.zeros((0, 2), dtype=np.float32)),
        dtype=np.float32,
    )
    offsets = np.asarray(
        _safe_npz_get(z, "replan_path_offsets", np.zeros((0,), dtype=np.int32)),
        dtype=np.int32,
    )
    lengths = np.asarray(
        _safe_npz_get(z, "replan_path_lengths", np.zeros((0,), dtype=np.int32)),
        dtype=np.int32,
    )
    decision_frames = np.asarray(
        _safe_npz_get(z, "replan_decision_frames", np.zeros((0,), dtype=np.int32)),
        dtype=np.int32,
    )
    start = np.asarray(_safe_npz_get(z, "start", np.zeros((2,), dtype=np.float32)), dtype=np.float32).reshape(-1)[:2]
    goal = np.asarray(_safe_npz_get(z, "goal", np.zeros((2,), dtype=np.float32)), dtype=np.float32).reshape(-1)[:2]
    res = float(np.asarray(_safe_npz_get(z, "resolution", np.asarray([0.05], dtype=np.float32))).reshape(-1)[0])
    seed = int(np.asarray(_safe_npz_get(z, "seed", np.asarray([-1], dtype=np.int64))).reshape(-1)[0])

    replan_paths = _split_replan_paths(concat, offsets, lengths)
    if (not show_all_replans) and len(replan_paths) > int(max(last_replans, 1)):
        replan_paths = replan_paths[-int(max(last_replans, 1)) :]

    fig, ax = plt.subplots(1, 1, figsize=(8.4, 7.4), constrained_layout=True)
    if occ_map.ndim == 2 and occ_map.size > 0:
        grid = int(occ_map.shape[0])
        half = 0.5 * float(grid) * float(res)
        extent = [-half, half, -half, half]
        ax.imshow(occ_map.T, origin="lower", extent=extent, cmap="gray_r")

    if len(human) > 0:
        ax.plot(human[:, 0], human[:, 1], color="#1f77b4", lw=2.1, alpha=0.95, label="human traj")
    if len(robot) > 0:
        ax.plot(robot[:, 0], robot[:, 1], color="#2ca02c", lw=1.9, alpha=0.92, label="robot traj")

    if len(replan_paths) > 0:
        first_label = True
        total = len(replan_paths)
        for i, rp in enumerate(replan_paths):
            recent = (i >= max(0, total - 8))
            ax.plot(
                rp[:, 0],
                rp[:, 1],
                color="#d62728",
                lw=(1.4 if recent else 1.0),
                alpha=(0.35 if recent else 0.18),
                label=("replanned path(s)" if first_label else None),
            )
            first_label = False

    if len(robot) > 0 and len(decision_frames) > 0:
        pts = []
        for fr in decision_frames:
            if 0 <= int(fr) < len(robot):
                pts.append(robot[int(fr)])
        if len(pts) > 0:
            p = np.asarray(pts, dtype=np.float32)
            ax.scatter(
                p[:, 0],
                p[:, 1],
                s=14,
                c="#d62728",
                alpha=0.8,
                edgecolors="none",
                label="replan decisions",
            )

    if len(start) == 2:
        ax.scatter([start[0]], [start[1]], c="green", s=62, edgecolors="black", linewidths=0.4, label="start")
    if len(goal) == 2:
        ax.scatter([goal[0]], [goal[1]], c="red", s=62, edgecolors="black", linewidths=0.4, label="goal")

    ax.set_title(f"Continual Baseline Trajectories (No Intention Domain) | seed={seed}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(str(out_png), dpi=180)
    plt.close(fig)

    return {
        "seed": int(seed),
        "robot_points": int(len(robot)),
        "human_points": int(len(human)),
        "replan_count": int(len(_split_replan_paths(concat, offsets, lengths))),
    }


def _render_gallery(image_paths: List[Path], out_png: Path, cols: int):
    imgs = []
    labels = []
    for p in image_paths:
        if p.exists():
            imgs.append(plt.imread(str(p)))
            labels.append(p.parent.name)
    if len(imgs) == 0:
        return
    cols = max(1, int(cols))
    rows = int(math.ceil(len(imgs) / float(cols)))
    fig, axs = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.2 * rows), constrained_layout=True)
    if rows == 1 and cols == 1:
        axs = np.asarray([[axs]])
    elif rows == 1:
        axs = np.asarray([axs])
    elif cols == 1:
        axs = np.asarray([[a] for a in axs])

    k = 0
    for r in range(rows):
        for c in range(cols):
            ax = axs[r, c]
            ax.axis("off")
            if k < len(imgs):
                ax.imshow(imgs[k])
                ax.set_title(labels[k], fontsize=10)
            k += 1
    fig.savefig(str(out_png), dpi=160)
    plt.close(fig)


def main():
    args = _parse_args()
    baseline_dir = Path(args.baseline_dir).resolve()
    if not baseline_dir.exists():
        raise FileNotFoundError(f"baseline_dir not found: {baseline_dir}")
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (baseline_dir / "plots")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    show_all = bool(args.show_all_replans) and (not bool(args.no_show_all_replans))
    seed_dirs = _discover_seed_dirs(baseline_dir, args.seeds)
    if len(seed_dirs) == 0:
        raise RuntimeError(f"no map_seed_* dirs found in {baseline_dir}")

    rows: List[Dict[str, object]] = []
    rendered_images: List[Path] = []
    for sd in seed_dirs:
        arrays_npz = sd / "arrays.npz"
        if not arrays_npz.exists():
            print(f"[skip] arrays.npz missing: {arrays_npz}")
            continue
        out_png = output_dir / f"{sd.name}_traj.png"
        stats = _render_one(
            arrays_npz=arrays_npz,
            out_png=out_png,
            show_all_replans=show_all,
            last_replans=int(args.last_replans),
        )
        rows.append(
            {
                "seed_dir": sd.name,
                "seed": int(stats["seed"]),
                "robot_points": int(stats["robot_points"]),
                "human_points": int(stats["human_points"]),
                "replan_count": int(stats["replan_count"]),
                "arrays_npz": str(arrays_npz),
                "plot_png": str(out_png),
            }
        )
        rendered_images.append(out_png)
        print(
            f"[ok] {sd.name} seed={stats['seed']} robot={stats['robot_points']} "
            f"human={stats['human_points']} replans={stats['replan_count']} png={out_png}"
        )

    if len(rows) == 0:
        raise RuntimeError("no plots rendered (all seeds skipped)")

    index_csv = output_dir / "plot_index.csv"
    with index_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    gallery_png = output_dir / "traj_gallery.png"
    _render_gallery(rendered_images, gallery_png, cols=int(args.gallery_cols))

    print(f"index_csv: {index_csv}")
    print(f"gallery_png: {gallery_png}")


if __name__ == "__main__":
    main()

