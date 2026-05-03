import argparse
import copy
import csv
import importlib.util
import os
import random
import sys

import numpy as np
import yaml


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from env.trajectory_gen import VoronoiTrajectoryGenerator


def _set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))


def _load_draw_panel_fn():
    src = os.path.join(ROOT, "scripts", "paper_style_map_batch.py")
    spec = importlib.util.spec_from_file_location("_paper_style_map_batch_mod", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._draw_panel_png


def _polyline_length(path):
    p = np.asarray(path, dtype=np.float32)
    if len(p) <= 1:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


def _via_to_path_metrics(via_points, path_points):
    via = np.asarray(via_points, dtype=np.float32)
    path = np.asarray(path_points, dtype=np.float32)
    if len(via) <= 0 or len(path) <= 0:
        return 0.0, 0.0
    dist = np.linalg.norm(via[:, None, :] - path[None, :, :], axis=2)
    nearest = np.min(dist, axis=1)
    return float(np.mean(nearest)), float(np.max(nearest))


def parse_args():
    parser = argparse.ArgumentParser(description="Generate 5 pipeline plots on the same obstacle map for via-attraction levels.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "pipeline_via_level_sweep"),
    )
    parser.add_argument("--map-seed", type=int, default=20260411)
    parser.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--no-paper-exact-mode",
        action="store_false",
        dest="paper_exact_mode",
        help="Disable strict paper_exact_mode and use legacy/non-strict generator behavior.",
    )
    parser.set_defaults(paper_exact_mode=True)
    return parser.parse_args()


def main():
    args = parse_args()
    levels = [int(np.clip(int(x), 1, 5)) for x in args.levels]
    levels = sorted(list(dict.fromkeys(levels)))
    if bool(args.paper_exact_mode):
        levels = [5]
    if len(levels) <= 0:
        raise ValueError("no valid via levels")

    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True
    cfg["env"]["paper_strict_mapgen"] = True
    cfg["env"]["paper_semantic_strict"] = True
    cfg["env"]["map_pool_require_diverse_routes"] = False
    cfg["env"]["boundary_obstacle_thickness_m"] = 0.0
    cfg["env"]["human_paper_path_len_ratio_cap"] = None

    _set_seed(args.map_seed)
    env = SharedEnv(cfg)
    env.reset()
    fixed_map = env.map.copy().astype(np.uint8)
    start = env.start_pos_template.copy().astype(np.float32)
    goal = env.goal_pos_template.copy().astype(np.float32)
    env.map = fixed_map.copy()

    draw_panel = _load_draw_panel_fn()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for lv in levels:
        _set_seed(args.map_seed)
        gen = VoronoiTrajectoryGenerator(
            fixed_map.copy(),
            resolution=float(env.res),
            via_attraction_level=int(lv),
            paper_exact_mode=bool(args.paper_exact_mode),
            teb_backend="teb_noetic",
        )
        human_traj = gen.generate_human_like_trajectory(start.copy(), goal.copy())
        debug = getattr(gen, "last_debug", {})

        sub = os.path.join(args.output_dir, f"via_level_{int(lv)}")
        os.makedirs(sub, exist_ok=True)
        png_path = os.path.join(sub, "paper_pipeline.png")
        draw_panel(env, debug, np.zeros((0, 2), dtype=np.float32), png_path)

        via = np.asarray(debug.get("via_points_world", np.zeros((0, 2))), dtype=np.float32)
        smooth = np.asarray(debug.get("smooth_path_world", np.zeros((0, 2))), dtype=np.float32)
        dense = np.asarray(debug.get("dense_path_world", np.zeros((0, 2))), dtype=np.float32)
        mean_dev, max_dev = _via_to_path_metrics(via, dense)
        row = {
            "map_seed": int(args.map_seed),
            "via_level": int(lv),
            "via_strength_multiplier": float(gen.via_strength_multiplier),
            "via_anchor_keep": int(gen.via_anchor_keep),
            "via_count": int(len(via)),
            "smooth_pts": int(len(smooth)),
            "dense_pts": int(len(dense)),
            "dense_length_m": _polyline_length(dense),
            "via_to_dense_mean_m": float(mean_dev),
            "via_to_dense_max_m": float(max_dev),
            "pipeline_png": png_path,
        }
        rows.append(row)

        npz_path = os.path.join(sub, "arrays.npz")
        np.savez_compressed(
            npz_path,
            map=fixed_map.astype(np.uint8),
            human_traj=np.asarray(human_traj, dtype=np.float32),
            via_points_world=via,
            smooth_path_world=smooth,
            dense_path_world=dense,
            via_level=np.asarray([int(lv)], dtype=np.int32),
            via_strength_multiplier=np.asarray([float(gen.via_strength_multiplier)], dtype=np.float32),
            via_anchor_keep=np.asarray([int(gen.via_anchor_keep)], dtype=np.int32),
        )

        print(
            f"[level {lv}] mult={gen.via_strength_multiplier:.2f} "
            f"via->traj mean={mean_dev:.3f}m max={max_dev:.3f}m png={png_path}"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"summary: {summary_csv}")


if __name__ == "__main__":
    main()
