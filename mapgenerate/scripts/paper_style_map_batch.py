import argparse
import copy
import csv
import os
import random
import sys

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import scipy.ndimage as ndimage
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from planner.astar import astar_grid, grid_to_world, world_to_grid


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def _diverse_path_metrics(inflated_map, start, goal, res, max_iter):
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


def _draw_panel_png(
    env,
    debug,
    robot_traj,
    out_png,
):
    fig, axs = plt.subplots(2, 2, figsize=(14, 11), constrained_layout=True)
    axa, axb, axc, axd = axs.flat

    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    map_img = env.map.T

    start = env.start_pos_template
    goal = env.goal_pos_template
    start_voro = np.asarray(debug.get("start_node_world", start), dtype=np.float32).reshape(-1)[:2]
    goal_voro = np.asarray(
        debug.get("goal_marker_world", debug.get("goal_node_world", goal)),
        dtype=np.float32,
    ).reshape(-1)[:2]

    dvd = np.asarray(debug.get("dvd", np.zeros_like(env.map)), dtype=np.uint8)
    dvd_pts = np.argwhere(dvd > 0)
    dvd_w = np.asarray([grid_to_world(p, env.res, env.grid_size) for p in dvd_pts], dtype=np.float32) if len(dvd_pts) else np.zeros((0, 2), dtype=np.float32)

    sampled_idx = np.asarray(
        debug.get("sampled_nodes_plot_idx", debug.get("sampled_nodes_idx", np.zeros((0, 2)))),
        dtype=np.int32,
    )
    sampled_w = np.asarray([grid_to_world(p, env.res, env.grid_size) for p in sampled_idx], dtype=np.float32) if len(sampled_idx) else np.zeros((0, 2), dtype=np.float32)
    graph_nodes_idx = np.asarray(debug.get("voronoi_graph_nodes_idx", np.zeros((0, 2))), dtype=np.int32)
    graph_nodes_w = (
        np.asarray([grid_to_world(p, env.res, env.grid_size) for p in graph_nodes_idx], dtype=np.float32)
        if len(graph_nodes_idx) > 0
        else np.zeros((0, 2), dtype=np.float32)
    )
    graph_edges_w = np.asarray(
        debug.get("voronoi_graph_edge_pixels_world", np.zeros((0, 2))), dtype=np.float32
    )

    init_path = np.asarray(debug.get("init_path_world", np.zeros((0, 2))), dtype=np.float32)
    loop_path_idx = np.asarray(debug.get("loop_path_idx", np.zeros((0, 2))), dtype=np.int32)
    loop_path_world = (
        np.asarray([grid_to_world(p, env.res, env.grid_size) for p in loop_path_idx], dtype=np.float32)
        if len(loop_path_idx) > 0
        else np.zeros((0, 2), dtype=np.float32)
    )
    corridor_centers = np.asarray(debug.get("corridor_centers_world", np.zeros((0, 2))), dtype=np.float32)
    corridor_radii = np.asarray(debug.get("corridor_radii_m", np.zeros((0,))), dtype=np.float32)
    via = np.asarray(debug.get("via_points_world", np.zeros((0, 2))), dtype=np.float32)
    smooth = np.asarray(debug.get("smooth_path_world", np.zeros((0, 2))), dtype=np.float32)
    dense = np.asarray(debug.get("dense_path_world", np.zeros((0, 2))), dtype=np.float32)

    # (a) DVD from occupancy grid
    axa.imshow(map_img, origin="lower", extent=extent, cmap="gray_r")
    if len(dvd_w) > 0:
        axa.scatter(dvd_w[:, 0], dvd_w[:, 1], s=2, c="#00bcd4", alpha=0.8)
    axa.scatter([start[0]], [start[1]], c="green", s=58, edgecolors="black", linewidths=0.4, label="start(template)")
    axa.scatter([goal[0]], [goal[1]], c="red", s=58, edgecolors="black", linewidths=0.4, label="goal(template)")
    axa.scatter([start_voro[0]], [start_voro[1]], c="green", s=42, marker="x", label="start@voronoi")
    axa.scatter([goal_voro[0]], [goal_voro[1]], c="red", s=42, marker="x", label="goal@voronoi")
    axa.set_title("(a) Discrete Voronoi Diagram (DVD) from Occupancy Grid")
    axa.set_xlabel("x [m]")
    axa.set_ylabel("y [m]")
    axa.legend(loc="upper right", fontsize=8)

    # (b) DVD -> Voronoi graph with sampled nodes
    axb.imshow(map_img, origin="lower", extent=extent, cmap="gray_r")
    if len(graph_edges_w) > 0:
        axb.plot(
            graph_edges_w[:, 0],
            graph_edges_w[:, 1],
            color="#1f77b4",
            lw=1.0,
            alpha=0.85,
            label="voronoi graph edges",
        )
    elif len(dvd_w) > 0:
        axb.scatter(dvd_w[:, 0], dvd_w[:, 1], s=1.5, c="#1f77b4", alpha=0.7, label="voronoi skeleton")
    if len(graph_nodes_w) > 0:
        axb.scatter(
            graph_nodes_w[:, 0],
            graph_nodes_w[:, 1],
            s=8,
            c="white",
            edgecolors="#1f77b4",
            linewidths=0.25,
            alpha=0.9,
            label="graph nodes",
        )
    if len(sampled_w) > 0:
        axb.scatter(sampled_w[:, 0], sampled_w[:, 1], s=14, c="yellow", edgecolors="black", linewidths=0.2, label="sampled nodes")
    axb.scatter([start[0]], [start[1]], c="green", s=48, edgecolors="black", linewidths=0.4)
    axb.scatter([goal[0]], [goal[1]], c="red", s=48, edgecolors="black", linewidths=0.4)
    axb.scatter([start_voro[0]], [start_voro[1]], c="green", s=36, marker="x")
    axb.scatter([goal_voro[0]], [goal_voro[1]], c="red", s=36, marker="x")
    axb.set_title("(b) Voronoi Graph and Sampled Nodes")
    axb.set_xlabel("x [m]")
    axb.set_ylabel("y [m]")
    axb.legend(loc="upper right", fontsize=8)

    # (c) Initial trajectory + circular corridors + waypoints
    axc.imshow(map_img, origin="lower", extent=extent, cmap="gray_r")
    if len(loop_path_world) > 0:
        axc.plot(
            loop_path_world[:, 0],
            loop_path_world[:, 1],
            color="#17becf",
            lw=1.1,
            ls=":",
            alpha=0.9,
            label="topology loop",
        )
    if len(init_path) > 0:
        axc.plot(init_path[:, 0], init_path[:, 1], color="#ff7f0e", lw=2.0, label="initial traj")
    if len(corridor_centers) > 0 and len(corridor_radii) == len(corridor_centers):
        for c, rr in zip(corridor_centers, corridor_radii):
            axc.add_patch(Circle((float(c[0]), float(c[1])), float(rr), facecolor="none", edgecolor="gold", alpha=0.35, lw=1.0))
    if len(via) > 0:
        axc.scatter(via[:, 0], via[:, 1], c="yellow", s=20, edgecolors="black", linewidths=0.25, label="via-points")
    axc.scatter([start[0]], [start[1]], c="green", s=48, edgecolors="black", linewidths=0.4)
    axc.scatter([goal[0]], [goal[1]], c="red", s=48, edgecolors="black", linewidths=0.4)
    axc.scatter([start_voro[0]], [start_voro[1]], c="green", s=36, marker="x")
    axc.scatter([goal_voro[0]], [goal_voro[1]], c="red", s=36, marker="x")
    axc.set_title("(c) Initial Trajectory + Corridors + Sampled Via-Points")
    axc.set_xlabel("x [m]")
    axc.set_ylabel("y [m]")
    axc.legend(loc="upper right", fontsize=8)

    # (d) Corridor-constrained final planning
    axd.imshow(map_img, origin="lower", extent=extent, cmap="gray_r")
    if len(loop_path_world) > 0:
        axd.plot(
            loop_path_world[:, 0],
            loop_path_world[:, 1],
            color="#17becf",
            lw=0.9,
            ls=":",
            alpha=0.55,
            label="topology loop",
        )
    if len(smooth) > 0:
        axd.plot(smooth[:, 0], smooth[:, 1], color="#9467bd", lw=1.6, ls="--", label="smoothed")
    if len(dense) > 0:
        axd.plot(dense[:, 0], dense[:, 1], color="#d62728", lw=2.0, label="final traj")
    rtraj = np.asarray(robot_traj, dtype=np.float32)
    if len(rtraj) > 0:
        axd.plot(rtraj[:, 0], rtraj[:, 1], color="#2ca02c", lw=1.3, alpha=0.8, label="robot replay")
    axd.scatter([start[0]], [start[1]], c="green", s=48, edgecolors="black", linewidths=0.4)
    axd.scatter([goal[0]], [goal[1]], c="red", s=48, edgecolors="black", linewidths=0.4)
    axd.scatter([start_voro[0]], [start_voro[1]], c="green", s=36, marker="x")
    axd.scatter([goal_voro[0]], [goal_voro[1]], c="red", s=36, marker="x")
    axd.set_title("(d) Trajectory Planning under Corridor/Via Constraints")
    axd.set_xlabel("x [m]")
    axd.set_ylabel("y [m]")
    axd.legend(loc="upper right", fontsize=8)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _run_single(seed, out_dir, base_cfg):
    os.makedirs(out_dir, exist_ok=True)
    _set_seed(seed)
    cfg = copy.deepcopy(base_cfg)
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True
    cfg["env"]["paper_strict_mapgen"] = True
    cfg["env"]["paper_semantic_strict"] = True
    cfg["env"]["map_pool_require_diverse_routes"] = False
    cfg["env"]["boundary_obstacle_thickness_m"] = 0.0
    cfg["env"]["human_paper_path_len_ratio_cap"] = None

    env = SharedEnv(cfg)
    env.reset()
    debug = getattr(env, "human_traj_debug", {})

    # Replay under "always intervene" setting.
    robot_traj = [env.robot_pos.copy()]
    rows = []
    for t in range(260):
        _, _, reward, done, info = env.step(1, 2.5, 1.8)
        robot_traj.append(env.robot_pos.copy())
        rows.append(
            {
                "frame": int(t),
                "reward": float(reward),
                "med": float(info.get("MED", 0.0)),
                "r_task": float(info.get("r_task", 0.0)),
                "triggered": int(info.get("triggered", 0)),
                "can_replan": int(info.get("can_replan", 0)),
                "invalid_trigger": int(info.get("invalid_trigger", 0)),
                "robot_x": float(env.robot_pos[0]),
                "robot_y": float(env.robot_pos[1]),
                "path_len": int(len(env.robot_path)),
                "buffer_len": int(len(env.intervention_buffer)),
            }
        )
        if done:
            break

    frame_csv = os.path.join(out_dir, "frame_log.csv")
    with open(frame_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    circles = getattr(env, "last_generated_circles", [])
    diam_m = np.asarray([2.0 * c[2] * env.res for c in circles], dtype=np.float32) if circles else np.zeros((0,), dtype=np.float32)
    dvd = np.asarray(debug.get("dvd", np.zeros_like(env.map)), dtype=np.uint8)
    nearest_lbl = np.asarray(debug.get("nearest_seed_label", np.zeros_like(env.map)), dtype=np.int16)
    boundary_seed_labels = np.asarray(debug.get("boundary_seed_labels", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
    start_idx = np.asarray(debug.get("start_node_idx", np.zeros((2,), dtype=np.int32)), dtype=np.int32).reshape(-1)
    goal_idx = np.asarray(debug.get("goal_node_idx", np.zeros((2,), dtype=np.int32)), dtype=np.int32).reshape(-1)
    if len(start_idx) >= 2:
        sx = int(np.clip(start_idx[0], 0, env.grid_size - 1))
        sy = int(np.clip(start_idx[1], 0, env.grid_size - 1))
    else:
        sx, sy = 0, 0
    if len(goal_idx) >= 2:
        gx = int(np.clip(goal_idx[0], 0, env.grid_size - 1))
        gy = int(np.clip(goal_idx[1], 0, env.grid_size - 1))
    else:
        gx, gy = 0, 0
    start_on_dvd = int(dvd[sx, sy] > 0)
    goal_on_dvd = int(dvd[gx, gy] > 0)
    band = max(1, int(np.ceil(0.4 / env.res)))
    border_mask = np.zeros_like(dvd, dtype=bool)
    border_mask[:band, :] = True
    border_mask[-band:, :] = True
    border_mask[:, :band] = True
    border_mask[:, -band:] = True
    boundary_dvd_cells = int(np.sum((dvd > 0) & border_mask))
    total_dvd_cells = int(np.sum(dvd > 0))
    boundary_dvd_ratio = float(boundary_dvd_cells) / float(max(1, total_dvd_cells))
    if nearest_lbl.shape == dvd.shape and boundary_seed_labels.size > 0 and total_dvd_cells > 0:
        is_boundary = np.isin(nearest_lbl.astype(np.int32), boundary_seed_labels.astype(np.int32))
        involved = np.zeros_like(dvd, dtype=bool)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            x0 = max(0, dx)
            x1 = min(env.grid_size, env.grid_size + dx)
            y0 = max(0, dy)
            y1 = min(env.grid_size, env.grid_size + dy)
            if x1 <= x0 or y1 <= y0:
                continue
            a = is_boundary[x0:x1, y0:y1]
            b = is_boundary[x0 - dx : x1 - dx, y0 - dy : y1 - dy]
            involved[x0:x1, y0:y1] |= (dvd[x0:x1, y0:y1] > 0) & (a != b)
        boundary_involved_dvd_ratio = float(np.sum(involved)) / float(total_dvd_cells)
    else:
        boundary_involved_dvd_ratio = 0.0
    path_metrics = _diverse_path_metrics(
        env.inflated_map,
        env.start_pos_template,
        env.goal_pos_template,
        env.res,
        env.replan_astar_max_iter,
    )

    arrays_npz = os.path.join(out_dir, "arrays.npz")
    np.savez_compressed(
        arrays_npz,
        map=env.map.astype(np.uint8),
        inflated_map=env.inflated_map.astype(np.uint8),
        human_traj=np.asarray(env.human_traj, dtype=np.float32),
        robot_traj=np.asarray(robot_traj, dtype=np.float32),
        start_world=np.asarray(env.start_pos_template, dtype=np.float32),
        goal_world=np.asarray(env.goal_pos_template, dtype=np.float32),
        start_node_world=np.asarray(debug.get("start_node_world", env.start_pos_template), dtype=np.float32),
        goal_node_world=np.asarray(debug.get("goal_node_world", env.goal_pos_template), dtype=np.float32),
        goal_marker_world=np.asarray(
            debug.get("goal_marker_world", debug.get("goal_node_world", env.goal_pos_template)),
            dtype=np.float32,
        ),
        circles=np.asarray(circles, dtype=np.int32) if circles else np.zeros((0, 3), dtype=np.int32),
        circle_diameters_m=diam_m,
        dvd=dvd,
        nearest_seed_label=nearest_lbl,
        boundary_seed_labels=boundary_seed_labels,
        voronoi_graph_nodes_idx=np.asarray(debug.get("voronoi_graph_nodes_idx", np.zeros((0, 2))), dtype=np.int32),
        voronoi_graph_edge_endpoints_idx=np.asarray(
            debug.get("voronoi_graph_edge_endpoints_idx", np.zeros((0, 2))), dtype=np.int32
        ),
        voronoi_graph_edge_pixels_world=np.asarray(
            debug.get("voronoi_graph_edge_pixels_world", np.zeros((0, 2))), dtype=np.float32
        ),
        sampled_nodes_idx=np.asarray(debug.get("sampled_nodes_idx", np.zeros((0, 2))), dtype=np.int32),
        goal_to_start_simple=np.asarray(debug.get("goal_to_start_simple", np.zeros((1,), dtype=np.int32)), dtype=np.int32),
        start_to_goal_simple=np.asarray(debug.get("start_to_goal_simple", np.zeros((1,), dtype=np.int32)), dtype=np.int32),
        simple_path_sampling_enforced=np.asarray(
            debug.get("simple_path_sampling_enforced", np.zeros((1,), dtype=np.int32)), dtype=np.int32
        ),
        goal_to_start_path_idx=np.asarray(debug.get("goal_to_start_path_idx", np.zeros((0, 2))), dtype=np.int32),
        start_to_goal_path_idx=np.asarray(debug.get("start_to_goal_path_idx", np.zeros((0, 2))), dtype=np.int32),
        loop_path_idx=np.asarray(debug.get("loop_path_idx", np.zeros((0, 2))), dtype=np.int32),
        init_path_world=np.asarray(debug.get("init_path_world", np.zeros((0, 2))), dtype=np.float32),
        corridor_centers_world=np.asarray(debug.get("corridor_centers_world", np.zeros((0, 2))), dtype=np.float32),
        corridor_radii_m=np.asarray(debug.get("corridor_radii_m", np.zeros((0,))), dtype=np.float32),
        via_points_world=np.asarray(debug.get("via_points_world", np.zeros((0, 2))), dtype=np.float32),
        smooth_path_world=np.asarray(debug.get("smooth_path_world", np.zeros((0, 2))), dtype=np.float32),
        dense_path_world=np.asarray(debug.get("dense_path_world", np.zeros((0, 2))), dtype=np.float32),
        teb_dt=np.asarray(debug.get("teb_dt", np.zeros((0,))), dtype=np.float32),
        paper_exact_mode=np.asarray(debug.get("paper_exact_mode", np.zeros((1,), dtype=np.int32)), dtype=np.int32),
        teb_backend_teb_like=np.asarray(
            debug.get("teb_backend_teb_like", np.zeros((1,), dtype=np.int32)), dtype=np.int32
        ),
    )

    png_path = os.path.join(out_dir, "paper_pipeline.png")
    _draw_panel_png(env, debug, robot_traj, png_path)

    htraj = np.asarray(env.human_traj, dtype=np.float32)
    if len(htraj) > 1:
        h_step = np.linalg.norm(np.diff(htraj, axis=0), axis=1)
        h_step_mean = float(np.mean(h_step))
        h_step_min = float(np.min(h_step))
        h_step_max = float(np.max(h_step))
    else:
        h_step_mean = h_step_min = h_step_max = 0.0

    return {
        "seed": int(seed),
        "steps": int(len(rows)),
        "goal_done": int(np.linalg.norm(env.robot_pos - env.goal_pos) < 0.5),
        "obstacle_count": int(len(circles)),
        "diameter_min_m": float(np.min(diam_m)) if len(diam_m) > 0 else 0.0,
        "diameter_max_m": float(np.max(diam_m)) if len(diam_m) > 0 else 0.0,
        "path_count_est": int(path_metrics["path_count_est"]),
        "path_overlap_ratio": float(path_metrics["overlap_ratio"]),
        "path1_len": int(path_metrics["path1_len"]),
        "path2_len": int(path_metrics["path2_len"]),
        "mean_med": float(np.mean([r["med"] for r in rows])),
        "mean_r_task": float(np.mean([r["r_task"] for r in rows])),
        "invalid_rate": float(np.mean([r["invalid_trigger"] for r in rows])),
        "start_on_dvd": int(start_on_dvd),
        "goal_on_dvd": int(goal_on_dvd),
        "boundary_dvd_ratio": float(boundary_dvd_ratio),
        "boundary_involved_dvd_ratio": float(boundary_involved_dvd_ratio),
        "sampled_nodes": int(len(np.asarray(debug.get("sampled_nodes_idx", np.zeros((0, 2))), dtype=np.int32))),
        "human_pts": int(len(htraj)),
        "human_step_mean_m": h_step_mean,
        "human_step_min_m": h_step_min,
        "human_step_max_m": h_step_max,
        "frame_log_csv": frame_csv,
        "arrays_npz": arrays_npz,
        "pipeline_png": png_path,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Batch paper-style map generation + 4-panel diagnostics.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "paper_style_map_batch_5"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20260410, 20260411, 20260412, 20260413, 20260414],
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for s in args.seeds:
        out_dir = os.path.join(args.output_dir, f"map_seed_{int(s)}")
        row = _run_single(int(s), out_dir, cfg)
        rows.append(row)
        print(
            f"[seed {s}] paths={row['path_count_est']} diam=[{row['diameter_min_m']:.2f},{row['diameter_max_m']:.2f}] "
            f"MED={row['mean_med']:.3f} r_task={row['mean_r_task']:.3f}"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"summary: {summary_csv}")


if __name__ == "__main__":
    main()
