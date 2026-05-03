import argparse
import copy
import csv
import os
import random
import sys
from dataclasses import dataclass

import cv2
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib
import numpy as np
import scipy.ndimage as ndimage
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from planner.astar import grid_to_world, world_to_grid
from planner.intention_domain import get_intention_domain


@dataclass
class Summary:
    max_roundtrip_err: float
    mean_roundtrip_err: float
    roundtrip_fail_ratio: float
    gamma_update_consistency: float
    gamma_source_consistency: float
    buffer_from_robot_consistency: float
    local_recon_mae_mean: float
    local_center_match_ratio: float
    replan_logic_consistency: float
    path_collision_free_ratio: float
    boundary_violation_ratio: float
    obstacle_ratio: float
    obstacle_components: int
    goal_reached: int
    steps: int


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _build_env(base_cfg, seed: int):
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True
    _set_seed(seed)
    env = SharedEnv(cfg)
    return env


def _reconstruct_local_map(env):
    if len(env.robot_history) > 1:
        dir_vec = env.robot_pos - env.robot_history[-2]
        yaw = np.arctan2(dir_vec[1], dir_vec[0])
    else:
        yaw = 0.0

    cx = int(np.rint((env.robot_pos[0] + env.half_map_size) / env.res))
    cy = int(np.rint((env.robot_pos[1] + env.half_map_size) / env.res))
    half = env.local_grid // 2

    local_map = np.ones((env.local_grid, env.local_grid), dtype=np.float32)
    xmin, xmax = max(cx - half, 0), min(cx + half, env.grid_size)
    ymin, ymax = max(cy - half, 0), min(cy + half, env.grid_size)
    src = env.map[xmin:xmax, ymin:ymax]
    if src.size > 0:
        lx_min = max(0, half - (cx - xmin))
        ly_min = max(0, half - (cy - ymin))
        lx_max = min(env.local_grid, lx_min + src.shape[0])
        ly_max = min(env.local_grid, ly_min + src.shape[1])
        sx_max = max(0, lx_max - lx_min)
        sy_max = max(0, ly_max - ly_min)
        if sx_max > 0 and sy_max > 0:
            local_map[lx_min:lx_max, ly_min:ly_max] = src[:sx_max, :sy_max]

    center = (half, half)
    mtx = cv2.getRotationMatrix2D(center, -np.degrees(yaw), 1.0)
    rotated = cv2.warpAffine(
        local_map,
        mtx,
        (env.local_grid, env.local_grid),
        flags=cv2.INTER_NEAREST,
        borderValue=1.0,
    )
    rotated = (rotated > 0.5).astype(np.float32)
    return rotated


def _draw_intention_cone(ax, apex, u, v, h, r, color, lw=1.0, alpha=0.55):
    apex = np.asarray(apex, dtype=np.float32)
    u = np.asarray(u, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    h = float(h)
    r = float(r)
    base_center = apex + h * u
    left = base_center + r * v
    right = base_center - r * v
    ax.plot(
        [apex[0], left[0], right[0], apex[0]],
        [apex[1], left[1], right[1], apex[1]],
        color=color,
        linewidth=lw,
        alpha=alpha,
    )


def _angle_deg_between(a, b, sign_invariant=False):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        return float("nan")
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return float("nan")
    dot = float(np.dot(a / na, b / nb))
    if sign_invariant:
        dot = abs(dot)
    dot = float(np.clip(dot, -1.0, 1.0))
    return float(np.degrees(np.arccos(dot)))


def run_validation(
    output_dir: str,
    seed: int,
    max_steps: int,
    h_base: float,
    r_base: float,
    action_mode: str = "always_trigger",
):
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("env", {})
    # For long validation rollouts, prevent early truncation by env-internal cap.
    cfg["env"]["max_episode_steps"] = int(max_steps)

    os.makedirs(output_dir, exist_ok=True)
    frame_csv = os.path.join(output_dir, "frame_log.csv")
    arrays_npz = os.path.join(output_dir, "arrays.npz")
    report_png = os.path.join(output_dir, "report.png")

    # Keep output set minimal and deterministic.
    for p in (frame_csv, arrays_npz, report_png):
        if os.path.exists(p):
            os.remove(p)

    env = _build_env(cfg, seed)
    state_map, _ = env.reset()

    free_space = (1 - env.inflated_map).astype(np.uint8)
    clearance_map_m = ndimage.distance_transform_edt(free_space).astype(np.float32) * float(env.res)

    obs_ratio = float(np.mean(env.map == 1))
    _, obs_components = ndimage.label(env.map == 1)

    # Coordinate closure test (world -> map -> world).
    half_map = float(env.half_map_size)
    world_pts = np.random.uniform(
        low=(-half_map + env.res),
        high=(half_map - env.res),
        size=(5000, 2),
    ).astype(np.float32)
    idx_pts = np.asarray([world_to_grid(p, env.res, env.grid_size) for p in world_pts], dtype=np.int32)
    back_pts = np.asarray([grid_to_world(i, env.res, env.grid_size) for i in idx_pts], dtype=np.float32)
    closure_diff = np.abs(world_pts - back_pts)
    closure_err_axis = np.max(closure_diff, axis=1)
    closure_err_norm = np.linalg.norm(world_pts - back_pts, axis=1)

    frames = []
    local_maps = []
    robot_traj = [env.robot_pos.copy()]
    human_traj = np.asarray(env.human_traj, dtype=np.float32)
    replan_points = []
    replan_points_valid = []
    replan_points_invalid = []
    valid_replan_paths = []
    replan_cones_valid = []
    replan_cones_invalid = []
    intention_apex = []
    intention_u = []
    intention_v = []
    intention_h = []
    intention_r = []
    intention_angle = []
    path_lengths = []
    path_collision_counts = []

    half_cell = 0.5 * float(env.res)
    goal_reached = 0
    seen_block = False
    seen_recover = False
    prev_blocked = 0
    decision_interval = max(1, int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))))
    curr_action_cmd = 0
    curr_h_cmd = float(h_base)
    curr_r_cmd = float(r_base)
    decision_pre_inten = None

    for t in range(max_steps):
        pre_robot = env.robot_pos.copy()
        pre_buffer = np.asarray(env.intervention_buffer, dtype=np.float32)
        if len(pre_buffer) > 0:
            pre_last_buffer = pre_buffer[-1].copy()
        else:
            # Empty γ_h can happen at episode start before sufficient motion.
            pre_last_buffer = pre_robot.copy()
        pre_path = np.asarray(env.robot_path, dtype=np.float32)
        pre_path_len = float(len(pre_path))

        # Keep the paper timing semantics: one decision every T_decision
        # (5 env steps under delta_t=0.1 and T_decision=0.5).
        if (t % decision_interval) == 0:
            d_idx = t // decision_interval
            h_cmd_base = float(np.clip(h_base + 0.35 * np.sin(2.0 * np.pi * d_idx / 60.0), 0.5, 5.0))
            r_cmd_base = float(np.clip(r_base + 0.30 * np.cos(2.0 * np.pi * d_idx / 45.0), 0.1, 3.5))
            if action_mode == "demo_recover_goal":
                # Stage A: before blocked, try narrow invalid domain.
                # Stage B: while blocked, keep triggering with wider cones to recover.
                # Stage C: after recovery, stop triggering so robot can progress to goal.
                if not seen_block:
                    curr_action_cmd = 1
                    curr_h_cmd = 0.5
                    curr_r_cmd = 0.1
                elif seen_block and not seen_recover:
                    curr_action_cmd = 1
                    curr_h_cmd = max(h_cmd_base, 2.5)
                    curr_r_cmd = max(r_cmd_base, 2.0)
                else:
                    curr_action_cmd = 0
                    curr_h_cmd = h_cmd_base
                    curr_r_cmd = r_cmd_base
            else:
                if action_mode == "mixed_replan_diag":
                    warm = max(5, int(np.ceil((int(env.H_h) + 5) / float(decision_interval))))
                    if d_idx < warm:
                        curr_action_cmd = 0
                        curr_h_cmd = h_cmd_base
                        curr_r_cmd = r_cmd_base
                    else:
                        cyc = int((d_idx - warm) % 24)
                        if cyc < 3:
                            curr_action_cmd = 1
                            curr_h_cmd = 0.5
                            curr_r_cmd = 0.1
                        elif cyc < 6:
                            curr_action_cmd = 1
                            curr_h_cmd = max(h_cmd_base, 2.8)
                            curr_r_cmd = max(r_cmd_base, 2.2)
                        else:
                            curr_action_cmd = 0
                            curr_h_cmd = h_cmd_base
                            curr_r_cmd = r_cmd_base
                else:
                    curr_action_cmd = 1
                    curr_h_cmd = h_cmd_base
                    curr_r_cmd = r_cmd_base
            decision_pre_inten = get_intention_domain(pre_buffer, curr_h_cmd, curr_r_cmd)

        step_action_cmd = int(curr_action_cmd) if ((t % decision_interval) == 0) else 0
        h_cmd = float(curr_h_cmd)
        r_cmd = float(curr_r_cmd)

        # Intention cone used by this decision (pre-step), so plotted cone apex
        # aligns with replan decision point.
        if decision_pre_inten is not None:
            pre_i_apex = np.asarray(decision_pre_inten["apex"], dtype=np.float32)
            pre_i_u = np.asarray(decision_pre_inten["u"], dtype=np.float32)
            pre_i_v = np.asarray(decision_pre_inten["v"], dtype=np.float32)
            pre_i_h = float(decision_pre_inten["h"])
            pre_i_r = float(decision_pre_inten["r"])
        else:
            pre_i_apex = np.array([np.nan, np.nan], dtype=np.float32)
            pre_i_u = np.array([np.nan, np.nan], dtype=np.float32)
            pre_i_v = np.array([np.nan, np.nan], dtype=np.float32)
            pre_i_h = np.nan
            pre_i_r = np.nan

        next_map, _, reward, done, info = env.step(step_action_cmd, h_cmd, r_cmd)
        post_robot = env.robot_pos.copy()
        robot_traj.append(post_robot.copy())
        local_map = np.asarray(next_map[0], dtype=np.float32)
        local_maps.append(local_map)

        idx_astar = np.asarray(world_to_grid(post_robot, env.res, env.grid_size), dtype=np.int32)
        idx_shared = np.asarray(
            [
                int(np.rint((post_robot[0] + env.half_map_size) / env.res)),
                int(np.rint((post_robot[1] + env.half_map_size) / env.res)),
            ],
            dtype=np.int32,
        )
        idx_shared = np.clip(idx_shared, 0, env.grid_size - 1)

        post_world_back = np.asarray(grid_to_world(idx_astar, env.res, env.grid_size), dtype=np.float32)
        diff_xy = np.abs(post_robot - post_world_back)
        rt_err_norm = float(np.linalg.norm(post_robot - post_world_back))
        rt_err_axis = float(np.max(diff_xy))

        rec_local_map = _reconstruct_local_map(env)
        local_recon_mae = float(np.mean(np.abs(local_map - rec_local_map)))

        center = env.local_grid // 2
        local_center_occ = float(local_map[center, center])
        global_center_occ = float(env.map[idx_astar[0], idx_astar[1]])
        local_center_match = int(abs(local_center_occ - global_center_occ) < 0.5)

        boundary_low = -env.half_map_size + env.res
        boundary_high = env.half_map_size - env.res
        boundary_violation = int(
            np.any(post_robot < (boundary_low - 1e-6)) or np.any(post_robot > (boundary_high + 1e-6))
        )

        # Footprint (0.2m) vs map boundary margin.
        robot_radius = 0.2
        dist_wall = min(
            float(post_robot[0] + env.half_map_size),
            float(env.half_map_size - post_robot[0]),
            float(post_robot[1] + env.half_map_size),
            float(env.half_map_size - post_robot[1]),
        )
        footprint_margin = float(dist_wall - robot_radius)

        # Clearance to inflated obstacles at robot cell.
        obs_clear = float(clearance_map_m[idx_astar[0], idx_astar[1]])

        post_buffer = np.asarray(env.intervention_buffer, dtype=np.float32)
        if len(post_buffer) > 0:
            post_last_buffer = post_buffer[-1].copy()
        else:
            post_last_buffer = pre_last_buffer.copy()
        gamma_updated = int(np.linalg.norm(post_last_buffer - pre_last_buffer) > 1e-6)
        dist_from_prev_buffer = float(np.linalg.norm(post_robot - pre_last_buffer))
        gamma_should_update = int(dist_from_prev_buffer >= (env.res - 1e-6))
        gamma_update_ok = int(gamma_updated == gamma_should_update)
        gamma_source_robot = int((gamma_updated == 0) or (np.linalg.norm(post_last_buffer - post_robot) <= 1e-6))

        # Buffer points should come from robot trajectory only.
        robot_arr = np.asarray(robot_traj, dtype=np.float32)
        if len(post_buffer) > 0 and len(robot_arr) > 0:
            dmat = np.linalg.norm(post_buffer[:, None, :] - robot_arr[None, :, :], axis=2)
            buffer_from_robot = int(np.all(np.min(dmat, axis=1) <= 1e-6))
        else:
            buffer_from_robot = 1

        triggered = int(info.get("triggered", 0))
        can_replan = int(info.get("can_replan", 0))
        invalid_trigger = int(info.get("invalid_trigger", 0))
        blocked = int(info.get("blocked", 0))
        if blocked == 1:
            seen_block = True
        if prev_blocked == 1 and blocked == 0:
            seen_recover = True
        prev_blocked = blocked
        replan_logic_ok = int((triggered <= can_replan) and (invalid_trigger <= triggered))
        replan_valid = int(triggered == 1 and invalid_trigger == 0)
        replan_invalid = int(triggered == 1 and invalid_trigger == 1)

        post_path = np.asarray(env.robot_path, dtype=np.float32)
        path_len = float(len(post_path))
        path_lengths.append(path_len)
        if len(post_path) > 0:
            path_idx = np.asarray(
                [world_to_grid(p, env.res, env.grid_size) for p in post_path],
                dtype=np.int32,
            )
            coll_cnt = int(np.sum(env.inflated_map[path_idx[:, 0], path_idx[:, 1]] == 1))
        else:
            coll_cnt = 0
        path_collision_counts.append(coll_cnt)
        path_collision_free = int(coll_cnt == 0)

        path_changed = int(
            (pre_path.shape != post_path.shape)
            or (
                pre_path.size > 0
                and post_path.size > 0
                and np.linalg.norm(
                    pre_path[: min(len(pre_path), len(post_path), 8)]
                    - post_path[: min(len(pre_path), len(post_path), 8)]
                )
                > 1e-6
            )
        )

        # Intention parameters (using current gamma_h).
        inten = get_intention_domain(env.intervention_buffer, h_cmd, r_cmd)
        if inten is not None:
            i_apex = np.asarray(inten["apex"], dtype=np.float32)
            i_u = np.asarray(inten["u"], dtype=np.float32)
            i_v = np.asarray(inten["v"], dtype=np.float32)
            i_h = float(inten["h"])
            i_r = float(inten["r"])
            i_ang = float(np.degrees(2.0 * np.arctan(i_r / (i_h + 1e-6))))
        else:
            i_apex = np.array([np.nan, np.nan], dtype=np.float32)
            i_u = np.array([np.nan, np.nan], dtype=np.float32)
            i_v = np.array([np.nan, np.nan], dtype=np.float32)
            i_h = np.nan
            i_r = np.nan
            i_ang = np.nan

        inst_tan = (post_robot - pre_robot).astype(np.float32)
        tan_norm = float(np.linalg.norm(inst_tan))
        if tan_norm > 1e-6:
            tan_u = inst_tan / tan_norm
            inst_n = np.asarray([-tan_u[1], tan_u[0]], dtype=np.float32)
        else:
            tan_u = np.array([np.nan, np.nan], dtype=np.float32)
            inst_n = np.array([np.nan, np.nan], dtype=np.float32)
        u_tan_angle = _angle_deg_between(i_u, tan_u, sign_invariant=False)
        # Normal has sign ambiguity (+n / -n), so use sign-invariant angle.
        u_normal_angle = _angle_deg_between(i_u, inst_n, sign_invariant=True)

        intention_apex.append(i_apex)
        intention_u.append(i_u)
        intention_v.append(i_v)
        intention_h.append(i_h)
        intention_r.append(i_r)
        intention_angle.append(i_ang)

        if triggered == 1:
            replan_points.append(pre_robot.copy())
            if np.isfinite(pre_i_h):
                cone_item = (
                    pre_i_apex.copy(),
                    pre_i_u.copy(),
                    pre_i_v.copy(),
                    float(pre_i_h),
                    float(pre_i_r),
                )
                if replan_valid == 1:
                    replan_cones_valid.append(cone_item)
                elif replan_invalid == 1:
                    replan_cones_invalid.append(cone_item)
        if replan_valid == 1:
            replan_points_valid.append(pre_robot.copy())
            if len(post_path) > 1:
                valid_replan_paths.append(post_path.copy())
        if replan_invalid == 1:
            replan_points_invalid.append(pre_robot.copy())

        if len(human_traj) > 0:
            dist_to_human = float(np.min(np.linalg.norm(human_traj - post_robot[None, :], axis=1)))
        else:
            dist_to_human = np.nan

        # Gazebo/TF proxy alignment (no external ROS topic in this repo).
        gazebo_x, gazebo_y = float(post_robot[0]), float(post_robot[1])
        tf_x, tf_y = float(post_robot[0]), float(post_robot[1])
        gazebo_tf_err = float(np.hypot(gazebo_x - tf_x, gazebo_y - tf_y))

        frames.append(
            {
                "frame": t,
                "done": int(done),
                "reward": float(reward),
                "med": float(info.get("MED", np.nan)),
                "r_task": float(info.get("r_task", np.nan)),
                "r_reg": float(info.get("r_reg", np.nan)),
                "r_term": float(info.get("r_term", np.nan)),
                "angle_deg": float(info.get("angle", np.nan)),
                "robot_x": float(post_robot[0]),
                "robot_y": float(post_robot[1]),
                "human_ref_x": float(env.human_traj[min(env.human_follow_idx, len(env.human_traj) - 1)][0]),
                "human_ref_y": float(env.human_traj[min(env.human_follow_idx, len(env.human_traj) - 1)][1]),
                "map_i": int(idx_astar[0]),
                "map_j": int(idx_astar[1]),
                "map_i_shared": int(idx_shared[0]),
                "map_j_shared": int(idx_shared[1]),
                "idx_consistent": int(np.all(idx_astar == idx_shared)),
                "world_map_roundtrip_err_norm": rt_err_norm,
                "world_map_roundtrip_err_axis": rt_err_axis,
                "roundtrip_within_half_cell": int(rt_err_axis <= half_cell + 1e-6),
                "local_recon_mae": local_recon_mae,
                "local_center_match": local_center_match,
                "local_center_occ": local_center_occ,
                "global_center_occ": global_center_occ,
                "boundary_violation": boundary_violation,
                "footprint_margin_m": footprint_margin,
                "obstacle_clearance_m": obs_clear,
                "action_cmd": int(step_action_cmd),
                "h_cmd": h_cmd,
                "r_cmd": r_cmd,
                "can_replan": can_replan,
                "triggered": triggered,
                "invalid_trigger": invalid_trigger,
                "replan_valid": replan_valid,
                "replan_invalid": replan_invalid,
                "blocked": blocked,
                "replan_logic_ok": replan_logic_ok,
                "path_changed": path_changed,
                "path_len": path_len,
                "path_collision_count": coll_cnt,
                "path_collision_free": path_collision_free,
                "buffer_len": int(len(post_buffer)),
                "gamma_updated": gamma_updated,
                "gamma_should_update": gamma_should_update,
                "gamma_update_ok": gamma_update_ok,
                "gamma_source_robot": gamma_source_robot,
                "buffer_from_robot_traj": buffer_from_robot,
                "dist_from_prev_buffer_m": dist_from_prev_buffer,
                "dist_robot_to_human_traj_m": dist_to_human,
                "gazebo_x": gazebo_x,
                "gazebo_y": gazebo_y,
                "tf_x": tf_x,
                "tf_y": tf_y,
                "gazebo_tf_err": gazebo_tf_err,
                "intention_h": i_h,
                "intention_r": i_r,
                "intention_angle_deg": i_ang,
                "inst_tangent_x": float(tan_u[0]),
                "inst_tangent_y": float(tan_u[1]),
                "inst_normal_x": float(inst_n[0]),
                "inst_normal_y": float(inst_n[1]),
                "u_tangent_angle_deg": float(u_tan_angle),
                "u_normal_angle_deg": float(u_normal_angle),
                "pre_path_len": pre_path_len,
            }
        )

        state_map = next_map
        if done:
            goal_reached = int(np.linalg.norm(env.robot_pos - env.goal_pos) < 0.5)
            break

    if not frames:
        raise RuntimeError("Validation produced zero frames; environment replay failed.")

    # CSV output
    fieldnames = list(frames[0].keys())
    with open(frame_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(frames)

    # Summary metrics
    frame_arr = frames
    summary = Summary(
        max_roundtrip_err=float(np.max(closure_err_axis)),
        mean_roundtrip_err=float(np.mean(closure_err_axis)),
        roundtrip_fail_ratio=float(np.mean(closure_err_axis > (half_cell + 1e-6))),
        gamma_update_consistency=float(np.mean([r["gamma_update_ok"] for r in frame_arr])),
        gamma_source_consistency=float(np.mean([r["gamma_source_robot"] for r in frame_arr])),
        buffer_from_robot_consistency=float(np.mean([r["buffer_from_robot_traj"] for r in frame_arr])),
        local_recon_mae_mean=float(np.mean([r["local_recon_mae"] for r in frame_arr])),
        local_center_match_ratio=float(np.mean([r["local_center_match"] for r in frame_arr])),
        replan_logic_consistency=float(np.mean([r["replan_logic_ok"] for r in frame_arr])),
        path_collision_free_ratio=float(np.mean([r["path_collision_free"] for r in frame_arr])),
        boundary_violation_ratio=float(np.mean([r["boundary_violation"] for r in frame_arr])),
        obstacle_ratio=obs_ratio,
        obstacle_components=int(obs_components),
        goal_reached=int(goal_reached),
        steps=int(len(frame_arr)),
    )

    # NPZ output
    if len(valid_replan_paths) > 0:
        valid_path_lens = np.asarray([len(p) for p in valid_replan_paths], dtype=np.int32)
        valid_path_offsets = np.zeros_like(valid_path_lens)
        if len(valid_path_lens) > 1:
            valid_path_offsets[1:] = np.cumsum(valid_path_lens[:-1], dtype=np.int32)
        valid_paths_concat = np.vstack(valid_replan_paths).astype(np.float32)
    else:
        valid_path_lens = np.zeros((0,), dtype=np.int32)
        valid_path_offsets = np.zeros((0,), dtype=np.int32)
        valid_paths_concat = np.zeros((0, 2), dtype=np.float32)

    np.savez_compressed(
        arrays_npz,
        global_map=np.asarray(env.map, dtype=np.uint8),
        inflated_map=np.asarray(env.inflated_map, dtype=np.uint8),
        human_traj=np.asarray(human_traj, dtype=np.float32),
        robot_traj=np.asarray(robot_traj, dtype=np.float32),
        local_maps=np.asarray(local_maps, dtype=np.float32),
        replan_points=np.asarray(replan_points, dtype=np.float32) if replan_points else np.zeros((0, 2), dtype=np.float32),
        replan_points_valid=np.asarray(replan_points_valid, dtype=np.float32)
        if replan_points_valid
        else np.zeros((0, 2), dtype=np.float32),
        replan_points_invalid=np.asarray(replan_points_invalid, dtype=np.float32)
        if replan_points_invalid
        else np.zeros((0, 2), dtype=np.float32),
        valid_replan_paths_concat=valid_paths_concat,
        valid_replan_path_offsets=valid_path_offsets,
        valid_replan_path_lengths=valid_path_lens,
        replan_cones_valid_apex=np.asarray([c[0] for c in replan_cones_valid], dtype=np.float32)
        if replan_cones_valid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_valid_u=np.asarray([c[1] for c in replan_cones_valid], dtype=np.float32)
        if replan_cones_valid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_valid_v=np.asarray([c[2] for c in replan_cones_valid], dtype=np.float32)
        if replan_cones_valid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_valid_h=np.asarray([c[3] for c in replan_cones_valid], dtype=np.float32)
        if replan_cones_valid
        else np.zeros((0,), dtype=np.float32),
        replan_cones_valid_r=np.asarray([c[4] for c in replan_cones_valid], dtype=np.float32)
        if replan_cones_valid
        else np.zeros((0,), dtype=np.float32),
        replan_cones_invalid_apex=np.asarray([c[0] for c in replan_cones_invalid], dtype=np.float32)
        if replan_cones_invalid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_invalid_u=np.asarray([c[1] for c in replan_cones_invalid], dtype=np.float32)
        if replan_cones_invalid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_invalid_v=np.asarray([c[2] for c in replan_cones_invalid], dtype=np.float32)
        if replan_cones_invalid
        else np.zeros((0, 2), dtype=np.float32),
        replan_cones_invalid_h=np.asarray([c[3] for c in replan_cones_invalid], dtype=np.float32)
        if replan_cones_invalid
        else np.zeros((0,), dtype=np.float32),
        replan_cones_invalid_r=np.asarray([c[4] for c in replan_cones_invalid], dtype=np.float32)
        if replan_cones_invalid
        else np.zeros((0,), dtype=np.float32),
        intention_apex=np.asarray(intention_apex, dtype=np.float32),
        intention_u=np.asarray(intention_u, dtype=np.float32),
        intention_v=np.asarray(intention_v, dtype=np.float32),
        intention_h=np.asarray(intention_h, dtype=np.float32),
        intention_r=np.asarray(intention_r, dtype=np.float32),
        intention_angle_deg=np.asarray(intention_angle, dtype=np.float32),
        u_tangent_angle_deg=np.asarray([r["u_tangent_angle_deg"] for r in frame_arr], dtype=np.float32),
        u_normal_angle_deg=np.asarray([r["u_normal_angle_deg"] for r in frame_arr], dtype=np.float32),
        world_grid_closure_errors_axis=np.asarray(closure_err_axis, dtype=np.float32),
        world_grid_closure_errors_norm=np.asarray(closure_err_norm, dtype=np.float32),
        path_lengths=np.asarray(path_lengths, dtype=np.float32),
        path_collision_counts=np.asarray(path_collision_counts, dtype=np.int32),
        summary=np.asarray(
            [
                summary.max_roundtrip_err,
                summary.mean_roundtrip_err,
                summary.roundtrip_fail_ratio,
                summary.gamma_update_consistency,
                summary.gamma_source_consistency,
                summary.buffer_from_robot_consistency,
                summary.local_recon_mae_mean,
                summary.local_center_match_ratio,
                summary.replan_logic_consistency,
                summary.path_collision_free_ratio,
                summary.boundary_violation_ratio,
                summary.obstacle_ratio,
                float(summary.obstacle_components),
                float(summary.goal_reached),
                float(summary.steps),
            ],
            dtype=np.float32,
        ),
        summary_labels=np.asarray(
            [
                "max_roundtrip_err",
                "mean_roundtrip_err",
                "roundtrip_fail_ratio",
                "gamma_update_consistency",
                "gamma_source_consistency",
                "buffer_from_robot_consistency",
                "local_recon_mae_mean",
                "local_center_match_ratio",
                "replan_logic_consistency",
                "path_collision_free_ratio",
                "boundary_violation_ratio",
                "obstacle_ratio",
                "obstacle_components",
                "goal_reached",
                "steps",
            ],
            dtype=object,
        ),
    )

    # Report figure
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    ax0, ax1, ax2, ax3, ax4, ax5 = axes.flat

    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax0.imshow(env.map.T, origin="lower", extent=extent, cmap="gray_r", alpha=0.9)
    ax0.plot(human_traj[:, 0], human_traj[:, 1], color="#1f77b4", lw=2.0, label="human traj")
    rb = np.asarray(robot_traj, dtype=np.float32)
    ax0.plot(rb[:, 0], rb[:, 1], color="#d62728", lw=1.8, label="robot traj")
    if len(replan_points_valid) > 0:
        rp_ok = np.asarray(replan_points_valid, dtype=np.float32)
        ax0.scatter(rp_ok[:, 0], rp_ok[:, 1], s=18, c="#2ca02c", marker="o", label="replan valid")
    if len(replan_points_invalid) > 0:
        rp_bad = np.asarray(replan_points_invalid, dtype=np.float32)
        ax0.scatter(rp_bad[:, 0], rp_bad[:, 1], s=24, c="#ff00aa", marker="x", label="replan invalid")
    if len(valid_replan_paths) > 0:
        first_label = True
        for p in valid_replan_paths:
            if len(p) <= 1:
                continue
            ax0.plot(
                p[:, 0],
                p[:, 1],
                color="#00aa55",
                lw=0.9,
                alpha=0.45,
                label=("valid replanned path" if first_label else None),
            )
            first_label = False
    if len(replan_cones_valid) > 0:
        first = True
        for apex, u, v, h, rr in replan_cones_valid:
            _draw_intention_cone(
                ax0,
                apex,
                u,
                v,
                h,
                rr,
                color="#00aa00",
                lw=0.8,
                alpha=0.35,
            )
            if first:
                ax0.plot([], [], color="#00aa00", lw=1.2, label="valid cones")
                first = False
    if len(replan_cones_invalid) > 0:
        first = True
        for apex, u, v, h, rr in replan_cones_invalid:
            _draw_intention_cone(
                ax0,
                apex,
                u,
                v,
                h,
                rr,
                color="#ffd400",
                lw=0.8,
                alpha=0.35,
            )
            if first:
                ax0.plot([], [], color="#ffd400", lw=1.2, label="invalid cones")
                first = False
    ax0.set_title("Global Map + Human/Robot Traj + Replan + Intention")
    ax0.set_xlabel("x [m]")
    ax0.set_ylabel("y [m]")
    ax0.set_xlim(extent[0], extent[1])
    ax0.set_ylim(extent[2], extent[3])
    ax0.set_aspect("equal", adjustable="box")
    ax0.legend(loc="best", fontsize=8)

    fidx = np.arange(len(frame_arr))
    med_series = np.asarray([r["med"] for r in frame_arr], dtype=np.float32)
    dh_series = np.asarray([r["dist_robot_to_human_traj_m"] for r in frame_arr], dtype=np.float32)
    ax1.plot(fidx, med_series, color="#d62728", lw=1.6, label="MED")
    ax1.plot(fidx, dh_series, color="#1f77b4", lw=1.2, label="dist(robot,human traj)")
    ax1.set_title("Error Curves")
    ax1.set_xlabel("frame")
    ax1.set_ylabel("meter")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    rt_series = np.asarray([r["world_map_roundtrip_err_axis"] for r in frame_arr], dtype=np.float32)
    ax2.plot(fidx, rt_series, color="#9467bd", lw=1.6, label="world->map->world err")
    ax2.axhline(half_cell, color="black", ls="--", lw=1.0, label="half-cell")
    ax2.set_title("Coordinate Closure Error")
    ax2.set_xlabel("frame")
    ax2.set_ylabel("meter")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    buf_len = np.asarray([r["buffer_len"] for r in frame_arr], dtype=np.float32)
    gamma_upd = np.asarray([r["gamma_updated"] for r in frame_arr], dtype=np.float32)
    gamma_should = np.asarray([r["gamma_should_update"] for r in frame_arr], dtype=np.float32)
    ax3.plot(fidx, buf_len, color="#2ca02c", lw=1.5, label="|gamma_h|")
    ax3.plot(fidx, gamma_upd, color="#ff7f0e", lw=1.0, label="gamma updated")
    ax3.plot(fidx, gamma_should, color="#7f7f7f", lw=1.0, ls="--", label="update expected")
    ax3.set_title("Buffer Update Consistency")
    ax3.set_xlabel("frame")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    can_r = np.asarray([r["can_replan"] for r in frame_arr], dtype=np.float32)
    trig = np.asarray([r["triggered"] for r in frame_arr], dtype=np.float32)
    inv = np.asarray([r["invalid_trigger"] for r in frame_arr], dtype=np.float32)
    blk = np.asarray([r.get("blocked", 0) for r in frame_arr], dtype=np.float32)
    ax4.plot(fidx, can_r, lw=1.2, color="#1f77b4", label="can_replan")
    ax4.plot(fidx, trig, lw=1.2, color="#d62728", label="triggered(exec)")
    ax4.plot(fidx, inv, lw=1.2, color="#9467bd", label="invalid_trigger")
    ax4.plot(fidx, blk, lw=1.2, color="#2ca02c", label="blocked")
    ax4.set_title("Replan Trigger Logic")
    ax4.set_xlabel("frame")
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=8)

    angle_s = np.asarray([r["intention_angle_deg"] for r in frame_arr], dtype=np.float32)
    u_tan_s = np.asarray([r["u_tangent_angle_deg"] for r in frame_arr], dtype=np.float32)
    u_nrm_s = np.asarray([r["u_normal_angle_deg"] for r in frame_arr], dtype=np.float32)
    ax5.plot(fidx, angle_s, lw=1.2, color="#8c564b", label="intention angle")
    ax5.plot(fidx, u_tan_s, lw=1.2, color="#1f77b4", label="u vs tangent")
    ax5.plot(fidx, u_nrm_s, lw=1.2, color="#17becf", label="u vs normal")
    ax5.set_title("Intention Direction Diagnostics")
    ax5.set_ylabel("deg")
    ax5.set_xlabel("frame")
    ax5.grid(alpha=0.25)
    ax5.legend(fontsize=8)

    fig.suptitle(
        (
            f"Unified Env Validation | seed={seed} | steps={summary.steps} | "
            f"goal_reached={summary.goal_reached} | "
            f"roundtrip(max/mean/fail)={summary.max_roundtrip_err:.4f}/"
            f"{summary.mean_roundtrip_err:.4f}/{summary.roundtrip_fail_ratio:.2%} | "
            f"gamma(update/src/buf)={summary.gamma_update_consistency:.2%}/"
            f"{summary.gamma_source_consistency:.2%}/{summary.buffer_from_robot_consistency:.2%} | "
            f"path_collision_free={summary.path_collision_free_ratio:.2%}"
        ),
        fontsize=11,
    )
    fig.savefig(report_png, dpi=180)
    plt.close(fig)

    print("=== Unified Validation Completed ===")
    print(f"frame_log.csv : {frame_csv}")
    print(f"arrays.npz    : {arrays_npz}")
    print(f"report.png    : {report_png}")
    print(
        "summary: "
        f"roundtrip max={summary.max_roundtrip_err:.6f}, "
        f"mean={summary.mean_roundtrip_err:.6f}, "
        f"half-cell fail ratio={summary.roundtrip_fail_ratio:.2%}, "
        f"gamma update/src/buffer={summary.gamma_update_consistency:.2%}/"
        f"{summary.gamma_source_consistency:.2%}/{summary.buffer_from_robot_consistency:.2%}, "
        f"path collision-free={summary.path_collision_free_ratio:.2%}, "
        f"local center match={summary.local_center_match_ratio:.2%}, "
        f"replan logic={summary.replan_logic_consistency:.2%}, "
        f"replan(valid/invalid)={len(replan_points_valid)}/{len(replan_points_invalid)}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Unified one-shot environment validation.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "unified_env_validation"),
        help="Output directory (will contain only frame_log.csv, arrays.npz, report.png).",
    )
    parser.add_argument("--seed", type=int, default=20260410, help="Random seed.")
    parser.add_argument("--max-steps", type=int, default=220, help="Max frames for single replay.")
    parser.add_argument("--h", type=float, default=2.5, help="Base h for intention domain.")
    parser.add_argument("--r", type=float, default=1.8, help="Base r for intention domain.")
    parser.add_argument(
        "--action-mode",
        type=str,
        default="always_trigger",
        choices=["always_trigger", "demo_recover_goal", "mixed_replan_diag"],
        help="Validation action pattern. mixed_replan_diag: alternating invalid/valid probes for plotting.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_validation(
        output_dir=args.output_dir,
        seed=args.seed,
        max_steps=args.max_steps,
        h_base=args.h,
        r_base=args.r,
        action_mode=args.action_mode,
    )
