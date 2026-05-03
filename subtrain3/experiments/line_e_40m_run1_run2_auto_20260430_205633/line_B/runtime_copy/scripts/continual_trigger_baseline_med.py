import argparse
import copy
import csv
import os
import random
import sys
from typing import Dict, List, Optional

import numpy as np
import yaml
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from planner.astar import astar_grid
from planner.replanning import replan_path


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _polyline_length(path: np.ndarray) -> float:
    pts = np.asarray(path, dtype=np.float32)
    if len(pts) < 2:
        return 0.0
    seg = np.diff(pts, axis=0)
    return float(np.sum(np.linalg.norm(seg, axis=1)))


def _paper_med_local(robot_path: np.ndarray, human_path: np.ndarray, robot_pos: np.ndarray, horizon: int) -> float:
    rp = np.asarray(robot_path, dtype=np.float32)
    hp = np.asarray(human_path, dtype=np.float32)
    pos = np.asarray(robot_pos, dtype=np.float32)
    if len(rp) == 0 or len(hp) == 0 or int(horizon) <= 0:
        return 0.0
    k_r = int(np.argmin(np.linalg.norm(rp - pos[None, :], axis=1)))
    k_h = int(np.argmin(np.linalg.norm(hp - pos[None, :], axis=1)))
    idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + int(horizon)), 0, len(rp) - 1)
    idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + int(horizon)), 0, len(hp) - 1)
    pr = rp[idx_r]
    ph = hp[idx_h]
    d = np.linalg.norm(pr - ph, axis=1)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    return float(np.mean(d))


def _pairwise_min_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if len(aa) == 0 or len(bb) == 0:
        return np.zeros((0,), dtype=np.float32)
    diff = aa[:, None, :] - bb[None, :, :]
    d = np.linalg.norm(diff, axis=2)
    return np.min(d, axis=1)


def _sym_chamfer(a: np.ndarray, b: np.ndarray) -> float:
    da = _pairwise_min_dists(a, b)
    db = _pairwise_min_dists(b, a)
    if len(da) == 0 or len(db) == 0:
        return 0.0
    return float(0.5 * (np.mean(da) + np.mean(db)))


def _sym_hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    da = _pairwise_min_dists(a, b)
    db = _pairwise_min_dists(b, a)
    if len(da) == 0 or len(db) == 0:
        return 0.0
    return float(max(np.max(da), np.max(db)))


def _pack_paths(paths: List[np.ndarray]):
    if len(paths) == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    offsets = []
    lengths = []
    chunks = []
    cur = 0
    for p in paths:
        pp = np.asarray(p, dtype=np.float32)
        if pp.ndim != 2 or pp.shape[1] != 2 or len(pp) == 0:
            continue
        offsets.append(cur)
        lengths.append(int(len(pp)))
        chunks.append(pp)
        cur += int(len(pp))
    if len(chunks) == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.vstack(chunks).astype(np.float32),
        np.asarray(offsets, dtype=np.int32),
        np.asarray(lengths, dtype=np.int32),
    )


def _draw_baseline_report(
    env: SharedEnv,
    human_traj: np.ndarray,
    robot_traj: np.ndarray,
    replan_concat: np.ndarray,
    replan_offsets: np.ndarray,
    replan_lengths: np.ndarray,
    replan_decision_frames: np.ndarray,
    out_png: str,
    seed: int,
    follow_human_traj_motion: bool,
):
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 7.2), constrained_layout=True)
    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax.imshow(env.map.T, origin="lower", extent=extent, cmap="gray_r")

    if len(human_traj) > 0:
        ax.plot(
            human_traj[:, 0],
            human_traj[:, 1],
            color="#1f77b4",
            lw=2.0,
            alpha=0.95,
            label="human traj",
        )
    if len(robot_traj) > 0:
        ax.plot(
            robot_traj[:, 0],
            robot_traj[:, 1],
            color="#2ca02c",
            lw=1.8,
            alpha=0.90,
            label="robot traj",
        )
    if len(replan_offsets) > 0:
        first_label = True
        n_paths = int(len(replan_offsets))
        for i in range(n_paths):
            st = int(replan_offsets[i])
            ln = int(replan_lengths[i])
            seg = replan_concat[st : st + ln]
            if len(seg) < 2:
                continue
            alpha = 0.18 if i < max(0, n_paths - 8) else 0.35
            lw = 1.0 if i < max(0, n_paths - 8) else 1.4
            ax.plot(
                seg[:, 0],
                seg[:, 1],
                color="#d62728",
                lw=lw,
                alpha=alpha,
                label=("replanned path(s)" if first_label else None),
            )
            first_label = False
        # Mark replan decision points.
        pts = []
        for fr in np.asarray(replan_decision_frames, dtype=np.int32):
            if 0 <= int(fr) < len(robot_traj):
                pts.append(robot_traj[int(fr)])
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

    st = np.asarray(env.start_pos_template, dtype=np.float32)
    gl = np.asarray(env.goal_pos_template, dtype=np.float32)
    ax.scatter([st[0]], [st[1]], c="green", s=62, edgecolors="black", linewidths=0.4, label="start")
    ax.scatter([gl[0]], [gl[1]], c="red", s=62, edgecolors="black", linewidths=0.4, label="goal")

    motion_tag = "follow_human_traj_motion=1" if bool(follow_human_traj_motion) else "follow_human_traj_motion=0"
    ax.set_title(f"Continual Baseline (No Intention Domain) | {motion_tag} | seed={int(seed)}")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _run_one(
    seed: int,
    config: dict,
    out_dir: str,
    h: float,
    r: float,
    gate_on_intervention: bool,
    use_disk_map_bank: bool,
    disk_map_bank_dir: Optional[str],
    no_intention_planner: str,
    follow_human_traj_motion: bool,
    generate_report: bool,
    max_frames: Optional[int] = None,
) -> Dict[str, float]:
    os.makedirs(out_dir, exist_ok=True)
    _set_seed(seed)

    cfg = copy.deepcopy(config)
    # Always disable in-memory map pool here; this script should either
    # draw from disk map bank or regenerate maps on-the-fly per seed.
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = bool(use_disk_map_bank)
    if bool(use_disk_map_bank) and disk_map_bank_dir:
        cfg["env"]["disk_map_bank_dir"] = str(disk_map_bank_dir)
    # Baseline replay mode:
    # - follow_human_traj_motion=False: robot follows external replanned path
    # - follow_human_traj_motion=True : robot follows generated human trajectory
    cfg["env"]["follow_human_traj_motion"] = bool(follow_human_traj_motion)
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    env = SharedEnv(cfg)
    env.reset()
    decision_interval = max(
        1,
        int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))),
    )
    rollout_max_frames = None if max_frames is None else int(max_frames)

    meds_frame: List[float] = []
    meds_decision_info: List[float] = []
    meds_decision_paper: List[float] = []
    rewards: List[float] = []
    frame_log_rows = []
    decision_log_rows = []
    robot_traj: List[np.ndarray] = [np.asarray(env.robot_pos, dtype=np.float32).copy()]
    replan_paths: List[np.ndarray] = []
    replan_decision_frames: List[int] = []
    replan_attempts = 0
    replan_success = 0
    gate_true_count = 0
    gate_eval_count = 0

    # Complexity diagnostics on the same map/trajectory as evaluation.
    human_traj = np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    shortest_path = astar_grid(
        env.inflated_map,
        env.robot_pos.copy(),
        env.goal_pos.copy(),
        env.res,
        inflate_obstacles=False,
        max_iter=max(
            int(getattr(env, "replan_astar_max_iter", 3000)),
            int(0.25 * float(env.grid_size * env.grid_size)),
        ),
    )
    if shortest_path is None:
        shortest_path = np.asarray([env.robot_pos.copy(), env.goal_pos.copy()], dtype=np.float32)
    else:
        shortest_path = np.asarray(shortest_path, dtype=np.float32)
    human_len = _polyline_length(human_traj)
    shortest_len = _polyline_length(shortest_path)
    len_ratio = float(human_len / max(shortest_len, 1e-6))
    chamfer_h_short = _sym_chamfer(human_traj, shortest_path)
    hausdorff_h_short = _sym_hausdorff(human_traj, shortest_path)
    h_to_short = _pairwise_min_dists(human_traj, shortest_path)
    mean_xtrack = float(np.mean(h_to_short)) if len(h_to_short) > 0 else 0.0
    p95_xtrack = float(np.percentile(h_to_short, 95.0)) if len(h_to_short) > 0 else 0.0
    detour_ratio_0p5 = float(np.mean(h_to_short > 0.5)) if len(h_to_short) > 0 else 0.0

    done = False
    frame = 0
    decision_step = 0
    while (not done) and ((rollout_max_frames is None) or (frame < rollout_max_frames)):
        # Baseline mode:
        # - no gate: replan every decision interval (continually triggered baseline)
        # - gate on: replan only when intervention proxy is active and gamma_h is ready
        can_replan_now = bool(len(getattr(env, "intervention_buffer", [])) >= int(getattr(env, "H_h", 20)))
        human_involved_now = bool(getattr(env, "_human_intervening", False))
        gate_pass = bool(can_replan_now and human_involved_now)
        gate_eval_count += 1
        if gate_pass:
            gate_true_count += 1
        do_replan = (not bool(gate_on_intervention)) or gate_pass

        paper_med_before_step = _paper_med_local(
            np.asarray(getattr(env, "robot_path", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32),
            int(getattr(env, "H_r", 100)),
        )
        meds_decision_paper.append(float(paper_med_before_step))

        selected_path = None
        decision_selected_path = None
        if do_replan:
            replan_attempts += 1
            new_plan = replan_path(
                env.inflated_map,
                env.robot_pos.copy(),
                env.goal_pos.copy(),
                None,
                env.res,
                sample_count=int(getattr(env, "replan_sample_count", 24)),
                max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
                astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
                no_intention_planner=str(no_intention_planner),
            )

            if new_plan is not None:
                selected_path = new_plan
                if selected_path is not None and len(selected_path) > 1:
                    replan_success += 1
                    selected_path = env._smooth_robot_path(
                        selected_path,
                        env.robot_pos.copy(),
                        env.goal_pos.copy(),
                    )
                    env.robot_path = np.asarray(selected_path, dtype=np.float32)
                    decision_selected_path = np.asarray(selected_path, dtype=np.float32)
            # Fallback: direct global replanning from current pose to final goal.
            if selected_path is None or len(selected_path) <= 1:
                a_path = astar_grid(
                    env.inflated_map,
                    env.robot_pos.copy(),
                    env.goal_pos.copy(),
                    env.res,
                    inflate_obstacles=False,
                    max_iter=max(
                        int(getattr(env, "replan_astar_max_iter", 3000)),
                        int(0.25 * float(env.grid_size * env.grid_size)),
                    ),
                )
                if a_path is not None and len(a_path) > 1:
                    replan_success += 1
                    selected_path = env._smooth_robot_path(
                        a_path,
                        env.robot_pos.copy(),
                        env.goal_pos.copy(),
                    )
                    env.robot_path = np.asarray(selected_path, dtype=np.float32)
                    decision_selected_path = np.asarray(selected_path, dtype=np.float32)
        if decision_selected_path is not None and len(decision_selected_path) > 1:
            replan_paths.append(decision_selected_path.copy())
            replan_decision_frames.append(int(frame))

        for inner_t in range(decision_interval):
            if (rollout_max_frames is not None) and (frame >= rollout_max_frames):
                break
            _, _, rew, done, info = env.step(0, h, r)
            med = float(info.get("MED", 0.0))
            meds_frame.append(med)
            rewards.append(float(rew))
            if inner_t == 0:
                meds_decision_info.append(med)
                decision_log_rows.append(
                    {
                        "decision_step": int(decision_step),
                        "frame": int(frame),
                        "paper_med_before_step": float(paper_med_before_step),
                        "info_med_after_first_inner_step": float(med),
                        "can_replan": int(info.get("can_replan", 0)),
                        "human_involved": int(info.get("human_involved", 0)),
                        "gate_pass": int(gate_pass),
                        "replan_attempted": int(do_replan),
                        "triggered_env_internal": int(info.get("triggered", 0)),
                        "replan_path_len": int(len(decision_selected_path)) if decision_selected_path is not None else 0,
                    }
                )
            frame_log_rows.append(
                {
                    "frame": int(frame),
                    "inner_t": int(inner_t),
                    "MED": med,
                    "reward": float(rew),
                    "r_task": float(info.get("r_task", 0.0)),
                    "r_reg": float(info.get("r_reg", 0.0)),
                    "r_term": float(info.get("r_term", 0.0)),
                    "robot_x": float(env.robot_pos[0]),
                    "robot_y": float(env.robot_pos[1]),
                    "can_replan": int(info.get("can_replan", 0)),
                    "human_involved": int(info.get("human_involved", 0)),
                    "gate_pass_decision": int(gate_pass),
                    "replan_attempted_decision": int(do_replan),
                    "triggered_env_internal": int(info.get("triggered", 0)),
                }
            )
            robot_traj.append(np.asarray(env.robot_pos, dtype=np.float32).copy())
            frame += 1
            if done:
                break
        decision_step += 1

    frame_csv = os.path.join(out_dir, "frame_log.csv")
    with open(frame_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_log_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_log_rows)

    decision_csv = os.path.join(out_dir, "decision_log.csv")
    if len(decision_log_rows) > 0:
        with open(decision_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(decision_log_rows[0].keys()))
            w.writeheader()
            w.writerows(decision_log_rows)
    else:
        decision_csv = ""

    arrays_npz = ""
    report_png = ""
    if bool(generate_report):
        robot_traj_arr = np.asarray(robot_traj, dtype=np.float32)
        replan_concat, replan_offsets, replan_lengths = _pack_paths(replan_paths)
        replan_frames_arr = np.asarray(replan_decision_frames, dtype=np.int32)
        arrays_npz = os.path.join(out_dir, "arrays.npz")
        np.savez_compressed(
            arrays_npz,
            seed=np.asarray([int(seed)], dtype=np.int64),
            resolution=np.asarray([float(env.res)], dtype=np.float32),
            control_step_m=np.asarray([float(env.control_step_m)], dtype=np.float32),
            map=env.map.astype(np.uint8),
            inflated_map=env.inflated_map.astype(np.uint8),
            human_traj=np.asarray(human_traj, dtype=np.float32),
            robot_traj=np.asarray(robot_traj_arr, dtype=np.float32),
            replan_paths_concat=np.asarray(replan_concat, dtype=np.float32),
            replan_path_offsets=np.asarray(replan_offsets, dtype=np.int32),
            replan_path_lengths=np.asarray(replan_lengths, dtype=np.int32),
            replan_decision_frames=np.asarray(replan_frames_arr, dtype=np.int32),
            start=np.asarray(env.start_pos_template, dtype=np.float32),
            goal=np.asarray(env.goal_pos_template, dtype=np.float32),
            follow_human_traj_motion=np.asarray([int(bool(follow_human_traj_motion))], dtype=np.int32),
            no_intention_planner=np.asarray([str(no_intention_planner)]),
        )
        report_png = os.path.join(out_dir, "report.png")
        _draw_baseline_report(
            env=env,
            human_traj=np.asarray(human_traj, dtype=np.float32),
            robot_traj=np.asarray(robot_traj_arr, dtype=np.float32),
            replan_concat=np.asarray(replan_concat, dtype=np.float32),
            replan_offsets=np.asarray(replan_offsets, dtype=np.int32),
            replan_lengths=np.asarray(replan_lengths, dtype=np.int32),
            replan_decision_frames=np.asarray(replan_frames_arr, dtype=np.int32),
            out_png=report_png,
            seed=int(seed),
            follow_human_traj_motion=bool(follow_human_traj_motion),
        )

    med_frame_arr = np.asarray(meds_frame, dtype=np.float32)
    med_decision_info_arr = np.asarray(meds_decision_info, dtype=np.float32)
    med_decision_paper_arr = np.asarray(meds_decision_paper, dtype=np.float32)
    rew_arr = np.asarray(rewards, dtype=np.float32)
    med_frame_std = float(np.std(med_frame_arr, ddof=1)) if len(med_frame_arr) > 1 else 0.0
    med_decision_info_std = (
        float(np.std(med_decision_info_arr, ddof=1)) if len(med_decision_info_arr) > 1 else 0.0
    )
    med_decision_paper_std = (
        float(np.std(med_decision_paper_arr, ddof=1)) if len(med_decision_paper_arr) > 1 else 0.0
    )
    return {
        "seed": int(seed),
        "frames": int(frame),
        "decision_steps": int(decision_step),
        "done": int(done),
        "mean_med_frame": float(np.mean(med_frame_arr)) if len(med_frame_arr) > 0 else 0.0,
        "std_med_frame": float(med_frame_std),
        "mean_med_decision_info": (
            float(np.mean(med_decision_info_arr)) if len(med_decision_info_arr) > 0 else 0.0
        ),
        "std_med_decision_info": float(med_decision_info_std),
        "mean_emed_paper": (
            float(np.mean(med_decision_paper_arr)) if len(med_decision_paper_arr) > 0 else 0.0
        ),
        "std_emed_paper": float(med_decision_paper_std),
        "mean_reward": float(np.mean(rew_arr)) if len(rew_arr) > 0 else 0.0,
        "replan_attempts": int(replan_attempts),
        "replan_successes": int(replan_success),
        "replan_success_rate": float(replan_success / max(1, replan_attempts)),
        "gate_true_rate": float(gate_true_count / max(1, gate_eval_count)),
        "human_len_m": float(human_len),
        "shortest_len_m": float(shortest_len),
        "human_len_ratio_vs_shortest": float(len_ratio),
        "chamfer_human_shortest_m": float(chamfer_h_short),
        "hausdorff_human_shortest_m": float(hausdorff_h_short),
        "mean_xtrack_human_to_shortest_m": float(mean_xtrack),
        "p95_xtrack_human_to_shortest_m": float(p95_xtrack),
        "detour_ratio_gt_0p5m": float(detour_ratio_0p5),
        "frame_log_csv": frame_csv,
        "decision_log_csv": decision_csv,
        "arrays_npz": arrays_npz,
        "report_png": report_png,
        "no_intention_planner": str(no_intention_planner),
        "follow_human_traj_motion": int(bool(follow_human_traj_motion)),
    }


def parse_args():
    p = argparse.ArgumentParser(
        description="Continually triggered baseline: replan every high-level decision interval."
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "continual_trigger_baseline_20"),
    )
    p.add_argument(
        "--config",
        type=str,
        default=os.path.join(ROOT, "config.yaml"),
        help="Path to config file.",
    )
    p.add_argument(
        "--use-disk-map-bank",
        action="store_true",
        default=True,
        help="Use existing disk map bank.",
    )
    p.add_argument(
        "--no-use-disk-map-bank",
        action="store_true",
        help="Disable disk map bank and regenerate maps from current code per seed.",
    )
    p.add_argument(
        "--disk-map-bank-dir",
        type=str,
        default=None,
        help="Override disk map bank dir (e.g., subtrain/data/map_bank_20k).",
    )
    p.add_argument(
        "--gate-on-intervention",
        action="store_true",
        default=False,
        help="Enable intervention gate before external replanning (paper baseline is OFF).",
    )
    p.add_argument(
        "--no-gate-on-intervention",
        action="store_true",
        help="Disable intervention gate (pure continually-triggered baseline).",
    )
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[
            20260421,
            20260422,
            20260423,
            20260424,
            20260425,
            20260426,
            20260427,
            20260428,
            20260429,
            20260430,
            20260431,
            20260432,
            20260433,
            20260434,
            20260435,
            20260436,
            20260437,
            20260438,
            20260439,
            20260440,
        ],
    )
    p.add_argument("--h", type=float, default=2.5, help="Intention-domain height placeholder.")
    p.add_argument("--r", type=float, default=1.8, help="Intention-domain radius placeholder.")
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional rollout truncation cap. Default follows env done semantics.",
    )
    p.add_argument(
        "--no-intention-planner",
        type=str,
        default="gvd_v5",
        choices=["gvd_v5", "astar"],
        help="Planner used when intention=None in continual baseline.",
    )
    p.add_argument(
        "--follow-human-traj-motion",
        action="store_true",
        default=False,
        help="Use env.follow_human_traj_motion=True during replay.",
    )
    p.add_argument(
        "--no-follow-human-traj-motion",
        action="store_true",
        help="Force env.follow_human_traj_motion=False during replay.",
    )
    p.add_argument(
        "--no-report",
        action="store_true",
        help="Compute metrics only; do not save arrays/report.png.",
    )
    return p.parse_args()


def main():
    args = parse_args()
    with open(os.path.abspath(args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gate_on_intervention = bool(args.gate_on_intervention) and (not bool(args.no_gate_on_intervention))
    use_disk_map_bank = bool(args.use_disk_map_bank) and (not bool(args.no_use_disk_map_bank))
    follow_human_traj_motion = bool(args.follow_human_traj_motion) and (not bool(args.no_follow_human_traj_motion))
    generate_report = not bool(args.no_report)

    os.makedirs(args.output_dir, exist_ok=True)
    mode = "gated_continual" if gate_on_intervention else "continual"
    motion_mode = "follow_human_traj" if follow_human_traj_motion else "follow_replanned_path"
    bank_dir = (
        str(args.disk_map_bank_dir)
        if args.disk_map_bank_dir
        else str(cfg.get("env", {}).get("disk_map_bank_dir", ""))
    )
    print(
        f"mode={mode} | use_disk_map_bank={bool(use_disk_map_bank)} "
        f"| disk_map_bank_dir={bank_dir} | motion={motion_mode} | report={int(generate_report)}"
    )
    rows = []
    for seed in args.seeds:
        out_dir = os.path.join(args.output_dir, f"map_seed_{int(seed)}")
        row = _run_one(
            int(seed),
            cfg,
            out_dir,
            h=float(args.h),
            r=float(args.r),
            gate_on_intervention=gate_on_intervention,
            use_disk_map_bank=bool(use_disk_map_bank),
            disk_map_bank_dir=(str(args.disk_map_bank_dir) if args.disk_map_bank_dir else None),
            no_intention_planner=str(args.no_intention_planner),
            follow_human_traj_motion=bool(follow_human_traj_motion),
            generate_report=bool(generate_report),
            max_frames=args.max_frames,
        )
        rows.append(row)
        print(
            f"[seed {seed}] frames={row['frames']} decisions={row['decision_steps']} "
            f"eMED_paper={row['mean_emed_paper']:.3f}±{row['std_emed_paper']:.3f} "
            f"med_frame={row['mean_med_frame']:.3f}±{row['std_med_frame']:.3f} "
            f"replan_success={row['replan_successes']}/{row['replan_attempts']} "
            f"gate_true={row['gate_true_rate']:.3f} "
            f"len_ratio={row['human_len_ratio_vs_shortest']:.2f}"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    seed_mean_emed_paper = np.asarray([float(r["mean_emed_paper"]) for r in rows], dtype=np.float32)
    seed_std_emed_paper = np.asarray([float(r["std_emed_paper"]) for r in rows], dtype=np.float32)
    seed_mean_med_frame = np.asarray([float(r["mean_med_frame"]) for r in rows], dtype=np.float32)
    seed_mean_len_ratio = np.asarray(
        [float(r["human_len_ratio_vs_shortest"]) for r in rows], dtype=np.float32
    )
    seed_mean_chamfer = np.asarray(
        [float(r["chamfer_human_shortest_m"]) for r in rows], dtype=np.float32
    )
    seed_mean_hausdorff = np.asarray(
        [float(r["hausdorff_human_shortest_m"]) for r in rows], dtype=np.float32
    )
    seed_mean_detour = np.asarray([float(r["detour_ratio_gt_0p5m"]) for r in rows], dtype=np.float32)
    overall = {
        "seed_count": int(len(rows)),
        "mode": mode,
        "motion_mode": motion_mode,
        "avg_emed_paper_over_seeds": float(np.mean(seed_mean_emed_paper)),
        "std_emed_paper_over_seeds": (
            float(np.std(seed_mean_emed_paper, ddof=1)) if len(rows) > 1 else 0.0
        ),
        "avg_emed_paper_frame_std_over_seeds": float(np.mean(seed_std_emed_paper)),
        "avg_med_frame_over_seeds": float(np.mean(seed_mean_med_frame)),
        "std_med_frame_over_seeds": (
            float(np.std(seed_mean_med_frame, ddof=1)) if len(rows) > 1 else 0.0
        ),
        "avg_human_len_ratio_vs_shortest": float(np.mean(seed_mean_len_ratio)),
        "std_human_len_ratio_vs_shortest": (
            float(np.std(seed_mean_len_ratio, ddof=1)) if len(rows) > 1 else 0.0
        ),
        "avg_chamfer_human_shortest_m": float(np.mean(seed_mean_chamfer)),
        "avg_hausdorff_human_shortest_m": float(np.mean(seed_mean_hausdorff)),
        "avg_detour_ratio_gt_0p5m": float(np.mean(seed_mean_detour)),
        "avg_replan_success_rate": float(
            np.mean([float(r["replan_success_rate"]) for r in rows])
        ),
        "avg_gate_true_rate": float(
            np.mean([float(r["gate_true_rate"]) for r in rows])
        ),
    }
    overall_csv = os.path.join(args.output_dir, "overall_stats.csv")
    with open(overall_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(overall.keys()))
        w.writeheader()
        w.writerow(overall)

    print(f"summary: {summary_csv}")
    print(f"overall: {overall_csv}")
    print(
        "baseline_eMED_paper: "
        f"{overall['avg_emed_paper_over_seeds']:.6f} ± {overall['std_emed_paper_over_seeds']:.6f} "
        "(seed-wise mean±std over decision steps)"
    )
    print(
        "baseline_MED_frame: "
        f"{overall['avg_med_frame_over_seeds']:.6f} ± {overall['std_med_frame_over_seeds']:.6f} "
        "(seed-wise mean±std over low-level frames)"
    )


if __name__ == "__main__":
    main()
