import argparse
import copy
import csv
import glob
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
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
from model.network import SharedControlNet
from planner.intention_domain import get_intention_domain
from planner.replanning import replan_path


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_checkpoint(checkpoint: Optional[str], max_step: Optional[int]) -> str:
    if checkpoint:
        ckpt = os.path.abspath(checkpoint)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        return ckpt

    candidates = glob.glob(os.path.join(ROOT, "checkpoints", "model_step_*.pth"))
    if not candidates:
        raise FileNotFoundError("no checkpoints found in ./checkpoints")

    parsed = []
    for p in candidates:
        name = os.path.basename(p)
        try:
            step = int(name.split("_step_")[-1].split(".pth")[0])
        except Exception:
            continue
        if (max_step is None) or (step <= int(max_step)):
            parsed.append((step, p))
    if not parsed:
        raise FileNotFoundError(f"no checkpoints <= max_step={max_step}")
    parsed.sort(key=lambda x: x[0], reverse=True)
    return parsed[0][1]


def _load_policy(config: dict, checkpoint: str, device: torch.device) -> Tuple[SharedControlNet, int]:
    net = SharedControlNet(history_len=config["env"]["H_h"], plan_len=config["env"]["H_r"]).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    try:
        step = int(os.path.basename(checkpoint).split("_step_")[-1].split(".pth")[0])
    except Exception:
        step = -1
    return net, step


def _policy_action(
    net: SharedControlNet,
    state_map: np.ndarray,
    state_vec: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> Tuple[int, np.ndarray]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        if deterministic:
            a_d = int(torch.argmax(logits, dim=-1).item())
            a_c = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        else:
            dist_d = torch.distributions.Categorical(logits=logits)
            dist_c = torch.distributions.Normal(mu_raw, std)
            a_d = int(dist_d.sample().item())
            z = dist_c.sample()
            a_c = (low + span * torch.sigmoid(z)).squeeze(0)
    a_c = a_c.detach().cpu().numpy().astype(np.float32)
    a_c[0] = float(np.clip(a_c[0], 0.5, 5.0))
    a_c[1] = float(np.clip(a_c[1], 0.1, 3.5))
    return a_d, a_c


def _nearest_traj_dist(point: np.ndarray, traj: np.ndarray) -> float:
    if traj is None or len(traj) == 0:
        return 0.0
    d = np.linalg.norm(traj - point[None, :], axis=1)
    return float(np.min(d))


def _cone_vertices(apex: np.ndarray, u: np.ndarray, v: np.ndarray, h: float, r: float) -> np.ndarray:
    p0 = np.asarray(apex, dtype=np.float32)
    p1 = p0 + np.asarray(u, dtype=np.float32) * float(h) + np.asarray(v, dtype=np.float32) * float(r)
    p2 = p0 + np.asarray(u, dtype=np.float32) * float(h) - np.asarray(v, dtype=np.float32) * float(r)
    return np.vstack((p0, p1, p2)).astype(np.float32)


def _plot_report(
    out_png: str,
    env: SharedEnv,
    robot_traj: np.ndarray,
    human_traj: np.ndarray,
    frame_idx: np.ndarray,
    reward_arr: np.ndarray,
    med_arr: np.ndarray,
    align_arr: np.ndarray,
    r_task_arr: np.ndarray,
    r_reg_arr: np.ndarray,
    trig_arr: np.ndarray,
    angle_arr: np.ndarray,
    h_dec: np.ndarray,
    r_dec: np.ndarray,
    dec_frames: np.ndarray,
    human_involved_arr: np.ndarray,
    replan_points: np.ndarray,
    invalid_points: np.ndarray,
    replan_paths: List[np.ndarray],
    candidate_replan_paths: List[np.ndarray],
    cones: List[Dict[str, np.ndarray]],
):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    ax_map, ax_err, ax_rew, ax_act = axs.flat

    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax_map.imshow(env.map.T, origin="lower", extent=extent, cmap="gray_r")
    if len(cones) > 0:
        first_cone = True
        first_cone_invalid = True
        for c in cones:
            if int(c.get("selected", 0)) != 1:
                continue
            verts = _cone_vertices(
                c["apex"],
                c["u"],
                c["v"],
                float(c["h"]),
                float(c["r"]),
            )
            is_valid = int(c.get("valid", 1)) == 1
            fill_color = "#ff7f0e" if is_valid else "#d62728"
            edge_color = "#c65f00" if is_valid else "#8b1a1a"
            if is_valid:
                cone_label = "intention cone (triggered)"
                label = cone_label if first_cone else None
                first_cone = False
            else:
                cone_label = "intention cone (triggered invalid)"
                label = cone_label if first_cone_invalid else None
                first_cone_invalid = False
            ax_map.fill(
                verts[:, 0],
                verts[:, 1],
                color=fill_color,
                alpha=0.12,
                linewidth=0.0,
                zorder=1,
            )
            ax_map.plot(
                [verts[0, 0], verts[1, 0], verts[2, 0], verts[0, 0]],
                [verts[0, 1], verts[1, 1], verts[2, 1], verts[0, 1]],
                color=edge_color,
                alpha=0.42,
                linewidth=0.9,
                label=label,
                zorder=2,
            )
    if len(human_traj) > 0:
        ax_map.plot(human_traj[:, 0], human_traj[:, 1], color="#1f77b4", lw=1.8, label="human traj")
    if len(robot_traj) > 0:
        ax_map.plot(robot_traj[:, 0], robot_traj[:, 1], color="#2ca02c", lw=1.6, label="robot traj")
    if len(robot_traj) > 1 and len(human_involved_arr) > 0:
        intv = np.asarray(human_involved_arr, dtype=np.int32).reshape(-1)
        nseg = min(len(intv), len(robot_traj) - 1)
        first = True
        for i in range(nseg):
            if intv[i] == 1:
                seg = robot_traj[i : i + 2]
                ax_map.plot(
                    seg[:, 0],
                    seg[:, 1],
                    color="#ff7f0e",
                    lw=2.2,
                    alpha=0.95,
                    label="human involved segment" if first else None,
                )
                first = False
    if len(replan_points) > 0:
        ax_map.scatter(replan_points[:, 0], replan_points[:, 1], c="#d62728", s=18, label="replan points")
    if len(invalid_points) > 0:
        ax_map.scatter(invalid_points[:, 0], invalid_points[:, 1], c="#ff7f0e", s=20, marker="x", label="invalid replans")
    if len(replan_paths) > 0:
        for i, rp in enumerate(replan_paths):
            rp_arr = np.asarray(rp, dtype=np.float32)
            if len(rp_arr) <= 1:
                continue
            ax_map.plot(
                rp_arr[:, 0],
                rp_arr[:, 1],
                color="#d62728",
                lw=1.1,
                alpha=0.60,
                linestyle="-",
                label="replan path" if i == 0 else None,
            )
    ax_map.scatter([env.start_pos_template[0]], [env.start_pos_template[1]], c="green", s=45, label="start")
    ax_map.scatter([env.goal_pos_template[0]], [env.goal_pos_template[1]], c="red", s=45, label="goal")

    ax_map.set_title("Map Overlay: Human/Robot/Replan with Human-Involved Segments")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.set_xlim(extent[0], extent[1])
    ax_map.set_ylim(extent[2], extent[3])
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.legend(loc="lower right", fontsize=8)

    ax_err.plot(frame_idx, med_arr, color="#d62728", lw=1.6, label="MED")
    ax_err.plot(frame_idx, align_arr, color="#9467bd", lw=1.4, label="align err (robot-human)")
    ax_err.set_title("Error Curves")
    ax_err.set_xlabel("frame")
    ax_err.set_ylabel("error [m]")
    ax_err.legend(loc="upper right", fontsize=8)
    ax_err.grid(alpha=0.25)

    ax_rew.plot(frame_idx, reward_arr, color="#2ca02c", lw=1.4, label="reward")
    ax_rew.plot(frame_idx, r_task_arr, color="#1f77b4", lw=1.2, label="r_task")
    ax_rew.plot(frame_idx, r_reg_arr, color="#ff7f0e", lw=1.2, label="r_reg")
    trig_line = (trig_arr > 0).astype(np.float32)
    ax_rew.fill_between(frame_idx, 0.0, trig_line, color="#d62728", alpha=0.12, label="trigger")
    if len(human_involved_arr) == len(frame_idx):
        hi_line = np.asarray(human_involved_arr, dtype=np.float32)
        ax_rew.fill_between(frame_idx, 0.0, hi_line, color="#ff7f0e", alpha=0.10, label="human involved")
    ax_rew.set_title("Reward + Trigger")
    ax_rew.set_xlabel("frame")
    ax_rew.set_ylabel("value")
    ax_rew.legend(loc="upper right", fontsize=8)
    ax_rew.grid(alpha=0.25)

    if len(dec_frames) > 0:
        ax_act.plot(dec_frames, h_dec, color="#8c564b", lw=1.4, label="h")
        ax_act.plot(dec_frames, r_dec, color="#17becf", lw=1.4, label="r")
    ax_act.plot(frame_idx, angle_arr, color="#7f7f7f", lw=1.0, alpha=0.8, label="angle (deg)")
    ax_act.set_title("Action Parameters & Angle")
    ax_act.set_xlabel("frame")
    ax_act.set_ylabel("value")
    ax_act.legend(loc="upper right", fontsize=8)
    ax_act.grid(alpha=0.25)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _run_one(
    seed: int,
    out_dir: str,
    config: dict,
    net: SharedControlNet,
    device: torch.device,
    deterministic: bool,
    max_frames: Optional[int] = None,
):
    os.makedirs(out_dir, exist_ok=True)
    _set_seed(seed)

    cfg = copy.deepcopy(config)
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    env = SharedEnv(cfg)
    state_map, state_vec = env.reset()
    decision_interval = max(1, int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))))
    # Keep rollout termination aligned with training episode semantics by default:
    # rely on env.step(done) only. Optional max_frames remains as debug truncation.
    rollout_max_frames = None if max_frames is None else int(max_frames)

    robot_traj = [env.robot_pos.copy()]
    human_traj = [env.human_history[-1].copy()] if len(env.human_history) > 0 else [env.robot_pos.copy()]
    replan_pts = []
    invalid_pts = []
    replan_paths = []
    candidate_replan_paths = []
    cones = []

    frames = []
    rewards = []
    meds = []
    aligns = []
    r_tasks = []
    r_regs = []
    triggers = []
    invalids = []
    triggers_decision = []
    invalids_decision = []
    angles = []
    human_involved_flags = []
    intervention_future_errs = []
    intervention_lateral_errs = []
    intervention_dir_errs = []
    h_decisions = []
    r_decisions = []
    decision_frames = []

    done = False
    frame = 0
    while (not done) and ((rollout_max_frames is None) or (frame < rollout_max_frames)):
        a_d, a_c = _policy_action(net, state_map, state_vec, device, deterministic=deterministic)
        h, rr = float(a_c[0]), float(a_c[1])
        decision_frames.append(frame)
        h_decisions.append(h)
        r_decisions.append(rr)

        intention = None
        cand_path = None
        can_now = len(env.intervention_buffer) >= env.H_h
        if can_now:
            intention = get_intention_domain(env.intervention_buffer, h, rr)
            if intention is not None:
                # Keep visualization-only candidate planning from perturbing
                # environment RNG state used by actual replanning.
                _np_state = np.random.get_state()
                cand_path = replan_path(
                    env.inflated_map,
                    env.robot_pos.copy(),
                    env.goal_pos.copy(),
                    intention,
                    env.res,
                    sample_count=int(getattr(env, "replan_sample_count", 25)),
                    max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 6)),
                    astar_max_iter=int(getattr(env, "replan_astar_max_iter", 6000)),
                )
                np.random.set_state(_np_state)
                if cand_path is not None and len(cand_path) > 1:
                    candidate_replan_paths.append(np.asarray(cand_path, dtype=np.float32).copy())

        for inner_t in range(decision_interval):
            if (rollout_max_frames is not None) and (frame >= rollout_max_frames):
                break
            pre_pos = env.robot_pos.copy()
            pre_hist = np.asarray(env.intervention_buffer, dtype=np.float32)
            if len(pre_hist) >= 2:
                hist_tangent = pre_hist[-1] - pre_hist[-2]
                nrm = float(np.linalg.norm(hist_tangent))
                if nrm > 1e-6:
                    hist_tangent = (hist_tangent / nrm).astype(np.float32)
                else:
                    hist_tangent = np.zeros((2,), dtype=np.float32)
            else:
                hist_tangent = np.zeros((2,), dtype=np.float32)

            step_action_d = int(a_d) if inner_t == 0 else 0
            nxt_map, nxt_vec, rew, done, info = env.step(step_action_d, h, rr)

            rp = env.robot_pos.copy()
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else rp.copy()
            robot_traj.append(rp)
            human_traj.append(hp)
            align = _nearest_traj_dist(rp, np.asarray(env.human_traj, dtype=np.float32))

            frames.append(frame)
            rewards.append(float(rew))
            meds.append(float(info.get("MED", 0.0)))
            aligns.append(float(align))
            r_tasks.append(float(info.get("r_task", 0.0)))
            r_regs.append(float(info.get("r_reg", 0.0)))
            triggers.append(int(info.get("triggered", 0)))
            invalids.append(int(info.get("invalid_trigger", 0)))
            angles.append(float(info.get("angle", 0.0)))
            human_involved_flags.append(int(info.get("human_involved", 0)))
            intervention_future_errs.append(float(info.get("intervention_future_err", 0.0)))
            intervention_lateral_errs.append(float(info.get("intervention_lateral_err", 0.0)))
            intervention_dir_errs.append(float(info.get("intervention_dir_err_deg", 0.0)))

            if inner_t == 0:
                triggers_decision.append(int(info.get("triggered", 0)))
                invalids_decision.append(int(info.get("invalid_trigger", 0)))
                if intention is not None:
                    cones.append(
                        {
                            "frame": int(frame),
                            "apex": np.asarray(intention["apex"], dtype=np.float32),
                            "u": np.asarray(intention["u"], dtype=np.float32),
                            "v": np.asarray(intention["v"], dtype=np.float32),
                            "h": float(h),
                            "r": float(rr),
                            "tangent": hist_tangent,
                            "valid": int(cand_path is not None and len(cand_path) > 1),
                            "selected": int(a_d == 1),
                        }
                    )

            if inner_t == 0 and int(info.get("triggered", 0)) == 1:
                if int(info.get("invalid_trigger", 0)) == 1:
                    invalid_pts.append(pre_pos.copy())
                else:
                    replan_pts.append(pre_pos.copy())
                    if env.robot_path is not None and len(env.robot_path) > 1:
                        replan_paths.append(np.asarray(env.robot_path, dtype=np.float32).copy())

            state_map, state_vec = nxt_map, nxt_vec
            frame += 1
            if done:
                break

    robot_arr = np.asarray(robot_traj, dtype=np.float32)
    human_arr = np.asarray(human_traj, dtype=np.float32)
    frame_arr = np.asarray(frames, dtype=np.int32)
    reward_arr = np.asarray(rewards, dtype=np.float32)
    med_arr = np.asarray(meds, dtype=np.float32)
    align_arr = np.asarray(aligns, dtype=np.float32)
    r_task_arr = np.asarray(r_tasks, dtype=np.float32)
    r_reg_arr = np.asarray(r_regs, dtype=np.float32)
    trig_arr = np.asarray(triggers, dtype=np.int32)
    inv_arr = np.asarray(invalids, dtype=np.int32)
    trig_dec_arr = np.asarray(triggers_decision, dtype=np.int32)
    inv_dec_arr = np.asarray(invalids_decision, dtype=np.int32)
    angle_arr = np.asarray(angles, dtype=np.float32)
    human_involved_arr = np.asarray(human_involved_flags, dtype=np.int32)
    intervention_future_err_arr = np.asarray(intervention_future_errs, dtype=np.float32)
    intervention_lateral_err_arr = np.asarray(intervention_lateral_errs, dtype=np.float32)
    intervention_dir_err_arr = np.asarray(intervention_dir_errs, dtype=np.float32)
    h_dec = np.asarray(h_decisions, dtype=np.float32)
    r_dec = np.asarray(r_decisions, dtype=np.float32)
    dec_frames = np.asarray(decision_frames, dtype=np.int32)
    replan_arr = np.asarray(replan_pts, dtype=np.float32) if len(replan_pts) else np.zeros((0, 2), dtype=np.float32)
    invalid_arr = np.asarray(invalid_pts, dtype=np.float32) if len(invalid_pts) else np.zeros((0, 2), dtype=np.float32)
    if len(replan_paths) > 0:
        max_replan_len = int(max(len(p) for p in replan_paths))
        replan_path_stack = np.asarray(
            [
                np.pad(
                    np.asarray(p, dtype=np.float32),
                    ((0, max(0, max_replan_len - len(p))), (0, 0)),
                    mode="constant",
                    constant_values=np.nan,
                )
                for p in replan_paths
            ],
            dtype=np.float32,
        )
        replan_path_len = np.asarray([len(p) for p in replan_paths], dtype=np.int32)
    else:
        replan_path_stack = np.zeros((0, 0, 2), dtype=np.float32)
        replan_path_len = np.zeros((0,), dtype=np.int32)

    if len(candidate_replan_paths) > 0:
        max_cand_len = int(max(len(p) for p in candidate_replan_paths))
        cand_replan_path_stack = np.asarray(
            [
                np.pad(
                    np.asarray(p, dtype=np.float32),
                    ((0, max(0, max_cand_len - len(p))), (0, 0)),
                    mode="constant",
                    constant_values=np.nan,
                )
                for p in candidate_replan_paths
            ],
            dtype=np.float32,
        )
        cand_replan_path_len = np.asarray([len(p) for p in candidate_replan_paths], dtype=np.int32)
    else:
        cand_replan_path_stack = np.zeros((0, 0, 2), dtype=np.float32)
        cand_replan_path_len = np.zeros((0,), dtype=np.int32)

    cone_apex = np.asarray([c["apex"] for c in cones], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    cone_u = np.asarray([c["u"] for c in cones], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    cone_v = np.asarray([c["v"] for c in cones], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    cone_h = np.asarray([c["h"] for c in cones], dtype=np.float32) if len(cones) else np.zeros((0,), dtype=np.float32)
    cone_r = np.asarray([c["r"] for c in cones], dtype=np.float32) if len(cones) else np.zeros((0,), dtype=np.float32)
    cone_tangent = np.asarray([c.get("tangent", np.zeros((2,), dtype=np.float32)) for c in cones], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    cone_valid = np.asarray([c["valid"] for c in cones], dtype=np.int32) if len(cones) else np.zeros((0,), dtype=np.int32)
    cone_frame = np.asarray([c["frame"] for c in cones], dtype=np.int32) if len(cones) else np.zeros((0,), dtype=np.int32)

    def _pair_l2(a: np.ndarray, b: np.ndarray):
        if len(a) == 0 or len(b) == 0:
            return 0.0, 0.0
        n = min(len(a), len(b))
        d = np.linalg.norm(a[:n] - b[:n], axis=1)
        return float(np.mean(d)), float(np.max(d))

    cone_valid_apex = np.asarray([c["apex"] for c in cones if int(c.get("valid", 1)) == 1], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    cone_invalid_apex = np.asarray([c["apex"] for c in cones if int(c.get("valid", 1)) == 0], dtype=np.float32) if len(cones) else np.zeros((0, 2), dtype=np.float32)
    apex_replan_l2_mean, apex_replan_l2_max = _pair_l2(cone_valid_apex, replan_arr)
    apex_invalid_l2_mean, apex_invalid_l2_max = _pair_l2(cone_invalid_apex, invalid_arr)

    arrays_npz = os.path.join(out_dir, "arrays.npz")
    np.savez_compressed(
        arrays_npz,
        map=env.map.astype(np.uint8),
        inflated_map=env.inflated_map.astype(np.uint8),
        start_world=np.asarray(env.start_pos_template, dtype=np.float32),
        goal_world=np.asarray(env.goal_pos_template, dtype=np.float32),
        human_traj=np.asarray(env.human_traj, dtype=np.float32),
        robot_traj=robot_arr,
        human_ref_traj=human_arr,
        frame_idx=frame_arr,
        reward=reward_arr,
        med=med_arr,
        align_err=align_arr,
        r_task=r_task_arr,
        r_reg=r_reg_arr,
        angle=angle_arr,
        human_involved=human_involved_arr,
        intervention_future_err=intervention_future_err_arr,
        intervention_lateral_err=intervention_lateral_err_arr,
        intervention_dir_err_deg=intervention_dir_err_arr,
        triggered=trig_arr,
        invalid_trigger=inv_arr,
        decision_frames=dec_frames,
        h_decision=h_dec,
        r_decision=r_dec,
        replan_points=replan_arr,
        invalid_replan_points=invalid_arr,
        replan_path_stack=replan_path_stack,
        replan_path_len=replan_path_len,
        candidate_replan_path_stack=cand_replan_path_stack,
        candidate_replan_path_len=cand_replan_path_len,
        intention_apex=cone_apex,
        intention_u=cone_u,
        intention_v=cone_v,
        intention_h=cone_h,
        intention_r=cone_r,
        intention_tangent=cone_tangent,
        intention_valid=cone_valid,
        intention_frame=cone_frame,
        apex_replan_l2_mean=np.asarray([apex_replan_l2_mean], dtype=np.float32),
        apex_replan_l2_max=np.asarray([apex_replan_l2_max], dtype=np.float32),
    )

    frame_csv = os.path.join(out_dir, "frame_log.csv")
    with open(frame_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "frame",
                "reward",
                "MED",
                "align_err",
                "r_task",
                "r_reg",
                "angle",
                "triggered",
                "invalid_trigger",
                "human_involved",
                "intervention_future_err",
                "intervention_lateral_err",
                "intervention_dir_err_deg",
                "robot_x",
                "robot_y",
                "human_x",
                "human_y",
            ]
        )
        for i in range(len(frame_arr)):
            w.writerow(
                [
                    int(frame_arr[i]),
                    float(reward_arr[i]),
                    float(med_arr[i]),
                    float(align_arr[i]),
                    float(r_task_arr[i]),
                    float(r_reg_arr[i]),
                    float(angle_arr[i]),
                    int(trig_arr[i]),
                    int(inv_arr[i]),
                    int(human_involved_arr[i] if i < len(human_involved_arr) else 0),
                    float(intervention_future_err_arr[i] if i < len(intervention_future_err_arr) else 0.0),
                    float(intervention_lateral_err_arr[i] if i < len(intervention_lateral_err_arr) else 0.0),
                    float(intervention_dir_err_arr[i] if i < len(intervention_dir_err_arr) else 0.0),
                    float(robot_arr[i + 1, 0] if (i + 1) < len(robot_arr) else robot_arr[-1, 0]),
                    float(robot_arr[i + 1, 1] if (i + 1) < len(robot_arr) else robot_arr[-1, 1]),
                    float(human_arr[i + 1, 0] if (i + 1) < len(human_arr) else human_arr[-1, 0]),
                    float(human_arr[i + 1, 1] if (i + 1) < len(human_arr) else human_arr[-1, 1]),
                ]
            )

    report_png = os.path.join(out_dir, "report.png")
    _plot_report(
        report_png,
        env,
        robot_arr,
        np.asarray(env.human_traj, dtype=np.float32),
        frame_arr,
        reward_arr,
        med_arr,
        align_arr,
        r_task_arr,
        r_reg_arr,
        trig_arr,
        angle_arr,
        h_dec,
        r_dec,
        dec_frames,
        human_involved_arr,
        replan_arr,
        invalid_arr,
        replan_paths,
        candidate_replan_paths,
        cones,
    )

    return {
        "seed": int(seed),
        "frames": int(len(frame_arr)),
        "done": int(done),
        "mean_reward": float(np.mean(reward_arr)) if len(reward_arr) > 0 else 0.0,
        "mean_med": float(np.mean(med_arr)) if len(med_arr) > 0 else 0.0,
        "mean_align_err": float(np.mean(align_arr)) if len(align_arr) > 0 else 0.0,
        # Keep trigger-rate definition consistent with training logs:
        # decision-level mean(triggered), where triggered=1 iff action_exec==1
        # after can_replan gating at inner_t==0.
        "trigger_rate": float(np.mean(trig_dec_arr)) if len(trig_dec_arr) > 0 else 0.0,
        "invalid_trigger_rate": float(np.mean(inv_dec_arr)) if len(inv_dec_arr) > 0 else 0.0,
        "trigger_rate_env_step": float(np.mean(trig_arr)) if len(trig_arr) > 0 else 0.0,
        "invalid_trigger_rate_env_step": float(np.mean(inv_arr)) if len(inv_arr) > 0 else 0.0,
        "decision_count": int(len(trig_dec_arr)),
        "human_involved_rate": float(np.mean(human_involved_arr)) if len(human_involved_arr) > 0 else 0.0,
        "mean_intervention_future_err": float(np.mean(intervention_future_err_arr)) if len(intervention_future_err_arr) > 0 else 0.0,
        "mean_intervention_lateral_err": float(np.mean(intervention_lateral_err_arr)) if len(intervention_lateral_err_arr) > 0 else 0.0,
        "mean_intervention_dir_err_deg": float(np.mean(intervention_dir_err_arr)) if len(intervention_dir_err_arr) > 0 else 0.0,
        "apex_replan_l2_mean": float(apex_replan_l2_mean),
        "apex_replan_l2_max": float(apex_replan_l2_max),
        "apex_invalid_l2_mean": float(apex_invalid_l2_mean),
        "apex_invalid_l2_max": float(apex_invalid_l2_max),
        "arrays_npz": arrays_npz,
        "report_png": report_png,
        "frame_log_csv": frame_csv,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run trained policy on 5 maps and export arrays/report.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "policy_rollout_batch_5"),
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20260410, 20260411, 20260412, 20260413, 20260414],
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--max-step", type=int, default=None)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional rollout truncation cap for debugging. Default follows env.step(done) exactly.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stochastic",
        dest="eval_mode",
        action="store_const",
        const="stochastic",
        help="Sample actions from policy distributions (default).",
    )
    mode.add_argument(
        "--deterministic",
        dest="eval_mode",
        action="store_const",
        const="deterministic",
        help="Use argmax policy for discrete action and mean continuous action.",
    )
    parser.set_defaults(eval_mode="stochastic")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ckpt = _find_checkpoint(args.checkpoint, args.max_step)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, step = _load_policy(config, ckpt, device)
    print(f"policy checkpoint: {ckpt} (step={step})")
    print(f"device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    summary_rows = []
    deterministic_eval = bool(args.eval_mode == "deterministic")
    mode_str = "deterministic" if deterministic_eval else "stochastic"
    print(f"eval_mode: {mode_str}")
    gate_cfg = config.get("env", {})
    print(
        "Gate config(rollout) | "
        f"proxy={bool(gate_cfg.get('human_intervention_proxy_enabled', True))} | "
        f"future_w={int(gate_cfg.get('human_intervention_future_window', 24))} | "
        f"local_w={int(gate_cfg.get('human_intervention_local_window', 8))} | "
        f"future_on/off={float(gate_cfg.get('human_intervention_future_err_on', 0.0)):.3f}/"
        f"{float(gate_cfg.get('human_intervention_future_err_off', 0.0)):.3f} | "
        f"lateral_on/off={float(gate_cfg.get('human_intervention_lateral_on', 0.0)):.3f}/"
        f"{float(gate_cfg.get('human_intervention_lateral_off', 0.0)):.3f} | "
        f"angle_on/off={float(gate_cfg.get('human_intervention_angle_on_deg', 0.0)):.1f}/"
        f"{float(gate_cfg.get('human_intervention_angle_off_deg', 0.0)):.1f} | "
        f"on/off_steps={int(gate_cfg.get('human_intervention_on_steps', 0))}/"
        f"{int(gate_cfg.get('human_intervention_off_steps', 0))}"
    )

    for seed in args.seeds:
        out_dir = os.path.join(args.output_dir, f"map_seed_{int(seed)}")
        row = _run_one(
            int(seed),
            out_dir,
            config,
            net,
            device,
            deterministic=deterministic_eval,
            max_frames=args.max_frames,
        )
        summary_rows.append(row)
        print(
            f"[seed {seed}] frames={row['frames']} "
            f"reward={row['mean_reward']:.3f} med={row['mean_med']:.3f} "
            f"align={row['mean_align_err']:.3f} trig={row['trigger_rate']:.3f}"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"summary: {summary_csv}")


if __name__ == "__main__":
    main()
