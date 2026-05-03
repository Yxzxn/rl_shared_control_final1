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
from planner.replanning import (
    _astar_with_retry,
    _constrained_map_by_intention,
)
from planner.astar import world_to_grid


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_latest_checkpoint(explicit: Optional[str] = None) -> str:
    if explicit:
        ckpt = os.path.abspath(explicit)
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        return ckpt
    cands = glob.glob(os.path.join(ROOT, "checkpoints", "model_step_*.pth"))
    if not cands:
        raise FileNotFoundError("no checkpoints in ./checkpoints")
    parsed = []
    for p in cands:
        name = os.path.basename(p)
        try:
            step = int(name.split("_step_")[-1].split(".pth")[0])
        except Exception:
            continue
        parsed.append((step, p))
    if not parsed:
        raise FileNotFoundError("no parseable checkpoint steps found")
    parsed.sort(key=lambda x: x[0], reverse=True)
    return parsed[0][1]


def _load_policy(config: dict, checkpoint: str, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=config["env"]["H_h"], plan_len=config["env"]["H_r"]).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    return net


def _policy_action(
    net: SharedControlNet,
    state_map: np.ndarray,
    state_vec: np.ndarray,
    device: torch.device,
    stochastic: bool,
) -> Tuple[int, float, float]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        if stochastic:
            dist_d = torch.distributions.Categorical(logits=logits)
            dist_c = torch.distributions.Normal(mu_raw, std)
            a_d = int(dist_d.sample().item())
            z = dist_c.sample()
            a_c = (low + span * torch.sigmoid(z)).squeeze(0).cpu().numpy().astype(np.float32)
        else:
            a_d = int(torch.argmax(logits, dim=-1).item())
            a_c = (low + span * torch.sigmoid(mu_raw)).squeeze(0).cpu().numpy().astype(np.float32)
    h = float(np.clip(float(a_c[0]), 0.5, 5.0))
    r = float(np.clip(float(a_c[1]), 0.1, 3.5))
    return a_d, h, r


def _cone_vertices(apex: np.ndarray, u: np.ndarray, v: np.ndarray, h: float, r: float) -> np.ndarray:
    p0 = np.asarray(apex, dtype=np.float32)
    p1 = p0 + np.asarray(u, dtype=np.float32) * float(h) + np.asarray(v, dtype=np.float32) * float(r)
    p2 = p0 + np.asarray(u, dtype=np.float32) * float(h) - np.asarray(v, dtype=np.float32) * float(r)
    return np.vstack((p0, p1, p2)).astype(np.float32)


def _replan_with_debug(
    grid_map: np.ndarray,
    current_pos: np.ndarray,
    final_goal: np.ndarray,
    intention: Optional[Dict[str, np.ndarray]],
    resolution: float,
    sample_count: int,
    max_astar_candidates: int,
    astar_max_iter: int,
    enforce_first_segment_inside: bool = True,
):
    if intention is None:
        path = _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)
        return path, {"subgoal": None, "path1": None, "path2": path}

    intention_local = dict(intention)
    intention_local["apex"] = np.asarray(current_pos, dtype=np.float32)

    h = max(float(intention_local["h"]), 1e-3)
    r = max(float(intention_local["r"]), 1e-3)
    half_extent = (grid_map.shape[0] * resolution) / 2.0
    cone_tol = max(1e-3, float(resolution))

    dense_n = int(max(sample_count, np.ceil((2.0 * r) / max(resolution, 1e-6)) + 1))
    ts = np.linspace(-r, r, max(3, dense_n), dtype=np.float32)

    apex = np.asarray(intention_local["apex"], dtype=np.float32)
    u_vec = np.asarray(intention_local["u"], dtype=np.float32)
    v_vec = np.asarray(intention_local["v"], dtype=np.float32)
    base_center = apex + (h * u_vec)
    pts = base_center[None, :] + ts[:, None] * v_vec[None, :]
    idx = np.rint((pts + half_extent) / resolution).astype(np.int32)
    valid = (
        (idx[:, 0] >= 0)
        & (idx[:, 0] < grid_map.shape[0])
        & (idx[:, 1] >= 0)
        & (idx[:, 1] < grid_map.shape[1])
    )
    if not np.any(valid):
        return None, {"subgoal": None, "path1": None, "path2": None}
    idx_v = idx[valid]
    pts_v = pts[valid]
    free = grid_map[idx_v[:, 0], idx_v[:, 1]] == 0
    if not np.any(free):
        return None, {"subgoal": None, "path1": None, "path2": None}
    idx_f = idx_v[free]
    pts_f = pts_v[free].astype(np.float32, copy=False)

    flat = (idx_f[:, 0] * grid_map.shape[1]) + idx_f[:, 1]
    _, first_idx = np.unique(flat, return_index=True)
    keep = np.sort(first_idx)
    candidates = pts_f[keep]
    if len(candidates) <= 0:
        return None, {"subgoal": None, "path1": None, "path2": None}

    d2 = np.sum((candidates - np.asarray(final_goal, dtype=np.float32)[None, :]) ** 2, axis=1)
    order_full = np.argsort(d2)
    if max_astar_candidates is not None and int(max_astar_candidates) > 0:
        order = order_full[: int(max_astar_candidates)]
    else:
        order = order_full

    constrained_base = None
    if enforce_first_segment_inside:
        constrained_base = _constrained_map_by_intention(
            grid_map,
            intention_local,
            resolution,
            margin=cone_tol,
        )
        constrained_base = np.array(constrained_base, copy=False)

    grid_size = int(grid_map.shape[0])
    sidx = tuple(world_to_grid(current_pos, resolution, grid_size))
    tried = []

    def _try(order_idx):
        for k in order_idx:
            subgoal = np.asarray(candidates[int(k)], dtype=np.float32)
            first_map = grid_map
            if enforce_first_segment_inside:
                first_map = np.array(constrained_base, copy=True)
                gidx = tuple(world_to_grid(subgoal, resolution, grid_size))
                first_map[sidx] = 0
                first_map[gidx] = 0
            path1 = _astar_with_retry(first_map, current_pos, subgoal, resolution, astar_max_iter)
            path2 = None
            if path1 is not None and len(path1) > 0:
                path2 = _astar_with_retry(grid_map, subgoal, final_goal, resolution, astar_max_iter)
            tried.append(
                {
                    "subgoal": subgoal.copy(),
                    "path1_ok": int(path1 is not None and len(path1) > 0),
                    "path2_ok": int(path2 is not None and len(path2) > 0),
                }
            )
            if path1 is None or len(path1) == 0:
                continue
            if path2 is None or len(path2) == 0:
                continue
            best_path = np.vstack((path1, path2[1:]))
            if len(best_path) > 240:
                best_path = best_path[::2]
            return best_path, subgoal, path1, path2
        return None, None, None, None

    best_path, chosen_subgoal, path1, path2 = _try(order.tolist())
    if best_path is None and len(order) < len(order_full):
        used = set(int(k) for k in order.tolist())
        rem = [int(k) for k in order_full.tolist() if int(k) not in used]
        best_path, chosen_subgoal, path1, path2 = _try(rem)

    return best_path, {
        "subgoal": chosen_subgoal,
        "path1": path1,
        "path2": path2,
        "tried": tried,
    }


def _plot(
    out_png: str,
    env: SharedEnv,
    robot_traj: np.ndarray,
    human_traj: np.ndarray,
    events: List[Dict],
    checkpoint_step: int,
    seed: int,
):
    fig, ax = plt.subplots(1, 1, figsize=(10, 10), constrained_layout=True)
    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax.imshow(env.map.T, origin="lower", extent=extent, cmap="gray_r")
    if len(human_traj) > 0:
        ax.plot(human_traj[:, 0], human_traj[:, 1], color="#1f77b4", lw=1.8, label="human traj")
    if len(robot_traj) > 0:
        ax.plot(robot_traj[:, 0], robot_traj[:, 1], color="#2ca02c", lw=1.8, label="robot traj")

    for i, ev in enumerate(events):
        tr = np.asarray(ev["trigger_pos"], dtype=np.float32)
        valid = int(ev.get("invalid_trigger", 1) == 0)
        col_cone = "#2ca02c" if valid else "#ffbf00"
        ax.scatter([tr[0]], [tr[1]], c=col_cone, s=26, marker="o", alpha=0.95, label="trigger pos" if i == 0 else None)

        if ev.get("intention") is not None:
            inten = ev["intention"]
            tri = _cone_vertices(
                np.asarray(inten["apex"], dtype=np.float32),
                np.asarray(inten["u"], dtype=np.float32),
                np.asarray(inten["v"], dtype=np.float32),
                float(inten["h"]),
                float(inten["r"]),
            )
            ax.fill(tri[:, 0], tri[:, 1], color=col_cone, alpha=0.09, linewidth=0)
            ax.plot([tri[0, 0], tri[1, 0]], [tri[0, 1], tri[1, 1]], color=col_cone, alpha=0.35, lw=0.8)
            ax.plot([tri[0, 0], tri[2, 0]], [tri[0, 1], tri[2, 1]], color=col_cone, alpha=0.35, lw=0.8)

        sg = ev.get("subgoal", None)
        if sg is not None:
            sg = np.asarray(sg, dtype=np.float32)
            ax.scatter(
                [sg[0]],
                [sg[1]],
                c="#d62728",
                s=24,
                marker="x",
                label="subgoal" if i == 0 else None,
            )

        rp = ev.get("replan_path", None)
        if rp is not None and len(rp) > 0:
            rp = np.asarray(rp, dtype=np.float32)
            ax.plot(
                rp[:, 0],
                rp[:, 1],
                color="#d62728",
                lw=1.2,
                alpha=0.9,
                label="replan path" if i == 0 else None,
            )

    ax.scatter([env.start_pos_template[0]], [env.start_pos_template[1]], c="green", s=45, label="start")
    ax.scatter([env.goal_pos_template[0]], [env.goal_pos_template[1]], c="red", s=45, label="goal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"Replan Trace | ckpt={checkpoint_step} | seed={seed} | "
        f"control_step={env.control_step_m:.3f}m | res={env.res:.3f}m"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def _run_once(
    config: dict,
    net: SharedControlNet,
    device: torch.device,
    seed: int,
    max_frames: Optional[int],
    stochastic: bool,
):
    cfg = copy.deepcopy(config)
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    env = SharedEnv(cfg)
    _set_seed(seed)
    state_map, state_vec = env.reset()
    decision_interval = max(1, int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))))

    rollout_max_frames = int(env.max_episode_steps if max_frames is None else max_frames)

    robot_traj = [env.robot_pos.copy()]
    human_traj = [env.human_history[-1].copy()] if len(env.human_history) > 0 else [env.robot_pos.copy()]
    events = []
    frame = 0
    done = False
    while (not done) and (frame < rollout_max_frames):
        a_d, h, r = _policy_action(net, state_map, state_vec, device, stochastic=stochastic)
        can_replan = int(len(env.intervention_buffer) >= env.H_h)

        event = None
        if int(a_d) == 1 and int(can_replan) == 1:
            intention = get_intention_domain(env.intervention_buffer, h, r)
            rp, dbg = _replan_with_debug(
                env.inflated_map,
                env.robot_pos.copy(),
                env.goal_pos.copy(),
                intention,
                env.res,
                sample_count=env.replan_sample_count,
                max_astar_candidates=env.replan_max_astar_candidates,
                astar_max_iter=env.replan_astar_max_iter,
                enforce_first_segment_inside=env.enforce_first_segment_inside,
            )
            event = {
                "frame": int(frame),
                "trigger_pos": env.robot_pos.copy(),
                "h": float(h),
                "r": float(r),
                "can_replan": int(can_replan),
                "intention": None
                if intention is None
                else {
                    "apex": np.asarray(intention["apex"], dtype=np.float32),
                    "u": np.asarray(intention["u"], dtype=np.float32),
                    "v": np.asarray(intention["v"], dtype=np.float32),
                    "h": float(intention["h"]),
                    "r": float(intention["r"]),
                },
                "subgoal": None if dbg.get("subgoal", None) is None else np.asarray(dbg["subgoal"], dtype=np.float32),
                "replan_path": None if rp is None else np.asarray(rp, dtype=np.float32),
                "invalid_trigger": 1,
            }

        for inner_t in range(decision_interval):
            if frame >= rollout_max_frames:
                break
            step_action_d = int(a_d) if inner_t == 0 else 0
            next_map, next_vec, _, done, info = env.step(step_action_d, h, r)
            if inner_t == 0 and event is not None:
                event["invalid_trigger"] = int(info.get("invalid_trigger", 0))
                event["triggered"] = int(info.get("triggered", 0))
                events.append(event)
            state_map, state_vec = next_map, next_vec
            robot_traj.append(env.robot_pos.copy())
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else env.robot_pos.copy()
            human_traj.append(hp)
            frame += 1
            if done:
                break

    return env, np.asarray(robot_traj, dtype=np.float32), np.asarray(human_traj, dtype=np.float32), events


def parse_args():
    parser = argparse.ArgumentParser(description="Plot replanning traces with latest checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=20260411)
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Rollout frame cap. Default uses training episode cap (env.max_episode_steps).",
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
        help="Use argmax discrete action and mean continuous action.",
    )
    parser.set_defaults(eval_mode="stochastic")
    parser.add_argument("--try-seeds", type=int, nargs="*", default=[20260411, 20260412, 20260413, 20260414, 20260415])
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(ROOT, "diagnostics", "replan_trace_latest"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    ckpt = _find_latest_checkpoint(args.checkpoint)
    try:
        ckpt_step = int(os.path.basename(ckpt).split("_step_")[-1].split(".pth")[0])
    except Exception:
        ckpt_step = -1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_policy(config, ckpt, device)
    stochastic_eval = bool(args.eval_mode == "stochastic")

    os.makedirs(args.output_dir, exist_ok=True)
    chosen = None
    seeds = [int(args.seed)] + [int(s) for s in args.try_seeds if int(s) != int(args.seed)]
    best = None
    best_score = -1
    for sd in seeds:
        env, robot, human, events = _run_once(
            config,
            net,
            device,
            seed=int(sd),
            max_frames=args.max_frames,
            stochastic=stochastic_eval,
        )
        trig_cnt = sum(int(e.get("triggered", 0)) for e in events)
        valid_cnt = sum(int(e.get("triggered", 0) == 1 and e.get("invalid_trigger", 1) == 0) for e in events)
        score = valid_cnt * 1000 + trig_cnt
        if score > best_score:
            best_score = score
            best = (sd, env, robot, human, events)
        if valid_cnt > 0:
            chosen = (sd, env, robot, human, events)
            break

    if chosen is None:
        chosen = best
    seed, env, robot, human, events = chosen

    out_png = os.path.join(args.output_dir, "replan_trace.png")
    out_csv = os.path.join(args.output_dir, "replan_events.csv")
    out_npz = os.path.join(args.output_dir, "arrays.npz")

    _plot(out_png, env, robot, np.asarray(env.human_traj, dtype=np.float32), events, ckpt_step, int(seed))

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "event_idx",
                "frame",
                "triggered",
                "invalid_trigger",
                "can_replan",
                "trigger_x",
                "trigger_y",
                "h",
                "r",
                "subgoal_x",
                "subgoal_y",
                "replan_path_len",
            ]
        )
        for i, e in enumerate(events):
            sg = e.get("subgoal", None)
            rp = e.get("replan_path", None)
            w.writerow(
                [
                    int(i),
                    int(e.get("frame", 0)),
                    int(e.get("triggered", 0)),
                    int(e.get("invalid_trigger", 0)),
                    int(e.get("can_replan", 0)),
                    float(e["trigger_pos"][0]),
                    float(e["trigger_pos"][1]),
                    float(e.get("h", 0.0)),
                    float(e.get("r", 0.0)),
                    float(sg[0]) if sg is not None else np.nan,
                    float(sg[1]) if sg is not None else np.nan,
                    int(len(rp)) if rp is not None else 0,
                ]
            )

    max_event_path = max((int(len(e["replan_path"])) if e.get("replan_path", None) is not None else 0) for e in events) if events else 0
    np.savez_compressed(
        out_npz,
        checkpoint=np.asarray([ckpt_step], dtype=np.int64),
        seed=np.asarray([int(seed)], dtype=np.int64),
        control_step_m=np.asarray([float(env.control_step_m)], dtype=np.float32),
        resolution=np.asarray([float(env.res)], dtype=np.float32),
        map=env.map.astype(np.uint8),
        inflated_map=env.inflated_map.astype(np.uint8),
        human_traj=np.asarray(env.human_traj, dtype=np.float32),
        robot_traj=robot.astype(np.float32),
        trigger_pos=np.asarray([e["trigger_pos"] for e in events], dtype=np.float32) if events else np.zeros((0, 2), dtype=np.float32),
        trigger_h=np.asarray([float(e.get("h", 0.0)) for e in events], dtype=np.float32) if events else np.zeros((0,), dtype=np.float32),
        trigger_r=np.asarray([float(e.get("r", 0.0)) for e in events], dtype=np.float32) if events else np.zeros((0,), dtype=np.float32),
        subgoal=np.asarray([e["subgoal"] if e.get("subgoal", None) is not None else np.array([np.nan, np.nan], dtype=np.float32) for e in events], dtype=np.float32) if events else np.zeros((0, 2), dtype=np.float32),
        invalid_trigger=np.asarray([int(e.get("invalid_trigger", 0)) for e in events], dtype=np.int32) if events else np.zeros((0,), dtype=np.int32),
        triggered=np.asarray([int(e.get("triggered", 0)) for e in events], dtype=np.int32) if events else np.zeros((0,), dtype=np.int32),
        replan_path_stack=np.asarray(
            [
                np.pad(
                    np.asarray(e["replan_path"], dtype=np.float32),
                    ((0, max(0, max_event_path - len(e["replan_path"]))), (0, 0)),
                    mode="constant",
                    constant_values=np.nan,
                )
                if e.get("replan_path", None) is not None
                else np.full((max_event_path, 2), np.nan, dtype=np.float32)
                for e in events
            ],
            dtype=np.float32,
        )
        if events and max_event_path > 0
        else np.zeros((0, 0, 2), dtype=np.float32),
    )

    trig_cnt = sum(int(e.get("triggered", 0)) for e in events)
    valid_cnt = sum(int(e.get("triggered", 0) == 1 and e.get("invalid_trigger", 1) == 0) for e in events)
    inv_cnt = sum(int(e.get("triggered", 0) == 1 and e.get("invalid_trigger", 0) == 1) for e in events)
    print(f"checkpoint: {ckpt}")
    print(f"device: {device}")
    print(f"eval_mode: {args.eval_mode}")
    print(f"seed_used: {seed}")
    print(
        f"events: total={len(events)}, triggered={trig_cnt}, valid={valid_cnt}, invalid={inv_cnt}, "
        f"control_step_m={env.control_step_m:.3f}, resolution={env.res:.3f}"
    )
    print(f"png: {out_png}")
    print(f"csv: {out_csv}")
    print(f"npz: {out_npz}")


if __name__ == "__main__":
    main()
