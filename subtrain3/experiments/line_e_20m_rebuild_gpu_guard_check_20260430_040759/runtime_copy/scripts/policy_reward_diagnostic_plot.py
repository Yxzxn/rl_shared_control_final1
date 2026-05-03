import argparse
import copy
import glob
import os
import random
import sys
from typing import Optional, Tuple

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


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _find_checkpoint(explicit: Optional[str]) -> str:
    if explicit:
        p = os.path.abspath(explicit)
        if not os.path.exists(p):
            raise FileNotFoundError(f"checkpoint not found: {p}")
        return p
    cands = glob.glob(os.path.join(ROOT, "checkpoints", "model_step_*.pth"))
    if not cands:
        raise FileNotFoundError("no checkpoints found")
    parsed = []
    for p in cands:
        try:
            step = int(os.path.basename(p).split("_step_")[-1].split(".pth")[0])
        except Exception:
            continue
        parsed.append((os.path.getmtime(p), step, p))
    parsed.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return parsed[0][2]


def _load_policy(config: dict, checkpoint: str, device: torch.device):
    net = SharedControlNet(history_len=config["env"]["H_h"], plan_len=config["env"]["H_r"]).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    return net


def _policy_action(net, state_map, state_vec, device, stochastic=True) -> Tuple[int, float, float]:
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


def _rollout_once(config, net, device, seed, max_frames, stochastic):
    cfg = copy.deepcopy(config)
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    env = SharedEnv(cfg)
    rollout_max_frames = int(env.max_episode_steps if max_frames is None else max_frames)
    _set_seed(int(seed))
    state_map, state_vec = env.reset()
    decision_interval = max(1, int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))))
    w1 = float(cfg["reward"].get("w1", 1.0))
    w2 = float(cfg["reward"].get("w2", 1.0))

    robot = [env.robot_pos.copy()]
    human = [env.human_history[-1].copy()] if len(env.human_history) > 0 else [env.robot_pos.copy()]
    replan_points = []
    dec_idx = []
    r_task = []
    r_reg = []
    r_term = []
    r_total = []
    trig = []
    inv = []
    done = False
    frame = 0
    dstep = 0

    while (not done) and (frame < rollout_max_frames):
        a_d, h, r = _policy_action(net, state_map, state_vec, device, stochastic=stochastic)
        first_info = None
        term_event = 0.0
        term_goal = 0.0
        term_invalid = 0.0

        for inner_t in range(decision_interval):
            if frame >= rollout_max_frames:
                break
            step_action_d = int(a_d) if inner_t == 0 else 0
            next_map, next_vec, _, done, info = env.step(step_action_d, h, r)
            if inner_t == 0:
                first_info = dict(info)
                if int(info.get("triggered", 0)) == 1:
                    replan_points.append(env.robot_pos.copy())
            cur_term = float(info.get("r_term", 0.0))
            if abs(cur_term) > 1e-9:
                term_event = cur_term
            term_goal = max(term_goal, float(info.get("term_goal", 1.0 if cur_term > 0.5 else 0.0)))
            term_invalid = max(term_invalid, float(info.get("term_invalid", 1.0 if cur_term < -0.5 else 0.0)))
            state_map, state_vec = next_map, next_vec
            robot.append(env.robot_pos.copy())
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else env.robot_pos.copy()
            human.append(hp)
            frame += 1
            if done:
                break

        if first_info is None:
            break
        rt = float(first_info.get("r_task", 0.0))
        rr = float(first_info.get("r_reg", 0.0))
        rtm = float(term_event if abs(term_event) > 1e-9 else first_info.get("r_term", 0.0))
        rsum = (w1 * rt) + (w2 * rtm) + rr
        dec_idx.append(int(dstep))
        r_task.append(rt)
        r_reg.append(rr)
        r_term.append(rtm)
        r_total.append(float(rsum))
        trig.append(int(first_info.get("triggered", 0)))
        inv.append(int(first_info.get("invalid_trigger", 0)))
        dstep += 1

    return {
        "env": env,
        "robot": np.asarray(robot, dtype=np.float32),
        "human_ref": np.asarray(env.human_traj, dtype=np.float32),
        "replan_points": np.asarray(replan_points, dtype=np.float32) if replan_points else np.zeros((0, 2), dtype=np.float32),
        "dec_idx": np.asarray(dec_idx, dtype=np.int32),
        "r_task": np.asarray(r_task, dtype=np.float32),
        "r_reg": np.asarray(r_reg, dtype=np.float32),
        "r_term": np.asarray(r_term, dtype=np.float32),
        "r_total": np.asarray(r_total, dtype=np.float32),
        "triggered": np.asarray(trig, dtype=np.int32),
        "invalid_trigger": np.asarray(inv, dtype=np.int32),
    }


def _plot(out_png: str, pack: dict, seed: int, ckpt_step: int):
    env = pack["env"]
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    ax_map, ax_rew = axs

    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax_map.imshow(env.map.T, origin="lower", extent=extent, cmap="gray_r")
    if len(pack["human_ref"]) > 0:
        ax_map.plot(pack["human_ref"][:, 0], pack["human_ref"][:, 1], color="#1f77b4", lw=1.5, label="human traj")
    if len(pack["robot"]) > 0:
        ax_map.plot(pack["robot"][:, 0], pack["robot"][:, 1], color="#2ca02c", lw=1.5, label="robot traj")
    if len(pack["replan_points"]) > 0:
        ax_map.scatter(pack["replan_points"][:, 0], pack["replan_points"][:, 1], c="#d62728", s=18, label="replan pos")
    ax_map.scatter([env.start_pos_template[0]], [env.start_pos_template[1]], c="green", s=40, label="start")
    ax_map.scatter([env.goal_pos_template[0]], [env.goal_pos_template[1]], c="red", s=40, label="goal")
    ax_map.set_xlim(extent[0], extent[1])
    ax_map.set_ylim(extent[2], extent[3])
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_title("2D Map Overlay")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.legend(loc="upper right", fontsize=8)

    x = pack["dec_idx"]
    ax_rew.plot(x, pack["r_task"], color="#1f77b4", lw=1.2, label="r_task")
    ax_rew.plot(x, pack["r_reg"], color="#ff7f0e", lw=1.2, label="r_reg")
    ax_rew.plot(x, pack["r_term"], color="#9467bd", lw=1.2, label="r_term")
    ax_rew.plot(x, pack["r_total"], color="#2ca02c", lw=1.6, label="R_total")
    if len(x) > 0:
        ax_rew.scatter(x[pack["triggered"] > 0], pack["r_total"][pack["triggered"] > 0], c="#d62728", s=12, alpha=0.7, label="triggered")
    ax_rew.grid(alpha=0.25)
    ax_rew.set_title("Decision-Scale Reward Components")
    ax_rew.set_xlabel("decision step")
    ax_rew.set_ylabel("value")
    ax_rew.legend(loc="best", fontsize=8)

    fig.suptitle(f"ckpt={ckpt_step} | seed={seed} | control_step={env.control_step_m:.3f}m", fontsize=11)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Policy diagnostic plot with decision-scale rewards.")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--seed", type=int, default=20260411)
    p.add_argument("--try-seeds", type=int, nargs="*", default=[20260411, 20260412, 20260413, 20260414, 20260415])
    p.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Rollout frame cap. Default uses training episode cap (env.max_episode_steps).",
    )
    mode = p.add_mutually_exclusive_group()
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
    p.set_defaults(eval_mode="stochastic")
    p.add_argument("--output-dir", type=str, default=os.path.join(ROOT, "diagnostics", "reward_diagnostic"))
    return p.parse_args()


def main():
    args = parse_args()
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    ckpt = _find_checkpoint(args.checkpoint)
    try:
        ckpt_step = int(os.path.basename(ckpt).split("_step_")[-1].split(".pth")[0])
    except Exception:
        ckpt_step = -1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_policy(config, ckpt, device)
    stochastic_eval = bool(args.eval_mode == "stochastic")

    os.makedirs(args.output_dir, exist_ok=True)
    seeds = [int(args.seed)] + [int(s) for s in args.try_seeds if int(s) != int(args.seed)]
    best = None
    best_score = -1
    for sd in seeds:
        pack = _rollout_once(config, net, device, sd, args.max_frames, stochastic_eval)
        score = int(np.sum(pack["triggered"]))
        if score > best_score:
            best_score = score
            best = (sd, pack)
        if score > 0:
            best = (sd, pack)
            break

    seed_used, pack = best
    out_png = os.path.join(args.output_dir, "diagnostic_plot.png")
    out_npz = os.path.join(args.output_dir, "arrays.npz")
    out_csv = os.path.join(args.output_dir, "decision_rewards.csv")
    _plot(out_png, pack, seed_used, ckpt_step)
    np.savez_compressed(
        out_npz,
        checkpoint=np.asarray([ckpt_step], dtype=np.int64),
        seed=np.asarray([seed_used], dtype=np.int64),
        dec_idx=pack["dec_idx"],
        r_task=pack["r_task"],
        r_reg=pack["r_reg"],
        r_term=pack["r_term"],
        r_total=pack["r_total"],
        triggered=pack["triggered"],
        invalid_trigger=pack["invalid_trigger"],
        robot_traj=pack["robot"],
        human_traj=pack["human_ref"],
        replan_points=pack["replan_points"],
    )
    with open(out_csv, "w", encoding="utf-8") as f:
        f.write("decision,r_task,r_reg,r_term,r_total,triggered,invalid_trigger\n")
        for i in range(len(pack["dec_idx"])):
            f.write(
                f"{int(pack['dec_idx'][i])},"
                f"{float(pack['r_task'][i]):.6f},"
                f"{float(pack['r_reg'][i]):.6f},"
                f"{float(pack['r_term'][i]):.6f},"
                f"{float(pack['r_total'][i]):.6f},"
                f"{int(pack['triggered'][i])},"
                f"{int(pack['invalid_trigger'][i])}\n"
            )

    print(f"checkpoint: {ckpt}")
    print(f"seed_used: {seed_used}")
    print(f"device: {device}")
    print(f"eval_mode: {args.eval_mode}")
    print(f"control_step_m: {pack['env'].control_step_m:.3f}")
    print(f"trigger_count: {int(np.sum(pack['triggered']))}")
    print(f"png: {out_png}")
    print(f"csv: {out_csv}")
    print(f"npz: {out_npz}")


if __name__ == "__main__":
    main()
