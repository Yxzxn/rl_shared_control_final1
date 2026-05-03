import argparse
import copy
import csv
import os
import random
import sys
from typing import Dict, List, Optional

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from planner.astar import astar_grid
from planner.replanning import replan_path


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def _run_one(
    seed: int,
    config: dict,
    out_dir: str,
    h: float,
    r: float,
    gate_on_intervention: bool,
    use_disk_map_bank: bool,
    disk_map_bank_dir: Optional[str],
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
    # Continually-triggered baseline: robot follows the continually replanned
    # path, while MED is evaluated against generated human trajectory.
    cfg["env"]["follow_human_traj_motion"] = False
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    env = SharedEnv(cfg)
    env.reset()
    decision_interval = max(
        1,
        int(round(cfg["env"]["T_decision"] / max(cfg["env"]["delta_t"], 1e-6))),
    )
    rollout_max_frames = None if max_frames is None else int(max_frames)

    meds: List[float] = []
    rewards: List[float] = []
    frame_log_rows = []
    replan_attempts = 0
    replan_success = 0
    gate_true_count = 0
    gate_eval_count = 0

    done = False
    frame = 0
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

        selected_path = None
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

        for inner_t in range(decision_interval):
            if (rollout_max_frames is not None) and (frame >= rollout_max_frames):
                break
            _, _, rew, done, info = env.step(0, h, r)
            med = float(info.get("MED", 0.0))
            meds.append(med)
            rewards.append(float(rew))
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
            frame += 1
            if done:
                break

    frame_csv = os.path.join(out_dir, "frame_log.csv")
    with open(frame_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_log_rows[0].keys()))
        w.writeheader()
        w.writerows(frame_log_rows)

    med_arr = np.asarray(meds, dtype=np.float32)
    rew_arr = np.asarray(rewards, dtype=np.float32)
    med_std = (
        float(np.std(med_arr, ddof=1))
        if len(med_arr) > 1
        else 0.0
    )
    return {
        "seed": int(seed),
        "frames": int(frame),
        "done": int(done),
        "mean_med": float(np.mean(med_arr)) if len(med_arr) > 0 else 0.0,
        "std_med": float(med_std),
        "mean_reward": float(np.mean(rew_arr)) if len(rew_arr) > 0 else 0.0,
        "replan_attempts": int(replan_attempts),
        "replan_successes": int(replan_success),
        "replan_success_rate": float(replan_success / max(1, replan_attempts)),
        "gate_true_rate": float(gate_true_count / max(1, gate_eval_count)),
        "frame_log_csv": frame_csv,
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
        default=True,
        help="Enable intervention gate before external replanning.",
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
    return p.parse_args()


def main():
    args = parse_args()
    with open(os.path.abspath(args.config), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    gate_on_intervention = bool(args.gate_on_intervention) and (not bool(args.no_gate_on_intervention))
    use_disk_map_bank = bool(args.use_disk_map_bank) and (not bool(args.no_use_disk_map_bank))

    os.makedirs(args.output_dir, exist_ok=True)
    mode = "gated_continual" if gate_on_intervention else "continual"
    bank_dir = (
        str(args.disk_map_bank_dir)
        if args.disk_map_bank_dir
        else str(cfg.get("env", {}).get("disk_map_bank_dir", ""))
    )
    print(
        f"mode={mode} | use_disk_map_bank={bool(use_disk_map_bank)} "
        f"| disk_map_bank_dir={bank_dir}"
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
            max_frames=args.max_frames,
        )
        rows.append(row)
        print(
            f"[seed {seed}] frames={row['frames']} "
            f"med={row['mean_med']:.3f}±{row['std_med']:.3f} "
            f"replan_success={row['replan_successes']}/{row['replan_attempts']} "
            f"gate_true={row['gate_true_rate']:.3f}"
        )

    summary_csv = os.path.join(args.output_dir, "summary.csv")
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    seed_mean_med = np.asarray([float(r["mean_med"]) for r in rows], dtype=np.float32)
    seed_std_med = np.asarray([float(r["std_med"]) for r in rows], dtype=np.float32)
    overall = {
        "seed_count": int(len(rows)),
        "mode": mode,
        "avg_med_over_seeds": float(np.mean(seed_mean_med)),
        "std_med_over_seeds": float(np.std(seed_mean_med, ddof=1)) if len(rows) > 1 else 0.0,
        "avg_frame_std_med_over_seeds": float(np.mean(seed_std_med)),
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
        "baseline_MED: "
        f"{overall['avg_med_over_seeds']:.6f} ± {overall['std_med_over_seeds']:.6f} "
        "(seed-wise mean±std)"
    )


if __name__ == "__main__":
    main()
