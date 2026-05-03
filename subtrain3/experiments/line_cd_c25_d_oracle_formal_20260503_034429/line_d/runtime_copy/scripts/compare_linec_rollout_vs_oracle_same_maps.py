#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from model.network import SharedControlNet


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


def _find_latest_checkpoint(ckpt_dir: Path) -> Path:
    cands = sorted(ckpt_dir.glob("model_step_*.pth"))
    if not cands:
        raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")

    def _step(p: Path) -> int:
        m = re.search(r"model_step_(\d+)\.pth$", p.name)
        return int(m.group(1)) if m else -1

    cands.sort(key=_step, reverse=True)
    return cands[0]


def _load_policy(config: dict, checkpoint: Path, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=int(config["env"]["H_h"]), plan_len=int(config["env"]["H_r"])).to(device)
    state = torch.load(str(checkpoint), map_location=device)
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


def _load_global_indices_from_oracle_episode(csv_path: Path) -> List[int]:
    out = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append(int(r["global_idx"]))
    if len(out) == 0:
        raise RuntimeError(f"No global_idx in {csv_path}")
    return out


def _load_oracle_metrics(csv_path: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            gid = int(r["global_idx"])
            out[gid] = {
                "oracle_mean_emed_paper": float(r["oracle_mean_emed_paper"]),
                "oracle_std_emed_paper": float(r["oracle_std_emed_paper"]),
                "oracle_choose_replan_rate": float(r["oracle_choose_replan_rate"]),
                "oracle_candidate_valid_rate": float(r["oracle_candidate_valid_rate"]),
                "oracle_best_h_mean_on_replan": float(r["best_h_mean_on_replan"]),
                "oracle_best_r_mean_on_replan": float(r["best_r_mean_on_replan"]),
                "oracle_best_angle_mean_on_replan": float(r["best_angle_mean_on_replan"]),
            }
    return out


def _load_samples_by_global_indices(bank_dir: Path, target_indices: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
    with open(bank_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    target = sorted(set(int(x) for x in target_indices))
    target_set = set(target)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in target if cursor <= g < (cursor + cnt)]
        if len(local) == 0:
            cursor += cnt
            continue
        shard_path = bank_dir / str(s.get("file"))
        with np.load(shard_path, allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                gi = int(cursor + li)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
                out[gi] = {
                    "map": np.asarray(maps[li], dtype=np.uint8).copy(),
                    "inflated_map": np.asarray(inflated[li], dtype=np.uint8).copy(),
                    "human_traj": tr.copy(),
                }
        cursor += cnt

    miss = sorted(target_set - set(out.keys()))
    if miss:
        raise RuntimeError(f"Missing global_idx in map bank: {miss[:8]} (total {len(miss)})")
    return out


def _inject_sample_and_reset(env: SharedEnv, sample: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    env.use_disk_map_bank = False
    env.map_pool = [
        {
            "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    return env.reset()


def _run_rollout_one(
    env: SharedEnv,
    net: SharedControlNet,
    sample: Dict[str, np.ndarray],
    device: torch.device,
    max_frames: Optional[int],
    deterministic: bool,
    horizon: int,
) -> Dict[str, float]:
    state_map, state_vec = _inject_sample_and_reset(env, sample)
    decision_interval = max(1, int(round(env.config.get("T_decision", 0.5) / max(env.config.get("delta_t", 0.1), 1e-6))))
    rollout_max_frames = None if max_frames is None else int(max_frames)

    done = False
    frame = 0
    decisions = 0
    trigger_decisions = 0
    invalid_decisions = 0
    robot_traj = [env.robot_pos.copy()]

    while (not done) and ((rollout_max_frames is None) or (frame < rollout_max_frames)):
        a_d, a_c = _policy_action(net, state_map, state_vec, device=device, deterministic=deterministic)
        h, rr = float(a_c[0]), float(a_c[1])
        decisions += 1

        for inner_t in range(decision_interval):
            if (rollout_max_frames is not None) and (frame >= rollout_max_frames):
                break
            step_action_d = int(a_d) if inner_t == 0 else 0
            nxt_map, nxt_vec, rew, done, info = env.step(step_action_d, h, rr)
            if inner_t == 0:
                trig = int(info.get("triggered", 0))
                inv = int(info.get("invalid_trigger", 0))
                trigger_decisions += trig
                invalid_decisions += inv
            robot_traj.append(env.robot_pos.copy())
            state_map, state_vec = nxt_map, nxt_vec
            frame += 1
            if done:
                break

    robot_arr = np.asarray(robot_traj, dtype=np.float32)
    human_arr = np.asarray(env.human_traj, dtype=np.float32)
    vals = np.asarray([_paper_med_local(robot_arr, human_arr, robot_arr[i], horizon=horizon) for i in range(len(robot_arr))], dtype=np.float32)

    return {
        "frames": int(frame),
        "decisions": int(decisions),
        "rollout_exec_emed_paper": float(np.mean(vals)) if len(vals) > 0 else 0.0,
        "rollout_exec_emed_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "rollout_trigger_rate_decision": float(trigger_decisions / max(1, decisions)),
        "rollout_invalid_rate_decision": float(invalid_decisions / max(1, decisions)),
    }


def parse_args():
    p = argparse.ArgumentParser(description="Compare line-C checkpoint rollout vs oracle on same maps/routes.")
    p.add_argument(
        "--oracle-episode-csv",
        type=str,
        default=str(
            ROOT
            / "diagnostics"
            / "oracle_best_khr_trace_isolated_official_64x16_20260503"
            / "episode_aggregate.csv"
        ),
    )
    p.add_argument(
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "data" / "map_bank_20k"),
    )
    p.add_argument(
        "--runtime-dir",
        type=str,
        default=str(
            ROOT
            / "experiments"
            / "line_cd_15m_reward_agg_formal_20260502_050603"
            / "line_c"
            / "runtime_copy"
        ),
    )
    p.add_argument("--checkpoint", type=str, default="", help="empty => latest in runtime checkpoints")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--max-frames", type=int, default=-1, help="<=0 => use oracle global_summary max_frames if available")
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"rollout_vs_oracle_linec_same_maps_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    oracle_csv = Path(args.oracle_episode_csv).resolve()
    bank_dir = Path(args.map_bank_dir).resolve()
    runtime_dir = Path(args.runtime_dir).resolve()
    ckpt_dir = runtime_dir / "checkpoints"
    config_path = runtime_dir / "config.yaml"

    if not oracle_csv.exists():
        raise FileNotFoundError(oracle_csv)
    if not bank_dir.exists():
        raise FileNotFoundError(bank_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not ckpt_dir.exists():
        raise FileNotFoundError(ckpt_dir)

    if str(args.checkpoint).strip():
        ckpt = Path(args.checkpoint).resolve()
    else:
        ckpt = _find_latest_checkpoint(ckpt_dir)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    # max-frames alignment: prefer oracle global_summary if available
    mf = int(args.max_frames)
    if mf <= 0:
        gs = oracle_csv.parent / "global_summary.csv"
        if gs.exists():
            gdf = np.genfromtxt(gs, delimiter=",", names=True, dtype=None, encoding="utf-8")
            try:
                mf = int(gdf["max_frames"][()])
            except Exception:
                mf = -1
    max_frames = None if mf <= 0 else int(mf)

    gids = _load_global_indices_from_oracle_episode(oracle_csv)
    oracle_metrics = _load_oracle_metrics(oracle_csv)
    samples = _load_samples_by_global_indices(bank_dir=bank_dir, target_indices=gids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_policy(cfg, ckpt, device)
    env = SharedEnv(cfg)

    rows = []
    for gi in gids:
        r = _run_rollout_one(
            env=env,
            net=net,
            sample=samples[gi],
            device=device,
            max_frames=max_frames,
            deterministic=bool(args.deterministic),
            horizon=int(args.horizon),
        )
        o = oracle_metrics.get(gi, {})
        row = {
            "global_idx": int(gi),
            "oracle_mean_emed_paper": float(o.get("oracle_mean_emed_paper", np.nan)),
            "oracle_std_emed_paper": float(o.get("oracle_std_emed_paper", np.nan)),
            "oracle_choose_replan_rate": float(o.get("oracle_choose_replan_rate", np.nan)),
            "oracle_best_h_mean_on_replan": float(o.get("oracle_best_h_mean_on_replan", np.nan)),
            "oracle_best_r_mean_on_replan": float(o.get("oracle_best_r_mean_on_replan", np.nan)),
            "oracle_best_angle_mean_on_replan": float(o.get("oracle_best_angle_mean_on_replan", np.nan)),
            **r,
        }
        row["delta_rollout_minus_oracle_emed"] = float(row["rollout_exec_emed_paper"] - row["oracle_mean_emed_paper"])
        rows.append(row)

    per_map_csv = out_dir / "compare_per_map.csv"
    fields = list(rows[0].keys()) if rows else []
    with open(per_map_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    om = np.asarray([float(r["oracle_mean_emed_paper"]) for r in rows], dtype=np.float32)
    rm = np.asarray([float(r["rollout_exec_emed_paper"]) for r in rows], dtype=np.float32)
    dr = rm - om
    otr = np.asarray([float(r["oracle_choose_replan_rate"]) for r in rows], dtype=np.float32)
    rtr = np.asarray([float(r["rollout_trigger_rate_decision"]) for r in rows], dtype=np.float32)
    summary = {
        "n_maps": int(len(rows)),
        "checkpoint_used": str(ckpt),
        "config_used": str(config_path),
        "map_bank_used": str(bank_dir),
        "device": str(device),
        "deterministic": int(bool(args.deterministic)),
        "max_frames": int(-1 if max_frames is None else max_frames),
        "oracle_mean_emed_paper_avg": float(np.mean(om)) if len(om) > 0 else 0.0,
        "oracle_mean_emed_paper_std": float(np.std(om, ddof=1)) if len(om) > 1 else 0.0,
        "rollout_exec_emed_paper_avg": float(np.mean(rm)) if len(rm) > 0 else 0.0,
        "rollout_exec_emed_paper_std": float(np.std(rm, ddof=1)) if len(rm) > 1 else 0.0,
        "delta_rollout_minus_oracle_avg": float(np.mean(dr)) if len(dr) > 0 else 0.0,
        "delta_rollout_minus_oracle_std": float(np.std(dr, ddof=1)) if len(dr) > 1 else 0.0,
        "oracle_replan_rate_avg": float(np.mean(otr)) if len(otr) > 0 else 0.0,
        "rollout_replan_rate_avg": float(np.mean(rtr)) if len(rtr) > 0 else 0.0,
    }
    summary_csv = out_dir / "summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    manifest = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().isoformat(),
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("=== rollout vs oracle compare done ===")
    print("output_dir:", out_dir)
    print("summary_csv:", summary_csv)
    print("per_map_csv:", per_map_csv)
    print("rollout_exec_emed_paper_avg:", summary["rollout_exec_emed_paper_avg"])
    print("oracle_mean_emed_paper_avg:", summary["oracle_mean_emed_paper_avg"])
    print("delta_rollout_minus_oracle_avg:", summary["delta_rollout_minus_oracle_avg"])


if __name__ == "__main__":
    main()

