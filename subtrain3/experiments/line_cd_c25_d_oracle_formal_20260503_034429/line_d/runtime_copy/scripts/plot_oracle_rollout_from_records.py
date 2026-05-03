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
from planner.intention_domain import get_intention_domain
from planner.replanning import replan_path
from scripts import model_policy_rollout_batch as rollout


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


def _exec_emed(robot_traj: np.ndarray, human_traj: np.ndarray, horizon: int) -> float:
    rt = np.asarray(robot_traj, dtype=np.float32)
    ht = np.asarray(human_traj, dtype=np.float32)
    if len(rt) == 0 or len(ht) == 0:
        return 0.0
    vals = np.asarray([_paper_med_local(rt, ht, rt[i], int(horizon)) for i in range(len(rt))], dtype=np.float32)
    return float(np.mean(vals)) if len(vals) else 0.0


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


def _load_global_indices(oracle_episode_csv: Path, max_maps: int) -> List[int]:
    out: List[int] = []
    with open(oracle_episode_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append(int(r["global_idx"]))
    out = sorted(set(out))
    if int(max_maps) > 0:
        out = out[: int(max_maps)]
    return out


def _load_oracle_episode_metrics(oracle_episode_csv: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    with open(oracle_episode_csv, "r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            gid = int(r["global_idx"])
            out[gid] = {
                "oracle_true_emed_paper": float(r.get("oracle_mean_emed_paper", 0.0)),
                "oracle_true_emed_paper_std": float(r.get("oracle_std_emed_paper", 0.0)),
                "oracle_true_replan_rate": float(r.get("oracle_choose_replan_rate", 0.0)),
                "oracle_true_best_h": float(r.get("best_h_mean_on_replan", 0.0)),
                "oracle_true_best_r": float(r.get("best_r_mean_on_replan", 0.0)),
                "oracle_true_best_angle": float(r.get("best_angle_mean_on_replan", 0.0)),
            }
    return out


def _load_oracle_decisions(per_decision_trace_csv: Path) -> Dict[int, Dict[int, Dict[str, float]]]:
    out: Dict[int, Dict[int, Dict[str, float]]] = {}
    with open(per_decision_trace_csv, "r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            gid = int(r["global_idx"])
            didx = int(r["decision_idx"])
            rf = int(r["replan_flag"])
            h = r.get("chosen_h", "").strip()
            rr = r.get("chosen_r", "").strip()
            ang = r.get("chosen_angle_deg", "").strip()
            out.setdefault(gid, {})[didx] = {
                "replan_flag": float(rf),
                "chosen_h": float(h) if h else np.nan,
                "chosen_r": float(rr) if rr else np.nan,
                "chosen_angle_deg": float(ang) if ang else np.nan,
            }
    return out


def _parse_grid_field(s: str, sep: str = "|") -> List[float]:
    out: List[float] = []
    for x in str(s).split(sep):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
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


def _init_episode_buffers(env: SharedEnv):
    return {
        "robot_traj": [env.robot_pos.copy()],
        "human_traj": [env.human_history[-1].copy()] if len(env.human_history) > 0 else [env.robot_pos.copy()],
        "replan_pts": [],
        "invalid_pts": [],
        "replan_paths": [],
        "candidate_replan_paths": [],
        "cones": [],
        "frames": [],
        "rewards": [],
        "meds": [],
        "aligns": [],
        "r_tasks": [],
        "r_regs": [],
        "triggers": [],
        "invalids": [],
        "angles": [],
        "human_involved_flags": [],
        "h_decisions": [],
        "r_decisions": [],
        "decision_frames": [],
    }


def _finalize_episode_buffers(buf: dict) -> dict:
    return {
        "robot_arr": np.asarray(buf["robot_traj"], dtype=np.float32),
        "human_arr": np.asarray(buf["human_traj"], dtype=np.float32),
        "frame_arr": np.asarray(buf["frames"], dtype=np.int32),
        "reward_arr": np.asarray(buf["rewards"], dtype=np.float32),
        "med_arr": np.asarray(buf["meds"], dtype=np.float32),
        "align_arr": np.asarray(buf["aligns"], dtype=np.float32),
        "r_task_arr": np.asarray(buf["r_tasks"], dtype=np.float32),
        "r_reg_arr": np.asarray(buf["r_regs"], dtype=np.float32),
        "trig_arr": np.asarray(buf["triggers"], dtype=np.int32),
        "inv_arr": np.asarray(buf["invalids"], dtype=np.int32),
        "angle_arr": np.asarray(buf["angles"], dtype=np.float32),
        "human_involved_arr": np.asarray(buf["human_involved_flags"], dtype=np.int32),
        "h_dec": np.asarray(buf["h_decisions"], dtype=np.float32),
        "r_dec": np.asarray(buf["r_decisions"], dtype=np.float32),
        "dec_frames": np.asarray(buf["decision_frames"], dtype=np.int32),
        "replan_arr": np.asarray(buf["replan_pts"], dtype=np.float32) if len(buf["replan_pts"]) else np.zeros((0, 2), dtype=np.float32),
        "invalid_arr": np.asarray(buf["invalid_pts"], dtype=np.float32) if len(buf["invalid_pts"]) else np.zeros((0, 2), dtype=np.float32),
        "replan_paths": buf["replan_paths"],
        "candidate_replan_paths": buf["candidate_replan_paths"],
        "cones": buf["cones"],
    }


def _maybe_candidate_path(env: SharedEnv, h: float, rr: float) -> Tuple[Optional[dict], Optional[np.ndarray]]:
    if len(env.intervention_buffer) < int(getattr(env, "H_h", 20)):
        return None, None
    intention = get_intention_domain(env.intervention_buffer, float(h), float(rr))
    if intention is None:
        return None, None
    _np_state = np.random.get_state()
    cand = replan_path(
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
    if cand is not None and len(cand) > 1:
        return intention, np.asarray(cand, dtype=np.float32)
    return intention, None


def _run_rollout_episode(
    env: SharedEnv,
    net: SharedControlNet,
    device: torch.device,
    deterministic: bool,
    max_frames: Optional[int],
) -> dict:
    state_map, state_vec = env.reset()
    di = max(1, int(round(env.config.get("T_decision", 0.5) / max(env.config.get("delta_t", 0.1), 1e-6))))
    buf = _init_episode_buffers(env)

    done = False
    frame = 0
    while (not done) and (max_frames is None or frame < int(max_frames)):
        a_d, a_c = rollout._policy_action(net, state_map, state_vec, device=device, deterministic=deterministic)
        h, rr = float(a_c[0]), float(a_c[1])
        buf["decision_frames"].append(int(frame))
        buf["h_decisions"].append(float(h))
        buf["r_decisions"].append(float(rr))

        intention, cand_path = _maybe_candidate_path(env, h, rr)
        if cand_path is not None:
            buf["candidate_replan_paths"].append(cand_path.copy())

        for inner_t in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            pre_pos = env.robot_pos.copy()
            pre_hist = np.asarray(env.intervention_buffer, dtype=np.float32)
            if len(pre_hist) >= 2:
                tangent = pre_hist[-1] - pre_hist[-2]
                nrm = float(np.linalg.norm(tangent))
                tangent = (tangent / nrm).astype(np.float32) if nrm > 1e-6 else np.zeros((2,), dtype=np.float32)
            else:
                tangent = np.zeros((2,), dtype=np.float32)

            step_action_d = int(a_d) if inner_t == 0 else 0
            nxt_map, nxt_vec, rew, done, info = env.step(step_action_d, h, rr)

            rp = env.robot_pos.copy()
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else rp.copy()
            buf["robot_traj"].append(rp)
            buf["human_traj"].append(hp)
            buf["frames"].append(int(frame))
            buf["rewards"].append(float(rew))
            buf["meds"].append(float(info.get("MED", 0.0)))
            buf["aligns"].append(float(rollout._nearest_traj_dist(rp, np.asarray(env.human_traj, dtype=np.float32))))
            buf["r_tasks"].append(float(info.get("r_task", 0.0)))
            buf["r_regs"].append(float(info.get("r_reg", 0.0)))
            buf["triggers"].append(int(info.get("triggered", 0)))
            buf["invalids"].append(int(info.get("invalid_trigger", 0)))
            buf["angles"].append(float(info.get("angle", 0.0)))
            buf["human_involved_flags"].append(int(info.get("human_involved", 0)))

            if inner_t == 0 and intention is not None:
                buf["cones"].append(
                    {
                        "frame": int(frame),
                        "apex": np.asarray(intention["apex"], dtype=np.float32),
                        "u": np.asarray(intention["u"], dtype=np.float32),
                        "v": np.asarray(intention["v"], dtype=np.float32),
                        "h": float(h),
                        "r": float(rr),
                        "tangent": tangent,
                        "valid": int(cand_path is not None and len(cand_path) > 1),
                        "selected": int(a_d == 1),
                    }
                )
            if inner_t == 0 and int(info.get("triggered", 0)) == 1:
                if int(info.get("invalid_trigger", 0)) == 1:
                    buf["invalid_pts"].append(pre_pos.copy())
                else:
                    buf["replan_pts"].append(pre_pos.copy())
                    if env.robot_path is not None and len(env.robot_path) > 1:
                        buf["replan_paths"].append(np.asarray(env.robot_path, dtype=np.float32).copy())

            state_map, state_vec = nxt_map, nxt_vec
            frame += 1
            if done:
                break

    return _finalize_episode_buffers(buf)


def _run_oracle_trace_episode(
    env: SharedEnv,
    decision_trace: Dict[int, Dict[str, float]],
    default_h: float,
    default_r: float,
    max_frames: Optional[int],
) -> dict:
    env.reset()
    di = max(1, int(round(env.config.get("T_decision", 0.5) / max(env.config.get("delta_t", 0.1), 1e-6))))
    buf = _init_episode_buffers(env)

    done = False
    frame = 0
    d_idx = 0
    oracle_replan_applied = 0
    oracle_replan_requested = 0
    oracle_replan_miss = 0
    while (not done) and (max_frames is None or frame < int(max_frames)):
        row = decision_trace.get(int(d_idx), None)
        if row is None:
            a_d = 0
            h = float(default_h)
            rr = float(default_r)
        else:
            a_d = int(round(float(row.get("replan_flag", 0.0))))
            hh = float(row.get("chosen_h", np.nan))
            rrh = float(row.get("chosen_r", np.nan))
            h = float(hh if np.isfinite(hh) else float(default_h))
            rr = float(rrh if np.isfinite(rrh) else float(default_r))
            if a_d != 1:
                h = float(default_h)
                rr = float(default_r)

        buf["decision_frames"].append(int(frame))
        buf["h_decisions"].append(float(h))
        buf["r_decisions"].append(float(rr))

        intention, cand_path = _maybe_candidate_path(env, h, rr)
        if cand_path is not None:
            buf["candidate_replan_paths"].append(cand_path.copy())

        requested_replan = int(a_d == 1)
        applied_replan = 0
        if requested_replan:
            oracle_replan_requested += 1
            if cand_path is not None and len(cand_path) > 1:
                env.robot_path = np.asarray(cand_path, dtype=np.float32).copy()
                oracle_replan_applied += 1
                applied_replan = 1
            else:
                oracle_replan_miss += 1

        for inner_t in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            pre_pos = env.robot_pos.copy()
            pre_hist = np.asarray(env.intervention_buffer, dtype=np.float32)
            if len(pre_hist) >= 2:
                tangent = pre_hist[-1] - pre_hist[-2]
                nrm = float(np.linalg.norm(tangent))
                tangent = (tangent / nrm).astype(np.float32) if nrm > 1e-6 else np.zeros((2,), dtype=np.float32)
            else:
                tangent = np.zeros((2,), dtype=np.float32)

            # Important: Oracle replay applies path directly then executes with a_d=0
            # to avoid introducing extra invalid-trigger noise during replay.
            step_action_d = 0
            _, _, rew, done, info = env.step(step_action_d, h, rr)

            rp = env.robot_pos.copy()
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else rp.copy()
            buf["robot_traj"].append(rp)
            buf["human_traj"].append(hp)
            buf["frames"].append(int(frame))
            buf["rewards"].append(float(rew))
            buf["meds"].append(float(info.get("MED", 0.0)))
            buf["aligns"].append(float(rollout._nearest_traj_dist(rp, np.asarray(env.human_traj, dtype=np.float32))))
            buf["r_tasks"].append(float(info.get("r_task", 0.0)))
            buf["r_regs"].append(float(info.get("r_reg", 0.0)))
            # Trigger is oracle decision-level applied replan flag (not env.triggered here).
            buf["triggers"].append(int(applied_replan if inner_t == 0 else 0))
            buf["invalids"].append(0)
            buf["angles"].append(float(info.get("angle", 0.0)))
            buf["human_involved_flags"].append(int(info.get("human_involved", 0)))

            if inner_t == 0 and intention is not None:
                buf["cones"].append(
                    {
                        "frame": int(frame),
                        "apex": np.asarray(intention["apex"], dtype=np.float32),
                        "u": np.asarray(intention["u"], dtype=np.float32),
                        "v": np.asarray(intention["v"], dtype=np.float32),
                        "h": float(h),
                        "r": float(rr),
                        "tangent": tangent,
                        "valid": int(cand_path is not None and len(cand_path) > 1),
                        "selected": int(requested_replan),
                    }
                )
            if inner_t == 0 and int(applied_replan) == 1:
                buf["replan_pts"].append(pre_pos.copy())
                if env.robot_path is not None and len(env.robot_path) > 1:
                    buf["replan_paths"].append(np.asarray(env.robot_path, dtype=np.float32).copy())

            frame += 1
            if done:
                break
        d_idx += 1
    ep = _finalize_episode_buffers(buf)
    ep["oracle_replan_requested"] = int(oracle_replan_requested)
    ep["oracle_replan_applied"] = int(oracle_replan_applied)
    ep["oracle_replan_miss"] = int(oracle_replan_miss)
    return ep


def _run_oracle_recompute_episode(
    env: SharedEnv,
    h_grid: Sequence[float],
    angle_grid_deg: Sequence[float],
    default_h: float,
    default_r: float,
    max_frames: Optional[int],
    eps_improve: float = 0.0,
) -> dict:
    env.reset()
    di = max(1, int(round(env.config.get("T_decision", 0.5) / max(env.config.get("delta_t", 0.1), 1e-6))))
    buf = _init_episode_buffers(env)
    done = False
    frame = 0
    d_idx = 0
    oracle_replan_requested = 0
    oracle_replan_applied = 0
    oracle_replan_miss = 0

    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(
            np.asarray(env.robot_path, dtype=np.float32),
            np.asarray(env.human_traj, dtype=np.float32),
            np.asarray(env.robot_pos, dtype=np.float32),
            int(getattr(env, "H_r", 100)),
        )
        best_sc = float(pre)
        best_h = None
        best_r = None
        best_ang = None
        best_intention = None
        best_path = None

        if len(env.intervention_buffer) >= int(getattr(env, "H_h", 20)):
            hist = np.asarray(env.intervention_buffer, dtype=np.float32)
            if len(hist) >= 2:
                for h in h_grid:
                    hh = float(max(0.5, min(5.0, h)))
                    for ang in angle_grid_deg:
                        rr = float(hh * np.tan(np.deg2rad(0.5 * float(ang))))
                        rr = float(max(0.1, min(3.5, rr)))
                        intention = get_intention_domain(hist, hh, rr)
                        if intention is None:
                            continue
                        _np_state = np.random.get_state()
                        cand = replan_path(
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
                        if cand is None or len(cand) <= 1:
                            continue
                        cand = np.asarray(cand, dtype=np.float32)
                        sc = _paper_med_local(
                            cand,
                            np.asarray(env.human_traj, dtype=np.float32),
                            np.asarray(env.robot_pos, dtype=np.float32),
                            int(getattr(env, "H_r", 100)),
                        )
                        if float(sc) < float(best_sc):
                            best_sc = float(sc)
                            best_h = float(hh)
                            best_r = float(rr)
                            best_ang = float(ang)
                            best_intention = intention
                            best_path = cand.copy()

        if best_h is None or best_r is None:
            a_d = 0
            h = float(default_h)
            rr = float(default_r)
            chosen_intention = None
            chosen_path = None
        else:
            a_d = 1
            h = float(best_h)
            rr = float(best_r)
            chosen_intention = best_intention
            chosen_path = best_path

        buf["decision_frames"].append(int(frame))
        buf["h_decisions"].append(float(h))
        buf["r_decisions"].append(float(rr))

        requested_replan = int(a_d == 1)
        applied_replan = 0
        if requested_replan:
            oracle_replan_requested += 1
            improve = float(pre - best_sc)
            if chosen_path is not None and len(chosen_path) > 1 and improve > float(eps_improve):
                env.robot_path = np.asarray(chosen_path, dtype=np.float32).copy()
                oracle_replan_applied += 1
                applied_replan = 1
            else:
                oracle_replan_miss += 1

        if chosen_path is not None and len(chosen_path) > 1:
            buf["candidate_replan_paths"].append(np.asarray(chosen_path, dtype=np.float32).copy())

        for inner_t in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            pre_pos = env.robot_pos.copy()
            pre_hist = np.asarray(env.intervention_buffer, dtype=np.float32)
            if len(pre_hist) >= 2:
                tangent = pre_hist[-1] - pre_hist[-2]
                nrm = float(np.linalg.norm(tangent))
                tangent = (tangent / nrm).astype(np.float32) if nrm > 1e-6 else np.zeros((2,), dtype=np.float32)
            else:
                tangent = np.zeros((2,), dtype=np.float32)

            _, _, rew, done, info = env.step(0, float(default_h), float(default_r))
            rp = env.robot_pos.copy()
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else rp.copy()
            buf["robot_traj"].append(rp)
            buf["human_traj"].append(hp)
            buf["frames"].append(int(frame))
            buf["rewards"].append(float(rew))
            buf["meds"].append(float(info.get("MED", 0.0)))
            buf["aligns"].append(float(rollout._nearest_traj_dist(rp, np.asarray(env.human_traj, dtype=np.float32))))
            buf["r_tasks"].append(float(info.get("r_task", 0.0)))
            buf["r_regs"].append(float(info.get("r_reg", 0.0)))
            buf["triggers"].append(int(applied_replan if inner_t == 0 else 0))
            buf["invalids"].append(0)
            buf["angles"].append(float(best_ang if best_ang is not None else info.get("angle", 0.0)))
            buf["human_involved_flags"].append(int(info.get("human_involved", 0)))

            if inner_t == 0 and chosen_intention is not None:
                buf["cones"].append(
                    {
                        "frame": int(frame),
                        "apex": np.asarray(chosen_intention["apex"], dtype=np.float32),
                        "u": np.asarray(chosen_intention["u"], dtype=np.float32),
                        "v": np.asarray(chosen_intention["v"], dtype=np.float32),
                        "h": float(h),
                        "r": float(rr),
                        "tangent": tangent,
                        "valid": int(chosen_path is not None and len(chosen_path) > 1),
                        "selected": int(requested_replan),
                    }
                )
            if inner_t == 0 and int(applied_replan) == 1:
                buf["replan_pts"].append(pre_pos.copy())
                if env.robot_path is not None and len(env.robot_path) > 1:
                    buf["replan_paths"].append(np.asarray(env.robot_path, dtype=np.float32).copy())

            frame += 1
            if done:
                break
        d_idx += 1

    ep = _finalize_episode_buffers(buf)
    ep["oracle_replan_requested"] = int(oracle_replan_requested)
    ep["oracle_replan_applied"] = int(oracle_replan_applied)
    ep["oracle_replan_miss"] = int(oracle_replan_miss)
    return ep


def _run_baseline_no_replan_episode(
    env: SharedEnv,
    default_h: float,
    default_r: float,
    max_frames: Optional[int],
) -> dict:
    env.reset()
    di = max(1, int(round(env.config.get("T_decision", 0.5) / max(env.config.get("delta_t", 0.1), 1e-6))))
    buf = _init_episode_buffers(env)
    done = False
    frame = 0
    while (not done) and (max_frames is None or frame < int(max_frames)):
        h = float(default_h)
        rr = float(default_r)
        buf["decision_frames"].append(int(frame))
        buf["h_decisions"].append(float(h))
        buf["r_decisions"].append(float(rr))
        for inner_t in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            rp0 = env.robot_pos.copy()
            _, _, rew, done, info = env.step(0, h, rr)
            rp = env.robot_pos.copy()
            hp = env.human_history[-1].copy() if len(env.human_history) > 0 else rp.copy()
            buf["robot_traj"].append(rp)
            buf["human_traj"].append(hp)
            buf["frames"].append(int(frame))
            buf["rewards"].append(float(rew))
            buf["meds"].append(float(info.get("MED", 0.0)))
            buf["aligns"].append(float(rollout._nearest_traj_dist(rp, np.asarray(env.human_traj, dtype=np.float32))))
            buf["r_tasks"].append(float(info.get("r_task", 0.0)))
            buf["r_regs"].append(float(info.get("r_reg", 0.0)))
            buf["triggers"].append(0)
            buf["invalids"].append(0)
            buf["angles"].append(float(info.get("angle", 0.0)))
            buf["human_involved_flags"].append(int(info.get("human_involved", 0)))
            if inner_t == 0 and np.linalg.norm(rp - rp0) <= 1e-6:
                pass
            frame += 1
            if done:
                break
    return _finalize_episode_buffers(buf)


def _write_report(out_png: Path, env: SharedEnv, ep: dict):
    rollout._plot_report(
        str(out_png),
        env,
        ep["robot_arr"],
        ep["human_arr"],
        ep["frame_arr"],
        ep["reward_arr"],
        ep["med_arr"],
        ep["align_arr"],
        ep["r_task_arr"],
        ep["r_reg_arr"],
        ep["trig_arr"],
        ep["angle_arr"],
        ep["h_dec"],
        ep["r_dec"],
        ep["dec_frames"],
        ep["human_involved_arr"],
        ep["replan_arr"],
        ep["invalid_arr"],
        ep["replan_paths"],
        ep["candidate_replan_paths"],
        ep["cones"],
    )


def _save_npz(out_npz: Path, env: SharedEnv, ep: dict):
    np.savez_compressed(
        str(out_npz),
        map=np.asarray(env.map, dtype=np.uint8),
        inflated_map=np.asarray(env.inflated_map, dtype=np.uint8),
        human_traj=np.asarray(ep["human_arr"], dtype=np.float32),
        robot_traj=np.asarray(ep["robot_arr"], dtype=np.float32),
        frame_idx=np.asarray(ep["frame_arr"], dtype=np.int32),
        med=np.asarray(ep["med_arr"], dtype=np.float32),
        reward=np.asarray(ep["reward_arr"], dtype=np.float32),
        trigger=np.asarray(ep["trig_arr"], dtype=np.int32),
        replan_points=np.asarray(ep["replan_arr"], dtype=np.float32),
    )


def parse_args():
    p = argparse.ArgumentParser(description="Read recorded oracle trace and render oracle+rollout reports in rollout style.")
    p.add_argument(
        "--oracle-trace-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "oracle_best_khr_trace_isolated_official_64x16_full_episode_20260503"),
    )
    p.add_argument(
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "data" / "map_bank_20k"),
    )
    p.add_argument(
        "--runtime-dir",
        type=str,
        default=str(ROOT / "experiments" / "line_cd_15m_reward_agg_formal_20260502_050603" / "line_c" / "runtime_copy"),
    )
    p.add_argument("--checkpoint", type=str, default="", help="empty => latest checkpoint in runtime/checkpoints")
    p.add_argument("--num-maps", type=int, default=10)
    p.add_argument(
        "--oracle-mode",
        type=str,
        default="replay",
        choices=["replay", "recompute"],
        help="replay=use recorded oracle per_decision trace; recompute=scan h/r online with current replanner",
    )
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--max-frames", type=int, default=-1, help="<=0 uses oracle global_summary max_frames")
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"oracle_rollout_rolloutstyle_from_records_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    oracle_dir = Path(args.oracle_trace_dir).resolve()
    bank_dir = Path(args.map_bank_dir).resolve()
    runtime_dir = Path(args.runtime_dir).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    oracle_episode_csv = oracle_dir / "episode_aggregate.csv"
    oracle_trace_csv = oracle_dir / "per_decision_trace.csv"
    oracle_global_csv = oracle_dir / "global_summary.csv"

    config_path = runtime_dir / "config.yaml"
    ckpt_dir = runtime_dir / "checkpoints"
    ckpt = Path(args.checkpoint).resolve() if str(args.checkpoint).strip() else _find_latest_checkpoint(ckpt_dir)

    if not oracle_episode_csv.exists():
        raise FileNotFoundError(oracle_episode_csv)
    if args.oracle_mode == "replay" and (not oracle_trace_csv.exists()):
        raise FileNotFoundError(oracle_trace_csv)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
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

    max_frames = int(args.max_frames)
    if max_frames <= 0 and oracle_global_csv.exists():
        try:
            gdf = np.genfromtxt(oracle_global_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
            max_frames = int(gdf["max_frames"][()])
        except Exception:
            max_frames = -1
    max_frames = None if max_frames <= 0 else int(max_frames)

    default_h = 2.5
    default_r = 1.8
    h_grid = [0.8, 1.2, 1.6, 2.0, 2.5, 3.0]
    angle_grid = [30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    if oracle_global_csv.exists():
        try:
            gdf = np.genfromtxt(oracle_global_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
            default_h = float(gdf["default_h"][()])
            default_r = float(gdf["default_r"][()])
            h_grid = _parse_grid_field(str(gdf["h_grid"][()]), sep="|")
            angle_grid = _parse_grid_field(str(gdf["angle_grid_deg"][()]), sep="|")
        except Exception:
            pass

    gids = _load_global_indices(oracle_episode_csv=oracle_episode_csv, max_maps=int(args.num_maps))
    oracle_truth = _load_oracle_episode_metrics(oracle_episode_csv=oracle_episode_csv)
    trace_by_gid = _load_oracle_decisions(oracle_trace_csv) if args.oracle_mode == "replay" else {}
    samples = _load_samples_by_global_indices(bank_dir=bank_dir, target_indices=gids)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_policy(cfg, checkpoint=ckpt, device=device)
    env = SharedEnv(cfg)

    rows = []
    for gid in gids:
        sample = samples[int(gid)]
        gid_dir = out_root / f"map_{int(gid)}"
        gid_dir.mkdir(parents=True, exist_ok=True)

        _inject_sample_and_reset(env, sample)
        if args.oracle_mode == "replay":
            oracle_ep = _run_oracle_trace_episode(
                env=env,
                decision_trace=trace_by_gid.get(int(gid), {}),
                default_h=float(default_h),
                default_r=float(default_r),
                max_frames=max_frames,
            )
        else:
            oracle_ep = _run_oracle_recompute_episode(
                env=env,
                h_grid=h_grid,
                angle_grid_deg=angle_grid,
                default_h=float(default_h),
                default_r=float(default_r),
                max_frames=max_frames,
                eps_improve=0.0,
            )
        _write_report(gid_dir / "oracle_report.png", env, oracle_ep)
        _save_npz(gid_dir / "oracle_arrays.npz", env, oracle_ep)

        _inject_sample_and_reset(env, sample)
        rollout_ep = _run_rollout_episode(
            env=env,
            net=net,
            device=device,
            deterministic=bool(args.deterministic),
            max_frames=max_frames,
        )
        _write_report(gid_dir / "rollout_report.png", env, rollout_ep)
        _save_npz(gid_dir / "rollout_arrays.npz", env, rollout_ep)

        _inject_sample_and_reset(env, sample)
        baseline_ep = _run_baseline_no_replan_episode(
            env=env,
            default_h=float(default_h),
            default_r=float(default_r),
            max_frames=max_frames,
        )
        _write_report(gid_dir / "baseline_report.png", env, baseline_ep)
        _save_npz(gid_dir / "baseline_arrays.npz", env, baseline_ep)

        o_med = float(np.mean(oracle_ep["med_arr"])) if len(oracle_ep["med_arr"]) else 0.0
        r_med = float(np.mean(rollout_ep["med_arr"])) if len(rollout_ep["med_arr"]) else 0.0
        b_med = float(np.mean(baseline_ep["med_arr"])) if len(baseline_ep["med_arr"]) else 0.0
        o_tr = float(np.mean(oracle_ep["trig_arr"])) if len(oracle_ep["trig_arr"]) else 0.0
        r_tr = float(np.mean(rollout_ep["trig_arr"])) if len(rollout_ep["trig_arr"]) else 0.0
        b_tr = float(np.mean(baseline_ep["trig_arr"])) if len(baseline_ep["trig_arr"]) else 0.0
        hzr = int(getattr(env, "H_r", 100))
        human_ref = np.asarray(sample["human_traj"], dtype=np.float32)
        o_emed = _exec_emed(oracle_ep["robot_arr"], human_ref, horizon=hzr)
        r_emed = _exec_emed(rollout_ep["robot_arr"], human_ref, horizon=hzr)
        b_emed = _exec_emed(baseline_ep["robot_arr"], human_ref, horizon=hzr)
        rows.append(
            {
                "global_idx": int(gid),
                "oracle_mode": str(args.oracle_mode),
                "oracle_mean_MED": o_med,
                "rollout_mean_MED": r_med,
                "baseline_mean_MED": b_med,
                "oracle_exec_eMED": o_emed,
                "rollout_exec_eMED": r_emed,
                "baseline_exec_eMED": b_emed,
                "oracle_true_emed_paper": float(oracle_truth.get(int(gid), {}).get("oracle_true_emed_paper", np.nan)),
                "oracle_true_emed_paper_std": float(oracle_truth.get(int(gid), {}).get("oracle_true_emed_paper_std", np.nan)),
                "oracle_true_replan_rate": float(oracle_truth.get(int(gid), {}).get("oracle_true_replan_rate", np.nan)),
                "oracle_true_best_h": float(oracle_truth.get(int(gid), {}).get("oracle_true_best_h", np.nan)),
                "oracle_true_best_r": float(oracle_truth.get(int(gid), {}).get("oracle_true_best_r", np.nan)),
                "oracle_true_best_angle": float(oracle_truth.get(int(gid), {}).get("oracle_true_best_angle", np.nan)),
                "delta_rollout_minus_oracle_MED": float(r_med - o_med),
                "delta_baseline_minus_oracle_MED": float(b_med - o_med),
                "delta_rollout_minus_baseline_MED": float(r_med - b_med),
                "oracle_trigger_rate": o_tr,
                "rollout_trigger_rate": r_tr,
                "baseline_trigger_rate": b_tr,
                "oracle_frames": int(len(oracle_ep["frame_arr"])),
                "rollout_frames": int(len(rollout_ep["frame_arr"])),
                "baseline_frames": int(len(baseline_ep["frame_arr"])),
                "oracle_replan_requested": int(oracle_ep.get("oracle_replan_requested", 0)),
                "oracle_replan_applied": int(oracle_ep.get("oracle_replan_applied", 0)),
                "oracle_replan_miss": int(oracle_ep.get("oracle_replan_miss", 0)),
                "oracle_report_png": str((gid_dir / "oracle_report.png").resolve()),
                "rollout_report_png": str((gid_dir / "rollout_report.png").resolve()),
                "baseline_report_png": str((gid_dir / "baseline_report.png").resolve()),
            }
        )
        print(
            f"[map {gid}] oracle_med={o_med:.6f} rollout_med={r_med:.6f} baseline_med={b_med:.6f} "
            f"oracle_tr={o_tr:.6f} rollout_tr={r_tr:.6f} miss={int(oracle_ep.get('oracle_replan_miss', 0))}",
            flush=True,
        )

    per_map_csv = out_root / "per_map_compare.csv"
    if rows:
        with open(per_map_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {
        "n_maps": int(len(rows)),
        "oracle_mode": str(args.oracle_mode),
        "checkpoint": str(ckpt),
        "config": str(config_path),
        "map_bank": str(bank_dir),
        "oracle_trace_dir": str(oracle_dir),
        "device": str(device),
        "deterministic": int(bool(args.deterministic)),
        "max_frames": int(-1 if max_frames is None else max_frames),
        "oracle_mean_MED_avg": float(np.mean([r["oracle_mean_MED"] for r in rows])) if rows else 0.0,
        "rollout_mean_MED_avg": float(np.mean([r["rollout_mean_MED"] for r in rows])) if rows else 0.0,
        "baseline_mean_MED_avg": float(np.mean([r["baseline_mean_MED"] for r in rows])) if rows else 0.0,
        "oracle_exec_eMED_avg": float(np.mean([r["oracle_exec_eMED"] for r in rows])) if rows else 0.0,
        "rollout_exec_eMED_avg": float(np.mean([r["rollout_exec_eMED"] for r in rows])) if rows else 0.0,
        "baseline_exec_eMED_avg": float(np.mean([r["baseline_exec_eMED"] for r in rows])) if rows else 0.0,
        "oracle_true_emed_paper_avg": float(np.nanmean([r["oracle_true_emed_paper"] for r in rows])) if rows else 0.0,
        "oracle_true_replan_rate_avg": float(np.nanmean([r["oracle_true_replan_rate"] for r in rows])) if rows else 0.0,
        "delta_rollout_minus_oracle_MED_avg": float(np.mean([r["delta_rollout_minus_oracle_MED"] for r in rows])) if rows else 0.0,
        "delta_baseline_minus_oracle_MED_avg": float(np.mean([r["delta_baseline_minus_oracle_MED"] for r in rows])) if rows else 0.0,
        "delta_rollout_minus_baseline_MED_avg": float(np.mean([r["delta_rollout_minus_baseline_MED"] for r in rows])) if rows else 0.0,
        "oracle_trigger_rate_avg": float(np.mean([r["oracle_trigger_rate"] for r in rows])) if rows else 0.0,
        "rollout_trigger_rate_avg": float(np.mean([r["rollout_trigger_rate"] for r in rows])) if rows else 0.0,
        "baseline_trigger_rate_avg": float(np.mean([r["baseline_trigger_rate"] for r in rows])) if rows else 0.0,
        "oracle_replan_requested_total": int(np.sum([r["oracle_replan_requested"] for r in rows])) if rows else 0,
        "oracle_replan_applied_total": int(np.sum([r["oracle_replan_applied"] for r in rows])) if rows else 0,
        "oracle_replan_miss_total": int(np.sum([r["oracle_replan_miss"] for r in rows])) if rows else 0,
    }
    summary_csv = out_root / "summary.csv"
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    with open(out_root / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "argv": sys.argv,
                "cwd": os.getcwd(),
                "timestamp": datetime.now().isoformat(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("done")
    print("output_dir:", out_root)
    print("summary_csv:", summary_csv)
    print("per_map_csv:", per_map_csv)


if __name__ == "__main__":
    main()
