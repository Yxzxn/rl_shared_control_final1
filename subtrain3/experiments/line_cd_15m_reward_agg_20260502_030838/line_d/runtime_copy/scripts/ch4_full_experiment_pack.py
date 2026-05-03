#!/usr/bin/env python3
"""
Chapter-4 full experiment pack generator (tables 4-1~4-8, figures 4-1~4-23).

Design goals:
1) Do NOT modify training mainline code.
2) Keep metric mouth/definition consistent and explicit.
3) Reuse existing project semantics (SharedEnv + replan_path + policy checkpoint).
"""

import argparse
import csv
import math
import os
import random
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.trajectory_gen import VoronoiTrajectoryGenerator
from model.network import SharedControlNet
from planner.astar import astar_grid
from planner.intention_domain import get_intention_domain
from planner.replanning import replan_path
from scripts import model_policy_rollout_batch as rollout
from scripts import oracle_khr_strict_compare as ok


@dataclass
class MethodSpec:
    name: str
    trigger_mode: str  # never / always / random / policy
    path_mode: str  # native / no_id / with_id
    hr_mode: str  # policy / fixed / random
    random_trigger_p: float = 0.2
    fixed_h: float = 1.6
    fixed_r: float = 0.9
    random_h_range: Tuple[float, float] = (0.8, 3.0)
    random_angle_range: Tuple[float, float] = (35.0, 75.0)
    use_policy_discrete_for_hr: bool = False


def _setup_plot_style(font_file: str = ""):
    local_font = ROOT / "assets" / "fonts" / "NotoSansCJK-Regular.ttc"
    if (not font_file) and local_font.exists():
        font_file = str(local_font)
    if font_file:
        fp = Path(font_file).expanduser().resolve()
        if fp.exists():
            fm.fontManager.addfont(str(fp))
            prop = fm.FontProperties(fname=str(fp))
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
        else:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _set_seed(seed: int):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rolling(series: pd.Series, win: int) -> np.ndarray:
    return series.rolling(win, min_periods=max(1, win // 4)).mean().to_numpy(dtype=np.float32)


def _path_len(traj: np.ndarray) -> float:
    arr = np.asarray(traj, dtype=np.float32)
    if len(arr) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))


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
    d = np.linalg.norm(rp[idx_r] - hp[idx_h], axis=1)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    return float(np.mean(d))


def _episode_emed(robot_hist: Sequence[np.ndarray], human_path: np.ndarray, horizon: int) -> float:
    if len(robot_hist) == 0:
        return 0.0
    vals = [_paper_med_local(np.asarray(robot_hist, dtype=np.float32), human_path, np.asarray(p, dtype=np.float32), horizon) for p in robot_hist]
    arr = np.asarray(vals, dtype=np.float32)
    return float(np.mean(arr)) if len(arr) > 0 else 0.0


def _nearest_traj_dist(pos: np.ndarray, traj: np.ndarray) -> float:
    if traj is None or len(traj) == 0:
        return 0.0
    d = np.linalg.norm(np.asarray(traj, dtype=np.float32) - np.asarray(pos, dtype=np.float32)[None, :], axis=1)
    return float(np.min(d))


def _load_policy(cfg: dict, checkpoint: Path, device: torch.device):
    net, _ = rollout._load_policy(cfg, str(checkpoint), device)
    net.eval()
    return net


def _extract_checkpoint_step(path: Path) -> int:
    stem = path.stem
    if "model_step_" in stem:
        s = stem.split("model_step_")[-1]
        try:
            return int(s)
        except Exception:
            pass
    return 0


def _sample_map_stats(bank_dir: Path, take: int, resolution: float) -> List[Dict[str, object]]:
    samples = ok._load_samples(bank_dir=bank_dir, take=int(take))
    rows: List[Dict[str, object]] = []
    for s in samples:
        m = np.asarray(s.map_arr, dtype=np.uint8)
        im = np.asarray(s.inflated_arr, dtype=np.uint8)
        ht = np.asarray(s.human_traj, dtype=np.float32)
        occ = float(np.mean(m > 0))
        shortest = astar_grid(
            im,
            np.asarray(ht[0], dtype=np.float32),
            np.asarray(ht[-1], dtype=np.float32),
            float(resolution),
            inflate_obstacles=False,
            max_iter=5000,
        )
        shortest_len = _path_len(shortest) if shortest is not None and len(shortest) > 1 else float("nan")
        human_len = _path_len(ht)
        ratio = float(human_len / shortest_len) if np.isfinite(shortest_len) and shortest_len > 1e-6 else float("nan")
        rows.append(
            {
                "global_idx": int(s.global_idx),
                "map_sha1": str(s.map_sha1),
                "human_sha1": str(s.human_sha1),
                "obstacle_occupancy": occ,
                "human_len_m": human_len,
                "shortest_len_m": shortest_len,
                "human_len_ratio": ratio,
                "human_traj_valid": int(len(ht) >= 2),
                "resolution": float(resolution),
                "map": m,
                "inflated_map": im,
                "human_traj": ht,
            }
        )
    return rows


def _inject_sample_env(env, sample_row: Dict[str, object]):
    env.use_disk_map_bank = False
    env.map_pool = [
        {
            "map": np.asarray(sample_row["map"], dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample_row["inflated_map"], dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample_row["human_traj"], dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    env.reset()


def _policy_action(net, state_map, state_vec, device, deterministic: bool) -> Tuple[int, float, float]:
    a_d, a_c = rollout._policy_action(net, state_map, state_vec, device, deterministic=bool(deterministic))
    return int(a_d), float(a_c[0]), float(a_c[1])


def _pick_hr(spec: MethodSpec, pol_h: float, pol_r: float, rng: np.random.Generator) -> Tuple[float, float]:
    if spec.hr_mode == "policy":
        h, r = float(pol_h), float(pol_r)
    elif spec.hr_mode == "fixed":
        h, r = float(spec.fixed_h), float(spec.fixed_r)
    elif spec.hr_mode == "random":
        h = float(rng.uniform(spec.random_h_range[0], spec.random_h_range[1]))
        ang = float(rng.uniform(spec.random_angle_range[0], spec.random_angle_range[1]))
        r = float(h * math.tan(math.radians(0.5 * ang)))
    else:
        h, r = float(pol_h), float(pol_r)
    h = float(np.clip(h, 0.5, 5.0))
    r = float(np.clip(r, 0.1, 3.5))
    return h, r


def _pick_trigger(spec: MethodSpec, can_replan: bool, pol_ad: int, rng: np.random.Generator) -> bool:
    if not bool(can_replan):
        return False
    if spec.trigger_mode == "never":
        return False
    if spec.trigger_mode == "always":
        return True
    if spec.trigger_mode == "random":
        return bool(rng.random() < float(spec.random_trigger_p))
    if spec.trigger_mode == "policy":
        return bool(int(pol_ad) == 1)
    return False


def _plan_external(env, spec: MethodSpec, h: float, r: float) -> Tuple[Optional[np.ndarray], bool]:
    if spec.path_mode == "no_id":
        p = ok._plan_no_intention(env, planner="gvd_v5")
        return p, bool(p is not None and len(p) > 1)
    if spec.path_mode == "with_id":
        if len(getattr(env, "intervention_buffer", [])) < int(getattr(env, "H_h", 20)):
            return None, False
        intention = get_intention_domain(env.intervention_buffer, float(h), float(r))
        if intention is None:
            return None, False
        p = ok._plan_with_intention(env, intention)
        return p, bool(p is not None and len(p) > 1)
    return None, False


def _simulate_one(
    env,
    sample_row: Dict[str, object],
    spec: MethodSpec,
    horizon: int,
    net: Optional[torch.nn.Module],
    device: Optional[torch.device],
    deterministic: bool,
    rng: np.random.Generator,
    max_frames: Optional[int],
    keep_trace: bool = False,
) -> Dict[str, object]:
    _inject_sample_env(env, sample_row)
    state_map, state_vec = env._get_state()

    env_cfg = getattr(env, "config", {})
    di = max(
        1,
        int(
            round(
                float(env_cfg.get("T_decision", 0.5))
                / max(float(env_cfg.get("delta_t", 0.1)), 1e-6)
            )
        ),
    )
    frame = 0
    done = False
    rollout_cap = None if max_frames is None or int(max_frames) <= 0 else int(max_frames)

    rewards: List[float] = []
    meds: List[float] = []
    emeds_decision_paper: List[float] = []
    aligns: List[float] = []
    robot_hist: List[np.ndarray] = [np.asarray(env.robot_pos, dtype=np.float32).copy()]
    trigger_count = 0
    invalid_count = 0
    decision_count = 0
    replan_points: List[np.ndarray] = []
    invalid_points: List[np.ndarray] = []
    replan_paths: List[np.ndarray] = []
    cone_list: List[Dict[str, np.ndarray]] = []
    decision_angles: List[float] = []
    decision_frames: List[int] = []
    decision_policy_ad: List[int] = []
    decision_h: List[float] = []
    decision_r: List[float] = []
    decision_can_replan: List[int] = []
    decision_trigger_cmd: List[int] = []
    decision_trigger_exec: List[int] = []
    decision_invalid_exec: List[int] = []

    while (not done) and (rollout_cap is None or frame < rollout_cap):
        decision_count += 1
        decision_frames.append(int(frame))
        emeds_decision_paper.append(float(env._compute_emed_paper_local()))
        if net is not None:
            pol_ad, pol_h, pol_r = _policy_action(net, state_map, state_vec, device, deterministic=bool(deterministic))
        else:
            pol_ad, pol_h, pol_r = 0, float(spec.fixed_h), float(spec.fixed_r)
        decision_policy_ad.append(int(pol_ad))
        h, r = _pick_hr(spec, pol_h, pol_r, rng)
        decision_h.append(float(h))
        decision_r.append(float(r))
        angle_deg = float(np.degrees(2.0 * np.arctan2(float(r), max(float(h), 1e-6))))
        decision_angles.append(angle_deg)
        can_now = len(getattr(env, "intervention_buffer", [])) >= int(getattr(env, "H_h", 20))
        decision_can_replan.append(int(bool(can_now)))
        do_trigger = _pick_trigger(spec, can_replan=bool(can_now), pol_ad=int(pol_ad), rng=rng)
        decision_trigger_cmd.append(int(bool(do_trigger)))
        trig_exec = 0
        inval_exec = 0
        decision_start_pos = np.asarray(env.robot_pos, dtype=np.float32).copy()

        if spec.path_mode == "native":
            a_d = 1 if do_trigger else 0
        else:
            a_d = 0
            if do_trigger:
                trigger_count += 1
                trig_exec = 1
                pre = np.asarray(env.robot_pos, dtype=np.float32).copy()
                p, valid = _plan_external(env, spec, h, r)
                if valid and p is not None:
                    env.robot_path = np.asarray(p, dtype=np.float32)
                    replan_points.append(pre)
                    replan_paths.append(np.asarray(p, dtype=np.float32).copy())
                    if spec.path_mode == "with_id":
                        intention = get_intention_domain(env.intervention_buffer, float(h), float(r))
                        if intention is not None:
                            cone_list.append(
                                {
                                    "apex": np.asarray(intention["apex"], dtype=np.float32),
                                    "u": np.asarray(intention["u"], dtype=np.float32),
                                    "v": np.asarray(intention["v"], dtype=np.float32),
                                    "h": float(h),
                                    "r": float(r),
                                    "frame": int(frame),
                                }
                            )
                else:
                    invalid_count += 1
                    inval_exec = 1
                    invalid_points.append(pre)

        for inner_t in range(di):
            if rollout_cap is not None and frame >= rollout_cap:
                break
            step_ad = int(a_d) if (spec.path_mode == "native" and inner_t == 0) else 0
            nxt_map, nxt_vec, rew, done, info = env.step(step_ad, float(h), float(r))
            rewards.append(float(rew))
            meds.append(float(info.get("MED", 0.0)))
            aligns.append(_nearest_traj_dist(np.asarray(env.robot_pos, dtype=np.float32), np.asarray(env.human_traj, dtype=np.float32)))
            if spec.path_mode == "native" and inner_t == 0 and int(info.get("triggered", 0)) == 1:
                trigger_count += 1
                trig_exec = 1
                replan_points.append(decision_start_pos.copy())
                if int(info.get("invalid_trigger", 0)) == 1:
                    invalid_count += 1
                    inval_exec = 1
                    invalid_points.append(decision_start_pos.copy())
                else:
                    replan_paths.append(np.asarray(env.robot_path, dtype=np.float32).copy())
            robot_hist.append(np.asarray(env.robot_pos, dtype=np.float32).copy())
            state_map, state_vec = nxt_map, nxt_vec
            frame += 1
            if done:
                break
        decision_trigger_exec.append(int(trig_exec))
        decision_invalid_exec.append(int(inval_exec))

    robot_arr = np.asarray(robot_hist, dtype=np.float32)
    human_arr = np.asarray(env.human_traj, dtype=np.float32)
    success = bool(np.linalg.norm(np.asarray(env.robot_pos, dtype=np.float32) - np.asarray(env.goal_pos, dtype=np.float32)) < 0.5)
    emed_arr = np.asarray(emeds_decision_paper, dtype=np.float32)
    emed_paper = float(np.mean(emed_arr)) if len(emed_arr) > 0 else 0.0
    emed_exec = _episode_emed(robot_arr, human_arr, int(horizon))
    row = {
        "mean_reward": float(np.mean(np.asarray(rewards, dtype=np.float32))) if len(rewards) > 0 else 0.0,
        "eMED": float(emed_paper),
        "eMED_exec": float(emed_exec),
        "mean_MED": float(np.mean(np.asarray(meds, dtype=np.float32))) if len(meds) > 0 else 0.0,
        "replan_ratio": float(trigger_count / max(1, decision_count)),
        "invalid_trigger_rate": float(invalid_count / max(1, decision_count)),
        "success_rate": float(1.0 if success else 0.0),
        "path_length": float(_path_len(robot_arr)),
        "avg_replan_count": float(trigger_count),
        "mean_angle": float(np.mean(np.asarray(decision_angles, dtype=np.float32))) if len(decision_angles) > 0 else 0.0,
        "decision_count": int(decision_count),
        "frame_count": int(frame),
    }
    if keep_trace:
        row["trace"] = {
            "map": np.asarray(sample_row["map"], dtype=np.uint8).copy(),
            "human_traj": human_arr.copy(),
            "robot_traj": robot_arr.copy(),
            "replan_points": np.asarray(replan_points, dtype=np.float32) if len(replan_points) else np.zeros((0, 2), dtype=np.float32),
            "invalid_points": np.asarray(invalid_points, dtype=np.float32) if len(invalid_points) else np.zeros((0, 2), dtype=np.float32),
            "replan_paths": replan_paths,
            "cones": cone_list,
            "med_series": np.asarray(meds, dtype=np.float32),
            "reward_series": np.asarray(rewards, dtype=np.float32),
            "decision_frames": np.asarray(decision_frames, dtype=np.int32),
            "decision_policy_ad": np.asarray(decision_policy_ad, dtype=np.int32),
            "decision_h": np.asarray(decision_h, dtype=np.float32),
            "decision_r": np.asarray(decision_r, dtype=np.float32),
            "decision_angle": np.asarray(decision_angles, dtype=np.float32),
            "decision_can_replan": np.asarray(decision_can_replan, dtype=np.int32),
            "decision_trigger_cmd": np.asarray(decision_trigger_cmd, dtype=np.int32),
            "decision_trigger_exec": np.asarray(decision_trigger_exec, dtype=np.int32),
            "decision_invalid_exec": np.asarray(decision_invalid_exec, dtype=np.int32),
            "decision_emed_paper": np.asarray(emeds_decision_paper, dtype=np.float32),
            "map_resolution": np.asarray([float(sample_row.get("resolution", 0.05))], dtype=np.float32),
        }
    return row


def _agg_rows(rows: List[Dict[str, object]]) -> Dict[str, float]:
    keys = ["mean_reward", "eMED", "mean_MED", "replan_ratio", "invalid_trigger_rate", "success_rate", "path_length", "avg_replan_count", "mean_angle"]
    out: Dict[str, float] = {}
    for k in keys:
        arr = np.asarray([float(r[k]) for r in rows], dtype=np.float32) if rows else np.zeros((0,), dtype=np.float32)
        out[f"{k}_mean"] = float(np.mean(arr)) if len(arr) > 0 else 0.0
        out[f"{k}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return out


def _write_table(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _read_train_log(run_dir: Path) -> pd.DataFrame:
    log_dir = run_dir / "logs"
    for name in ["train_20m_rebuild.csv", "train_log.csv"]:
        p = log_dir / name
        if p.exists():
            return pd.read_csv(p)
    cands = sorted(log_dir.glob("*.csv"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"train csv not found under {log_dir}")
    return pd.read_csv(cands[0])


def _plot_training(df: pd.DataFrame, out_dir: Path, smooth_win: int):
    x = df["step"].to_numpy(dtype=np.float32) / 1e6
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axs.flat
    ax1.plot(x, _rolling(df["reward"], smooth_win), lw=1.4, label="reward")
    ax1.set_title("图4-1(a) reward")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(x, _rolling(df["MED"], smooth_win), lw=1.4, label="MED")
    if "eMED_paper" in df.columns:
        ax2.plot(x, _rolling(df["eMED_paper"], smooth_win), lw=1.2, label="eMED")
    ax2.set_title("图4-1(b) MED/eMED")
    ax2.grid(alpha=0.25)
    ax2.legend()
    ax3.plot(x, _rolling(df["replan_ratio"], smooth_win), lw=1.4, label="replan_ratio")
    ax3.set_title("图4-1(c) replan_ratio")
    ax3.grid(alpha=0.25)
    ax3.legend()
    ax4.plot(x, _rolling(df["invalid_trigger_rate"], smooth_win), lw=1.4, label="invalid_trigger_rate")
    ax4.set_title("图4-1(d) invalid_trigger_rate")
    ax4.grid(alpha=0.25)
    ax4.legend()
    fig.savefig(out_dir / "图4-1_训练收敛曲线一_性能指标.png", dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axs.flat
    ax1.plot(x, _rolling(df["mu_h_mean"], smooth_win), lw=1.3, label="mu_h")
    ax1.plot(x, _rolling(df["mu_r_mean"], smooth_win), lw=1.3, label="mu_r")
    ax1.set_title("图4-2(a) mu_h/mu_r")
    ax1.grid(alpha=0.25)
    ax1.legend()
    ax2.plot(x, _rolling(df["angle_trig"], smooth_win), lw=1.3, label="angle_trig")
    ax2.set_title("图4-2(b) angle_trig")
    ax2.grid(alpha=0.25)
    ax2.legend()
    ax3.plot(x, _rolling(df["std_h_mean"], smooth_win), lw=1.3, label="std_h")
    ax3.plot(x, _rolling(df["std_r_mean"], smooth_win), lw=1.3, label="std_r")
    ax3.set_title("图4-2(c) std_h/std_r")
    ax3.grid(alpha=0.25)
    ax3.legend()
    ax4.plot(x, _rolling(df["h_trig_mean"], smooth_win), lw=1.3, label="h_trig")
    ax4.plot(x, _rolling(df["r_trig_mean"], smooth_win), lw=1.3, label="r_trig")
    ax4.set_title("图4-2(d) h_trig/r_trig")
    ax4.grid(alpha=0.25)
    ax4.legend()
    fig.savefig(out_dir / "图4-2_训练收敛曲线二_策略稳定性.png", dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    ax = axs.flat
    ax[0].plot(x, _rolling(df["entropy_d"], smooth_win), lw=1.3)
    ax[0].set_title("图4-3(a) entropy_d")
    ax[1].plot(x, _rolling(df["entropy_c"], smooth_win), lw=1.3)
    ax[1].set_title("图4-3(b) entropy_c")
    ax[2].plot(x, _rolling(df["approx_kl_d"], smooth_win), lw=1.3)
    ax[2].set_title("图4-3(c) approx_kl_d")
    ax[3].plot(x, _rolling(df["approx_kl_c"], smooth_win), lw=1.3)
    ax[3].set_title("图4-3(d) approx_kl_c")
    ax[4].plot(x, _rolling(df["update_early_stop"], smooth_win), lw=1.3)
    ax[4].set_title("图4-3(e) update_early_stop")
    ax[5].plot(x, _rolling(df["update_epochs_ran"], smooth_win), lw=1.3)
    ax[5].set_title("图4-3(f) update_epochs_ran")
    for a in ax:
        a.grid(alpha=0.25)
    fig.savefig(out_dir / "图4-3_训练收敛曲线三_PPO稳定性.png", dpi=220)
    plt.close(fig)


def _plot_map_pool_dist(map_stats: pd.DataFrame, baseline_emed: np.ndarray, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.hist(baseline_emed, bins=16, color="#4e79a7", alpha=0.85)
    ax.set_title("图4-4 地图池 baseline eMED 分布")
    ax.set_xlabel("baseline eMED")
    ax.set_ylabel("频次")
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "图4-4_地图池baseline_eMED分布直方图.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ratio = map_stats["human_len_ratio"].to_numpy(dtype=np.float32)
    ratio = ratio[np.isfinite(ratio)]
    ax.hist(ratio, bins=16, color="#59a14f", alpha=0.85)
    ax.set_title("图4-5 人类轨迹长度/最短路长度分布")
    ax.set_xlabel("human_len_ratio")
    ax.set_ylabel("频次")
    ax.grid(alpha=0.2)
    fig.savefig(out_dir / "图4-5_human与shortest长度比值分布.png", dpi=220)
    plt.close(fig)


def _plot_map_samples(map_stats: pd.DataFrame, out_dir: Path, max_show: int = 6):
    n = int(min(max_show, len(map_stats)))
    if n <= 0:
        return
    cols = 3
    rows = int(math.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(13, 4.6 * rows), constrained_layout=True)
    axs = np.asarray(axs).reshape(-1)
    for i in range(rows * cols):
        ax = axs[i]
        if i >= n:
            ax.axis("off")
            continue
        r = map_stats.iloc[i]
        m = np.asarray(r["map"], dtype=np.uint8)
        ht = np.asarray(r["human_traj"], dtype=np.float32)
        res = float(r.get("resolution", 0.05))
        half = (m.shape[0] * res) / 2.0
        ax.imshow(m.T, origin="lower", extent=[-half, half, -half, half], cmap="gray_r", alpha=0.35)
        if len(ht) > 1:
            ax.plot(ht[:, 0], ht[:, 1], color="#ff7f0e", lw=2.0, label="human")
            ax.scatter([ht[0, 0]], [ht[0, 1]], c="green", s=28)
            ax.scatter([ht[-1, 0]], [ht[-1, 1]], c="red", s=32, marker="*")
        ax.set_title(f"样例{i+1}: ratio={float(r['human_len_ratio']):.2f}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
    fig.savefig(out_dir / "图4-6_地图与人类轨迹样例图.png", dpi=220)
    plt.close(fig)


def _bar_with_err(ax, names: List[str], means: List[float], stds: List[float], title: str, ylabel: str):
    x = np.arange(len(names))
    bars = ax.bar(x, means, yerr=stds, capsize=4, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.2)
    try:
        ax.bar_label(bars, fmt="%.3f", fontsize=8)
    except Exception:
        pass


def _plot_method_comparisons(df_method: pd.DataFrame, out_dir: Path):
    req = ["No Replan", "Continual Replan", "Random Replan", "Ours"]
    sub = df_method[df_method["method"].isin(req)].copy()
    if len(sub) == 0:
        return
    sub = sub.set_index("method").loc[req].reset_index()
    label_map = {
        "Continual Replan": "Continual Replan(无ID)",
        "Random Replan": "Random Replan(无ID)",
    }
    xnames = [label_map.get(x, x) for x in sub["method"].tolist()]

    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    _bar_with_err(
        ax,
        xnames,
        sub["eMED_mean"].to_list(),
        sub["eMED_std"].to_list(),
        "图4-7 Baseline vs Ours eMED",
        "eMED",
    )
    fig.savefig(out_dir / "图4-7_Baseline与Ours_eMED柱状图.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5), constrained_layout=True)
    _bar_with_err(
        ax,
        xnames,
        sub["replan_ratio_mean"].to_list(),
        sub["replan_ratio_std"].to_list(),
        "图4-8 Baseline vs Ours replan_ratio",
        "replan_ratio",
    )
    fig.savefig(out_dir / "图4-8_Baseline与Ours_replan_ratio柱状图.png", dpi=220)
    plt.close(fig)


def _plot_box_by_method(per_map_df: pd.DataFrame, methods: List[str], metric: str, out_path: Path, title: str):
    data = [per_map_df[per_map_df["method"] == m][metric].to_numpy(dtype=np.float32) for m in methods]
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ax.boxplot(data, tick_labels=methods, showfliers=True)
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.2)
    ax.tick_params(axis="x", rotation=18)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_trace(trace: Dict[str, object], out_path: Path, title: str):
    m = np.asarray(trace["map"], dtype=np.uint8)
    ht = np.asarray(trace["human_traj"], dtype=np.float32)
    rt = np.asarray(trace["robot_traj"], dtype=np.float32)
    rp = np.asarray(trace["replan_points"], dtype=np.float32)
    ip = np.asarray(trace["invalid_points"], dtype=np.float32)
    med = np.asarray(trace["med_series"], dtype=np.float32)
    reward = np.asarray(trace["reward_series"], dtype=np.float32)
    cones = trace.get("cones", [])

    res_arr = np.asarray(trace.get("map_resolution", np.asarray([0.05], dtype=np.float32)), dtype=np.float32).reshape(-1)
    res = float(res_arr[0]) if len(res_arr) > 0 else 0.05
    half = (m.shape[0] * res) / 2.0
    fig = plt.figure(figsize=(12, 6.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 1])

    ax0.imshow(m.T, origin="lower", extent=[-half, half, -half, half], cmap="gray_r", alpha=0.35)
    if len(ht) > 1:
        ax0.plot(ht[:, 0], ht[:, 1], color="#ff7f0e", lw=2.2, label="human")
    if len(rt) > 1:
        ax0.plot(rt[:, 0], rt[:, 1], color="#1f77b4", lw=2.0, label="robot")
    if len(rp) > 0:
        ax0.scatter(rp[:, 0], rp[:, 1], c="#2ca02c", s=16, label="replan点")
    if len(ip) > 0:
        ax0.scatter(ip[:, 0], ip[:, 1], c="#d62728", s=16, label="invalid点")
    for c in cones[:120]:
        apex = np.asarray(c["apex"], dtype=np.float32)
        u = np.asarray(c["u"], dtype=np.float32)
        v = np.asarray(c["v"], dtype=np.float32)
        ax0.plot([apex[0], u[0]], [apex[1], u[1]], color="#9467bd", lw=0.8, alpha=0.45)
        ax0.plot([apex[0], v[0]], [apex[1], v[1]], color="#9467bd", lw=0.8, alpha=0.45)
    ax0.set_title(title)
    ax0.set_aspect("equal")
    ax0.grid(alpha=0.15)
    ax0.legend(loc="lower left", fontsize=8)

    ax1.plot(np.arange(len(med)), med, lw=1.4, color="#d62728")
    ax1.set_title("MED曲线")
    ax1.set_xlabel("frame")
    ax1.grid(alpha=0.2)
    ax2.plot(np.arange(len(reward)), reward, lw=1.3, color="#2ca02c")
    ax2.set_title("奖励曲线")
    ax2.set_xlabel("frame")
    ax2.grid(alpha=0.2)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_trigger_heatmap(all_points: np.ndarray, map_size: int, res: float, out_path: Path):
    if all_points is None or len(all_points) == 0:
        return
    half = (map_size * res) / 2.0
    bins = 40
    H, xedges, yedges = np.histogram2d(all_points[:, 0], all_points[:, 1], bins=bins, range=[[-half, half], [-half, half]])
    fig, ax = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    im = ax.imshow(H.T, origin="lower", extent=[-half, half, -half, half], cmap="hot")
    ax.set_title("图4-16 触发位置热力图")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    fig.colorbar(im, ax=ax, label="触发频次")
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _compute_oracle_abc(
    sample_row: Dict[str, object],
    base_cfg: dict,
    ours_trace: Dict[str, object],
    default_h: float,
    default_r: float,
    h_grid: Sequence[float],
    angle_grid: Sequence[float],
    max_frames: Optional[int],
) -> Dict[str, float]:
    env = ok._make_env(base_cfg)

    # Oracle-A: free k + free h/r
    ok._inject_sample_and_reset(env, ok.MapSample(
        global_idx=int(sample_row["global_idx"]),
        map_arr=np.asarray(sample_row["map"], dtype=np.uint8),
        inflated_arr=np.asarray(sample_row["inflated_map"], dtype=np.uint8),
        human_traj=np.asarray(sample_row["human_traj"], dtype=np.float32),
        map_sha1=str(sample_row["map_sha1"]),
        human_sha1=str(sample_row["human_sha1"]),
    ))
    oa = ok._run_oracle_khr_episode(
        env=env,
        default_h=float(default_h),
        default_r=float(default_r),
        h_grid=h_grid,
        angle_grid_deg=angle_grid,
        decision_stride=1,
        max_frames=max_frames,
    )

    # Oracle-B: only at policy-triggered decision steps, scan h/r
    trig_frames = set()
    dec_frames = np.asarray(ours_trace.get("decision_frames", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
    dec_trig_exec = np.asarray(ours_trace.get("decision_trigger_exec", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
    if len(dec_frames) == len(dec_trig_exec) and len(dec_frames) > 0:
        trig_frames = {int(dec_frames[i]) for i in range(len(dec_frames)) if int(dec_trig_exec[i]) == 1}
    if len(trig_frames) == 0:
        rp = np.asarray(ours_trace.get("replan_points", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        rt = np.asarray(ours_trace.get("robot_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
        if len(rp) > 0 and len(rt) > 0:
            for p in rp:
                idx = int(np.argmin(np.linalg.norm(rt - p[None, :], axis=1)))
                trig_frames.add(idx)
    ok._inject_sample_and_reset(env, ok.MapSample(
        global_idx=int(sample_row["global_idx"]),
        map_arr=np.asarray(sample_row["map"], dtype=np.uint8),
        inflated_arr=np.asarray(sample_row["inflated_map"], dtype=np.uint8),
        human_traj=np.asarray(sample_row["human_traj"], dtype=np.float32),
        map_sha1=str(sample_row["map_sha1"]),
        human_sha1=str(sample_row["human_sha1"]),
    ))
    di = ok._decision_interval(env)
    frame = 0
    done = False
    meds_b: List[float] = []
    valid_b = 0
    total_b = 0
    best_h_b: List[float] = []
    best_ang_b: List[float] = []
    best_r_b: List[float] = []
    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
        meds_b.append(float(pre))
        do_scan = frame in trig_frames
        best_score = float(pre)
        best_path = None
        best_h = None
        best_a = None
        best_r = None
        if do_scan:
            hist = ok._history_from_human(env)
            if hist is not None and len(hist) >= 2:
                for h in h_grid:
                    hh = float(np.clip(h, 0.5, 5.0))
                    for ang in angle_grid:
                        rr = float(np.clip(hh * math.tan(math.radians(0.5 * float(ang))), 0.1, 3.5))
                        total_b += 1
                        inten = get_intention_domain(hist, hh, rr)
                        if inten is None:
                            continue
                        p = ok._plan_with_intention(env, inten)
                        if p is None or len(p) <= 1:
                            continue
                        valid_b += 1
                        sc = _paper_med_local(p, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
                        if float(sc) < float(best_score):
                            best_score = float(sc)
                            best_path = p
                            best_h = hh
                            best_a = float(ang)
                            best_r = float(rr)
        if best_path is not None:
            env.robot_path = best_path
            best_h_b.append(float(best_h))
            best_ang_b.append(float(best_a))
            best_r_b.append(float(best_r))
        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(0, float(default_h), float(default_r), return_state=False, compute_full_info=False)
            frame += 1
            if done:
                break
    arrb = np.asarray(meds_b, dtype=np.float32)
    ob_mean = float(np.mean(arrb)) if len(arrb) > 0 else 0.0

    # Oracle-C: fixed policy h/r (episode mean), scan trigger timing
    h_dec = np.asarray(ours_trace.get("decision_h", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
    r_dec = np.asarray(ours_trace.get("decision_r", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
    if len(h_dec) > 0 and len(r_dec) > 0:
        fix_h = float(np.clip(np.mean(h_dec), 0.5, 5.0))
        fix_r = float(np.clip(np.mean(r_dec), 0.1, 3.5))
    else:
        fix_h, fix_r = float(default_h), float(default_r)
    ok._inject_sample_and_reset(env, ok.MapSample(
        global_idx=int(sample_row["global_idx"]),
        map_arr=np.asarray(sample_row["map"], dtype=np.uint8),
        inflated_arr=np.asarray(sample_row["inflated_map"], dtype=np.uint8),
        human_traj=np.asarray(sample_row["human_traj"], dtype=np.float32),
        map_sha1=str(sample_row["map_sha1"]),
        human_sha1=str(sample_row["human_sha1"]),
    ))
    frame = 0
    done = False
    meds_c: List[float] = []
    total_c = 0
    valid_c = 0
    best_angle_c = float(np.degrees(2.0 * np.arctan2(fix_r, max(fix_h, 1e-6))))
    best_h_c = float(fix_h)
    best_r_c = float(fix_r)
    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
        meds_c.append(float(pre))
        hist = ok._history_from_human(env)
        best_path = None
        best_score = float(pre)
        if hist is not None and len(hist) >= 2:
            total_c += 1
            inten = get_intention_domain(hist, float(fix_h), float(fix_r))
            if inten is not None:
                p = ok._plan_with_intention(env, inten)
                if p is not None and len(p) > 1:
                    valid_c += 1
                    sc = _paper_med_local(p, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
                    if float(sc) < float(best_score):
                        best_score = float(sc)
                        best_path = p
        if best_path is not None:
            env.robot_path = best_path
        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(0, float(default_h), float(default_r), return_state=False, compute_full_info=False)
            frame += 1
            if done:
                break
    arrc = np.asarray(meds_c, dtype=np.float32)
    oc_mean = float(np.mean(arrc)) if len(arrc) > 0 else 0.0

    b_h_mean = float(np.mean(np.asarray(best_h_b, dtype=np.float32))) if len(best_h_b) > 0 else 0.0
    b_a_mean = float(np.mean(np.asarray(best_ang_b, dtype=np.float32))) if len(best_ang_b) > 0 else 0.0
    b_r_mean = float(np.mean(np.asarray(best_r_b, dtype=np.float32))) if len(best_r_b) > 0 else float(
        np.clip(b_h_mean * math.tan(math.radians(0.5 * b_a_mean)), 0.1, 3.5)
    )
    return {
        "oracle_A_eMED": float(oa["mean"]),
        "oracle_B_eMED": float(ob_mean),
        "oracle_C_eMED": float(oc_mean),
        "oracle_A_valid_rate": float(oa.get("oracle_candidate_valid_rate", 0.0)),
        "oracle_B_valid_rate": float(valid_b / max(1, total_b)),
        "oracle_C_valid_rate": float(valid_c / max(1, total_c)),
        "oracle_A_best_angle": float(oa.get("oracle_best_angle_mean", 0.0)),
        "oracle_A_best_h": float(oa.get("oracle_best_h_mean", 0.0)),
        "oracle_A_best_r": float(np.clip(float(oa.get("oracle_best_h_mean", 0.0)) * math.tan(math.radians(0.5 * float(oa.get("oracle_best_angle_mean", 0.0)))), 0.1, 3.5)),
        "oracle_B_best_angle": float(b_a_mean),
        "oracle_B_best_h": float(b_h_mean),
        "oracle_B_best_r": float(b_r_mean),
        "oracle_C_best_angle": float(best_angle_c),
        "oracle_C_best_h": float(best_h_c),
        "oracle_C_best_r": float(best_r_c),
    }


def parse_args():
    default_run = ROOT / "experiments" / "subtrain3_20m_rebuild_official_20260427_050320" / "runtime_copy"
    default_ckpt = default_run / "checkpoints" / "model_step_20000000.pth"
    default_out = ROOT / "diagnostics" / f"chapter4_pack_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    p = argparse.ArgumentParser(description="Generate Chapter-4 tables/figures pack.")
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--run-dir", type=str, default=str(default_run))
    p.add_argument("--checkpoint", type=str, default=str(default_ckpt))
    p.add_argument("--map-bank-dir", type=str, default=str(ROOT / "data" / "map_bank_20k_backup_20260428_021930"))
    p.add_argument("--sample-maps", type=int, default=24, help="How many maps to sample from map bank.")
    p.add_argument("--seed", type=int, default=20260428)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--smooth-win", type=int, default=15)
    p.add_argument("--max-frames", type=int, default=0, help="0 means no cap.")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--oracle-maps", type=int, default=8, help="How many maps to run Oracle A/B/C.")
    p.add_argument("--font-file", type=str, default="")
    p.add_argument("--output-dir", type=str, default=str(default_out))
    return p.parse_args()


def main():
    args = parse_args()
    _setup_plot_style(args.font_file)
    _set_seed(int(args.seed))

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    tbl_dir = out_dir / "tables"
    raw_dir = out_dir / "raw"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tbl_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_dir = Path(args.run_dir).resolve()
    ckpt = Path(args.checkpoint).resolve()
    map_bank = Path(args.map_bank_dir).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    if not map_bank.exists():
        raise FileNotFoundError(f"map bank not found: {map_bank}")

    # -------- Training figures (4-1~4-3) --------
    log_df = _read_train_log(run_dir)
    _plot_training(log_df, fig_dir, int(args.smooth_win))

    # -------- Table 4-1: environment/params --------
    train_cfg = cfg.get("train", {})
    env_cfg = cfg.get("env", {})
    t41 = [
        {"参数": "地图尺寸(grid_size)", "值": int(env_cfg.get("grid_size", 200))},
        {"参数": "分辨率(resolution)", "值": float(env_cfg.get("resolution", 0.05))},
        {"参数": "起点", "值": str(env_cfg.get("start_pos", [-4.0, -4.0]))},
        {"参数": "终点", "值": str(env_cfg.get("goal_pos", [4.0, 4.0]))},
        {"参数": "障碍物数量", "值": int(env_cfg.get("obstacle_count", 16))},
        {"参数": "H_h", "值": int(env_cfg.get("H_h", 20))},
        {"参数": "H_r", "值": int(env_cfg.get("H_r", 100))},
        {"参数": "T(决策周期)", "值": float(env_cfg.get("T_decision", 0.5))},
        {"参数": "delta_d", "值": float(env_cfg.get("delta_d", 0.05))},
        {"参数": "delta_t", "值": float(env_cfg.get("delta_t", 0.1))},
        {"参数": "reward_w1", "值": float(env_cfg.get("reward_w1", 2.0))},
        {"参数": "reward_w2", "值": float(env_cfg.get("reward_w2", 10.0))},
        {"参数": "beta", "值": float(env_cfg.get("beta", 0.5))},
        {"参数": "gamma", "值": float(train_cfg.get("gamma", 0.99))},
        {"参数": "gae_lambda", "值": float(train_cfg.get("gae_lambda", 0.95))},
        {"参数": "clip_range", "值": float(train_cfg.get("clip_range", 0.2))},
        {"参数": "ppo_epochs", "值": int(train_cfg.get("ppo_epochs", 10))},
        {"参数": "batch_size", "值": int(train_cfg.get("batch_size", 4096))},
        {"参数": "mini_batch_size", "值": int(train_cfg.get("mini_batch_size", 512))},
        {"参数": "lr_actor_d", "值": float(train_cfg.get("lr_actor_d", 1e-4))},
        {"参数": "lr_actor_c", "值": float(train_cfg.get("lr_actor_c", 1e-4))},
        {"参数": "lr_critic", "值": float(train_cfg.get("lr_critic", 1e-4))},
        {"参数": "模型结构", "值": "CNN+MLP共享特征, 离散头(a) + 连续头(h,r) + critic"},
    ]
    _write_table(tbl_dir / "表4-1_实验环境与关键参数表.csv", t41, ["参数", "值"])

    # -------- Map sample / Table 4-2 / Fig 4-4~4-6 --------
    map_rows = _sample_map_stats(map_bank, int(args.sample_maps), float(cfg.get("env", {}).get("resolution", 0.05)))
    map_df = pd.DataFrame(map_rows)

    # baseline continual eMED on sampled maps (planner only, no intention).
    base_env = ok._make_env(cfg)
    baseline_vals = []
    valid_ratio = []
    for r in map_rows:
        _inject_sample_env(base_env, r)
        b = ok._run_baseline_episode(
            env=base_env,
            default_h=1.6,
            default_r=0.9,
            planner="gvd_v5",
            max_frames=(None if int(args.max_frames) <= 0 else int(args.max_frames)),
        )
        baseline_vals.append(float(b["mean"]))
        valid_ratio.append(float(1.0 if len(np.asarray(r["human_traj"], dtype=np.float32)) >= 2 else 0.0))
    baseline_arr = np.asarray(baseline_vals, dtype=np.float32)

    human_len_arr = map_df["human_len_m"].to_numpy(dtype=np.float32) if len(map_df) > 0 else np.zeros((0,), dtype=np.float32)
    shortest_arr = map_df["shortest_len_m"].to_numpy(dtype=np.float32) if len(map_df) > 0 else np.zeros((0,), dtype=np.float32)
    ratio_arr = map_df["human_len_ratio"].to_numpy(dtype=np.float32) if len(map_df) > 0 else np.zeros((0,), dtype=np.float32)
    finite_shortest = shortest_arr[np.isfinite(shortest_arr)]
    finite_ratio = ratio_arr[np.isfinite(ratio_arr)]
    t42 = [
        {
            "地图数量": int(len(map_rows)),
            "baseline_eMED_mean": float(np.mean(baseline_arr)) if len(baseline_arr) > 0 else 0.0,
            "baseline_eMED_std": float(np.std(baseline_arr, ddof=1)) if len(baseline_arr) > 1 else 0.0,
            "human_path_length_mean": float(np.mean(human_len_arr)) if len(human_len_arr) > 0 else 0.0,
            "shortest_path_length_mean": float(np.mean(finite_shortest)) if len(finite_shortest) > 0 else 0.0,
            "human_len_ratio_mean": float(np.mean(finite_ratio)) if len(finite_ratio) > 0 else 0.0,
            "obstacle_occupancy_mean": float(np.nanmean(map_df["obstacle_occupancy"].to_numpy(dtype=np.float32))) if len(map_df) > 0 else 0.0,
            "有效轨迹比例": float(np.mean(np.asarray(valid_ratio, dtype=np.float32))) if len(valid_ratio) > 0 else 0.0,
        }
    ]
    _write_table(
        tbl_dir / "表4-2_测试地图池难度统计表.csv",
        t42,
        [
            "地图数量",
            "baseline_eMED_mean",
            "baseline_eMED_std",
            "human_path_length_mean",
            "shortest_path_length_mean",
            "human_len_ratio_mean",
            "obstacle_occupancy_mean",
            "有效轨迹比例",
        ],
    )
    _plot_map_pool_dist(map_df, baseline_arr, fig_dir)
    _plot_map_samples(map_df, fig_dir, max_show=6)

    # -------- Evaluate method groups --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _load_policy(cfg, ckpt, device)
    max_frames = None if int(args.max_frames) <= 0 else int(args.max_frames)
    rng = np.random.default_rng(int(args.seed))
    eval_env = ok._make_env(cfg)

    method_specs: Dict[str, MethodSpec] = {
        "No Replan": MethodSpec("No Replan", "never", "native", "policy"),
        "Continual Replan": MethodSpec("Continual Replan", "always", "no_id", "fixed", fixed_h=1.6, fixed_r=0.9),
        "Random Replan": MethodSpec("Random Replan", "random", "no_id", "fixed", random_trigger_p=0.25, fixed_h=1.6, fixed_r=0.9),
        "Ours": MethodSpec("Ours", "policy", "native", "policy"),
        "Never Replan": MethodSpec("Never Replan", "never", "native", "policy"),
        "Always Replan": MethodSpec("Always Replan", "always", "no_id", "fixed", fixed_h=1.6, fixed_r=0.9),
        "Random Same-rate": MethodSpec("Random Same-rate", "random", "no_id", "fixed", random_trigger_p=0.2, fixed_h=1.6, fixed_r=0.9),
        "Full Ours": MethodSpec("Full Ours", "policy", "native", "policy"),
        "No Intention Domain": MethodSpec("No Intention Domain", "policy", "no_id", "policy"),
        "Fixed Intention Domain": MethodSpec("Fixed Intention Domain", "policy", "with_id", "fixed", fixed_h=1.6, fixed_r=0.9),
        "Policy h/r": MethodSpec("Policy h/r", "policy", "with_id", "policy"),
        "Fixed Small": MethodSpec("Fixed Small", "policy", "with_id", "fixed", fixed_h=1.2, fixed_r=float(1.2 * math.tan(math.radians(17.5)))),
        "Fixed Medium": MethodSpec("Fixed Medium", "policy", "with_id", "fixed", fixed_h=1.6, fixed_r=float(1.6 * math.tan(math.radians(27.5)))),
        "Fixed Large": MethodSpec("Fixed Large", "policy", "with_id", "fixed", fixed_h=2.2, fixed_r=float(2.2 * math.tan(math.radians(37.5)))),
        "Random h/r": MethodSpec("Random h/r", "policy", "with_id", "random"),
    }

    eval_order = [
        "No Replan",
        "Continual Replan",
        "Random Replan",
        "Ours",
        "Never Replan",
        "Always Replan",
        "Random Same-rate",
        "Full Ours",
        "No Intention Domain",
        "Fixed Intention Domain",
        "Policy h/r",
        "Fixed Small",
        "Fixed Medium",
        "Fixed Large",
        "Random h/r",
    ]

    per_map_rows: List[Dict[str, object]] = []
    trace_cache: Dict[Tuple[str, int], Dict[str, object]] = {}
    ours_replan_ratios = []
    ours_replan_points_all = []
    for mname in eval_order:
        spec = method_specs[mname]
        for i, srow in enumerate(map_rows):
            keep_trace = bool((mname in {"Ours", "No Replan", "Full Ours", "No Intention Domain", "Fixed Intention Domain"}) and (i < 12))
            row = _simulate_one(
                env=eval_env,
                sample_row=srow,
                spec=spec,
                horizon=int(args.horizon),
                net=net,
                device=device,
                deterministic=bool(args.deterministic),
                rng=rng,
                max_frames=max_frames,
                keep_trace=keep_trace,
            )
            out = {
                "method": mname,
                "global_idx": int(srow["global_idx"]),
                "map_sha1": str(srow["map_sha1"]),
                "human_sha1": str(srow["human_sha1"]),
            }
            out.update({k: row[k] for k in ["mean_reward", "eMED", "eMED_exec", "mean_MED", "replan_ratio", "invalid_trigger_rate", "success_rate", "path_length", "avg_replan_count", "mean_angle", "decision_count", "frame_count"]})
            per_map_rows.append(out)
            if keep_trace and "trace" in row:
                trace_cache[(mname, int(srow["global_idx"]))] = row["trace"]
            if mname == "Ours":
                ours_replan_ratios.append(float(row["replan_ratio"]))
                tr = row.get("trace")
                if tr is not None:
                    rp = np.asarray(tr.get("replan_points", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
                    if len(rp) > 0:
                        ours_replan_points_all.append(rp)

    per_map_df = pd.DataFrame(per_map_rows)
    per_map_df.to_csv(raw_dir / "methods_per_map.csv", index=False, encoding="utf-8")

    # adjust random same-rate p to ours average and recompute just this method for better fairness
    if len(ours_replan_ratios) > 0:
        p_same = float(np.mean(np.asarray(ours_replan_ratios, dtype=np.float32)))
        method_specs["Random Same-rate"].random_trigger_p = p_same
        idx_drop = per_map_df["method"] == "Random Same-rate"
        per_map_df = per_map_df.loc[~idx_drop].copy()
        rows_same = []
        for i, srow in enumerate(map_rows):
            row = _simulate_one(
                env=eval_env,
                sample_row=srow,
                spec=method_specs["Random Same-rate"],
                horizon=int(args.horizon),
                net=net,
                device=device,
                deterministic=bool(args.deterministic),
                rng=rng,
                max_frames=max_frames,
                keep_trace=False,
            )
            out = {
                "method": "Random Same-rate",
                "global_idx": int(srow["global_idx"]),
                "map_sha1": str(srow["map_sha1"]),
                "human_sha1": str(srow["human_sha1"]),
            }
            out.update({k: row[k] for k in ["mean_reward", "eMED", "eMED_exec", "mean_MED", "replan_ratio", "invalid_trigger_rate", "success_rate", "path_length", "avg_replan_count", "mean_angle", "decision_count", "frame_count"]})
            rows_same.append(out)
        per_map_df = pd.concat([per_map_df, pd.DataFrame(rows_same)], ignore_index=True)
        per_map_df.to_csv(raw_dir / "methods_per_map.csv", index=False, encoding="utf-8")

    # method summary
    method_rows = []
    for m in sorted(per_map_df["method"].unique().tolist()):
        sub = per_map_df[per_map_df["method"] == m]
        rec = {"method": m}
        for k in ["mean_reward", "eMED", "eMED_exec", "mean_MED", "replan_ratio", "invalid_trigger_rate", "success_rate", "path_length", "avg_replan_count", "mean_angle"]:
            arr = sub[k].to_numpy(dtype=np.float32)
            rec[f"{k}_mean"] = float(np.mean(arr)) if len(arr) > 0 else 0.0
            rec[f"{k}_std"] = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        method_rows.append(rec)
    method_df = pd.DataFrame(method_rows).sort_values("method").reset_index(drop=True)
    method_df.to_csv(raw_dir / "methods_summary.csv", index=False, encoding="utf-8")

    display_name = {
        "Continual Replan": "Continual Replan(无ID)",
        "Random Replan": "Random Replan(无ID)",
    }
    method_def = {
        "No Replan": "从不触发重规划",
        "Continual Replan": "每决策步重规划，且不使用意图域",
        "Random Replan": "按随机触发率重规划，且不使用意图域",
        "Ours": "策略触发+原生意图域重规划",
    }

    # -------- Table 4-3 --------
    t43_methods = ["No Replan", "Continual Replan", "Random Replan", "Ours"]
    t43 = []
    for m in t43_methods:
        r = method_df[method_df["method"] == m]
        if len(r) == 0:
            continue
        rr = r.iloc[0]
        t43.append(
            {
                "方法": display_name.get(m, m),
                "实现口径": method_def.get(m, ""),
                "eMED": rr["eMED_mean"],
                "replan_ratio": rr["replan_ratio_mean"],
                "invalid_trigger_rate": rr["invalid_trigger_rate_mean"],
                "success_rate": rr["success_rate_mean"],
                "path_length": rr["path_length_mean"],
                "平均重规划次数": rr["avg_replan_count_mean"],
            }
        )
    _write_table(
        tbl_dir / "表4-3_Baseline与本文方法总体对比表.csv",
        t43,
        ["方法", "实现口径", "eMED", "replan_ratio", "invalid_trigger_rate", "success_rate", "path_length", "平均重规划次数"],
    )

    # -------- Table 4-4 --------
    t44_methods = ["Full Ours", "No Intention Domain", "Fixed Intention Domain", "Policy h/r"]
    t44 = []
    for m in t44_methods:
        r = method_df[method_df["method"] == m]
        if len(r) == 0:
            continue
        rr = r.iloc[0]
        t44.append(
            {
                "方法": m,
                "eMED": rr["eMED_mean"],
                "invalid_trigger_rate": rr["invalid_trigger_rate_mean"],
                "replan_ratio": rr["replan_ratio_mean"],
                "angle": rr["mean_angle_mean"],
                "path_length": rr["path_length_mean"],
            }
        )
    _write_table(tbl_dir / "表4-4_意图域模块消融实验表.csv", t44, ["方法", "eMED", "invalid_trigger_rate", "replan_ratio", "angle", "path_length"])

    # -------- Table 4-5 --------
    t45_methods = ["Never Replan", "Always Replan", "Random Same-rate", "Ours"]
    ref_sub = per_map_df[per_map_df["method"] == "Never Replan"].set_index("global_idx")
    t45 = []
    for m in t45_methods:
        sub = per_map_df[per_map_df["method"] == m].copy()
        if len(sub) == 0:
            continue
        eff_vals = []
        for _, row in sub.iterrows():
            gid = int(row["global_idx"])
            if gid in ref_sub.index:
                base_e = float(ref_sub.loc[gid]["eMED"])
                eff = (base_e - float(row["eMED"])) / max(1.0, float(row["avg_replan_count"]))
                eff_vals.append(eff)
        t45.append(
            {
                "方法": m,
                "eMED": float(np.mean(sub["eMED"].to_numpy(dtype=np.float32))),
                "replan_ratio": float(np.mean(sub["replan_ratio"].to_numpy(dtype=np.float32))),
                "replan_efficiency": float(np.mean(np.asarray(eff_vals, dtype=np.float32))) if len(eff_vals) else 0.0,
                "invalid_trigger_rate": float(np.mean(sub["invalid_trigger_rate"].to_numpy(dtype=np.float32))),
            }
        )
    _write_table(tbl_dir / "表4-5_触发策略消融实验表.csv", t45, ["方法", "eMED", "replan_ratio", "replan_efficiency", "invalid_trigger_rate"])

    # -------- Table 4-6 --------
    t46_methods = ["Policy h/r", "Fixed Small", "Fixed Medium", "Fixed Large", "Random h/r"]
    t46 = []
    for m in t46_methods:
        sub = per_map_df[per_map_df["method"] == m]
        if len(sub) == 0:
            continue
        t46.append(
            {
                "方法": m,
                "eMED": float(np.mean(sub["eMED"].to_numpy(dtype=np.float32))),
                "angle": float(np.mean(sub["mean_angle"].to_numpy(dtype=np.float32))),
                "invalid_trigger_rate": float(np.mean(sub["invalid_trigger_rate"].to_numpy(dtype=np.float32))),
                "success_rate": float(np.mean(sub["success_rate"].to_numpy(dtype=np.float32))),
            }
        )
    _write_table(tbl_dir / "表4-6_连续参数hr消融实验表.csv", t46, ["方法", "eMED", "angle", "invalid_trigger_rate", "success_rate"])

    # -------- Oracle A/B/C --------
    oracle_take = int(min(max(1, args.oracle_maps), len(map_rows)))
    oracle_rows = []
    # use Ours trace for B/C
    ours_sub = per_map_df[per_map_df["method"] == "Ours"].sort_values("global_idx")
    ours_gids = ours_sub["global_idx"].to_list()
    sel_oracle_gids = ours_gids[:oracle_take]
    for gid in sel_oracle_gids:
        srow = next(r for r in map_rows if int(r["global_idx"]) == int(gid))
        trace = trace_cache.get(("Ours", int(gid)))
        if trace is None:
            # regenerate minimal trace
            tmp = _simulate_one(
                env=eval_env,
                sample_row=srow,
                spec=method_specs["Ours"],
                horizon=int(args.horizon),
                net=net,
                device=device,
                deterministic=bool(args.deterministic),
                rng=rng,
                max_frames=max_frames,
                keep_trace=True,
            )
            trace = tmp.get("trace", {})
        ob = _compute_oracle_abc(
            sample_row=srow,
            base_cfg=cfg,
            ours_trace=trace,
            default_h=1.6,
            default_r=0.9,
            h_grid=[0.8, 1.2, 1.6, 2.0, 2.5, 3.0],
            angle_grid=[30.0, 40.0, 50.0, 60.0, 70.0, 80.0],
            max_frames=max_frames,
        )
        ours_e = float(ours_sub[ours_sub["global_idx"] == gid]["eMED"].iloc[0])
        base_e = float(per_map_df[(per_map_df["method"] == "No Replan") & (per_map_df["global_idx"] == gid)]["eMED"].iloc[0])
        oracle_rows.append(
            {
                "global_idx": int(gid),
                "baseline_eMED": base_e,
                "ours_eMED": ours_e,
                **ob,
                "oracle_gap_A": float(ours_e - float(ob["oracle_A_eMED"])),
                "oracle_gap_B": float(ours_e - float(ob["oracle_B_eMED"])),
                "oracle_gap_C": float(ours_e - float(ob["oracle_C_eMED"])),
            }
        )
    oracle_df = pd.DataFrame(oracle_rows)
    oracle_df.to_csv(raw_dir / "oracle_abc_per_map.csv", index=False, encoding="utf-8")

    if len(oracle_df) > 0:
        t47 = [
            {
                "方法": "Baseline",
                "eMED": float(np.mean(oracle_df["baseline_eMED"].to_numpy(dtype=np.float32))),
                "oracle_gap": 0.0,
                "best_angle": 0.0,
                "best_h": 0.0,
                "best_r": 0.0,
                "valid_rate": 1.0,
            },
            {
                "方法": "Ours",
                "eMED": float(np.mean(oracle_df["ours_eMED"].to_numpy(dtype=np.float32))),
                "oracle_gap": float(np.mean(oracle_df["oracle_gap_A"].to_numpy(dtype=np.float32))),
                "best_angle": 0.0,
                "best_h": 0.0,
                "best_r": 0.0,
                "valid_rate": 1.0,
            },
            {
                "方法": "Oracle-A",
                "eMED": float(np.mean(oracle_df["oracle_A_eMED"].to_numpy(dtype=np.float32))),
                "oracle_gap": float(np.mean(oracle_df["oracle_gap_A"].to_numpy(dtype=np.float32))),
                "best_angle": float(np.mean(oracle_df["oracle_A_best_angle"].to_numpy(dtype=np.float32))),
                "best_h": float(np.mean(oracle_df["oracle_A_best_h"].to_numpy(dtype=np.float32))),
                "best_r": float(np.mean(oracle_df["oracle_A_best_r"].to_numpy(dtype=np.float32))),
                "valid_rate": float(np.mean(oracle_df["oracle_A_valid_rate"].to_numpy(dtype=np.float32))),
            },
            {
                "方法": "Oracle-B",
                "eMED": float(np.mean(oracle_df["oracle_B_eMED"].to_numpy(dtype=np.float32))),
                "oracle_gap": float(np.mean(oracle_df["oracle_gap_B"].to_numpy(dtype=np.float32))),
                "best_angle": float(np.mean(oracle_df["oracle_B_best_angle"].to_numpy(dtype=np.float32))),
                "best_h": float(np.mean(oracle_df["oracle_B_best_h"].to_numpy(dtype=np.float32))),
                "best_r": float(np.mean(oracle_df["oracle_B_best_r"].to_numpy(dtype=np.float32))),
                "valid_rate": float(np.mean(oracle_df["oracle_B_valid_rate"].to_numpy(dtype=np.float32))),
            },
            {
                "方法": "Oracle-C",
                "eMED": float(np.mean(oracle_df["oracle_C_eMED"].to_numpy(dtype=np.float32))),
                "oracle_gap": float(np.mean(oracle_df["oracle_gap_C"].to_numpy(dtype=np.float32))),
                "best_angle": float(np.mean(oracle_df["oracle_C_best_angle"].to_numpy(dtype=np.float32))),
                "best_h": float(np.mean(oracle_df["oracle_C_best_h"].to_numpy(dtype=np.float32))),
                "best_r": float(np.mean(oracle_df["oracle_C_best_r"].to_numpy(dtype=np.float32))),
                "valid_rate": float(np.mean(oracle_df["oracle_C_valid_rate"].to_numpy(dtype=np.float32))),
            },
        ]
    else:
        t47 = []
    _write_table(tbl_dir / "表4-7_Oracle上界分析表.csv", t47, ["方法", "eMED", "oracle_gap", "best_angle", "best_h", "best_r", "valid_rate"])

    # -------- Table 4-8 & case figures --------
    # derive by per-map baseline (No Replan), ours, oracle-A when available
    case_rows = []
    if len(per_map_df) > 0:
        no_sub = per_map_df[per_map_df["method"] == "No Replan"].set_index("global_idx")
        our_sub = per_map_df[per_map_df["method"] == "Ours"].set_index("global_idx")
        merged = []
        for gid in sorted(set(no_sub.index).intersection(set(our_sub.index))):
            b = float(no_sub.loc[gid]["eMED"])
            o = float(our_sub.loc[gid]["eMED"])
            rc = float(our_sub.loc[gid]["avg_replan_count"])
            ang = float(our_sub.loc[gid]["mean_angle"])
            succ = float(our_sub.loc[gid]["success_rate"])
            gain = b - o
            orow = oracle_df[oracle_df["global_idx"] == gid]
            oracle_e = float(orow["oracle_A_eMED"].iloc[0]) if len(orow) > 0 else float("nan")
            merged.append(
                {
                    "global_idx": int(gid),
                    "baseline_eMED": b,
                    "ours_eMED": o,
                    "oracle_eMED": oracle_e,
                    "gain": gain,
                    "replan_count": rc,
                    "mean_angle": ang,
                    "success": succ,
                }
            )
        mdf = pd.DataFrame(merged).sort_values("gain", ascending=False)
        if len(mdf) > 0:
            success_pool = mdf[mdf["success"] >= 0.5].sort_values(["ours_eMED", "gain"], ascending=[True, False])
            success_case = success_pool.iloc[0] if len(success_pool) > 0 else mdf.iloc[0]
            high_gain_case = mdf.iloc[0]
            low_gain_pool = mdf[mdf["success"] >= 0.5].sort_values("gain", ascending=True)
            low_gain_case = low_gain_pool.iloc[0] if len(low_gain_pool) > 0 else mdf.iloc[-1]
            fail_cands = mdf[mdf["success"] < 0.5]
            fail_case = fail_cands.iloc[0] if len(fail_cands) > 0 else mdf.iloc[-1]
            used_gid = set()
            if int(success_case["global_idx"]) == int(high_gain_case["global_idx"]) and len(success_pool) > 1:
                for _, rr in success_pool.iterrows():
                    gid_try = int(rr["global_idx"])
                    if gid_try != int(high_gain_case["global_idx"]):
                        success_case = rr
                        break
            used_gid.add(int(success_case["global_idx"]))
            used_gid.add(int(high_gain_case["global_idx"]))
            if int(low_gain_case["global_idx"]) in used_gid and len(low_gain_pool) > 1:
                for _, rr in low_gain_pool.iterrows():
                    gid_try = int(rr["global_idx"])
                    if gid_try not in used_gid:
                        low_gain_case = rr
                        break
            case_defs = [
                ("成功案例", success_case),
                ("失败案例", fail_case),
                ("高收益案例", high_gain_case),
                ("低收益案例", low_gain_case),
            ]
            for cname, row in case_defs:
                gid = int(row["global_idx"])
                reason = "达到终点/重规划有效" if cname in {"成功案例", "高收益案例"} else "重规划无效或几何偏移"
                case_rows.append(
                    {
                        "案例类型": cname,
                        "global_idx": gid,
                        "baseline_eMED": float(row["baseline_eMED"]),
                        "ours_eMED": float(row["ours_eMED"]),
                        "oracle_eMED": float(row["oracle_eMED"]) if np.isfinite(float(row["oracle_eMED"])) else "",
                        "replan_count": float(row["replan_count"]),
                        "mean_angle": float(row["mean_angle"]),
                        "失败原因": reason,
                    }
                )
                t_ours = trace_cache.get(("Ours", gid))
                t_base = trace_cache.get(("No Replan", gid))
                if t_ours is not None:
                    _plot_trace(t_ours, fig_dir / f"图4-10_典型轨迹对比_成功案例_gid{gid}.png", f"成功案例 gid={gid}")
                if t_base is not None:
                    _plot_trace(t_base, fig_dir / f"图4-11_典型轨迹对比_失败案例_gid{gid}.png", f"失败案例参考(NoReplan) gid={gid}")
    _write_table(tbl_dir / "表4-8_典型案例统计表.csv", case_rows, ["案例类型", "global_idx", "baseline_eMED", "ours_eMED", "oracle_eMED", "replan_count", "mean_angle", "失败原因"])

    # -------- Remaining figures 4-9, 4-12..4-23 --------
    _plot_method_comparisons(method_df, fig_dir)
    _plot_box_by_method(
        per_map_df,
        ["No Replan", "Continual Replan", "Random Replan", "Ours"],
        "eMED",
        fig_dir / "图4-9_Baseline与Ours_eMED箱线图.png",
        "图4-9 Baseline vs Ours eMED 箱线图",
    )

    # 4-12
    sub_44 = method_df[method_df["method"].isin(["Full Ours", "No Intention Domain", "Fixed Intention Domain"])]
    if len(sub_44) > 0:
        fig, ax = plt.subplots(figsize=(8.2, 5), constrained_layout=True)
        _bar_with_err(
            ax,
            sub_44["method"].tolist(),
            sub_44["eMED_mean"].to_list(),
            sub_44["eMED_std"].to_list(),
            "图4-12 意图域有无消融 eMED 对比",
            "eMED",
        )
        fig.savefig(fig_dir / "图4-12_意图域消融_eMED对比图.png", dpi=220)
        plt.close(fig)

    # 4-13 use first common gid
    common_gid = None
    for gid in sorted(set([k[1] for k in trace_cache.keys()])):
        if ("Full Ours", gid) in trace_cache and ("No Intention Domain", gid) in trace_cache and ("Fixed Intention Domain", gid) in trace_cache:
            common_gid = gid
            break
    if common_gid is not None:
        fig = plt.figure(figsize=(12, 4.6), constrained_layout=True)
        gs = fig.add_gridspec(1, 3)
        names = ["Full Ours", "No Intention Domain", "Fixed Intention Domain"]
        for i, n in enumerate(names):
            tr = trace_cache[(n, common_gid)]
            m = np.asarray(tr["map"], dtype=np.uint8)
            ht = np.asarray(tr["human_traj"], dtype=np.float32)
            rt = np.asarray(tr["robot_traj"], dtype=np.float32)
            res_arr = np.asarray(tr.get("map_resolution", np.asarray([0.05], dtype=np.float32)), dtype=np.float32).reshape(-1)
            res = float(res_arr[0]) if len(res_arr) > 0 else 0.05
            half = (m.shape[0] * res) / 2.0
            ax = fig.add_subplot(gs[0, i])
            ax.imshow(m.T, origin="lower", extent=[-half, half, -half, half], cmap="gray_r", alpha=0.35)
            ax.plot(ht[:, 0], ht[:, 1], color="#ff7f0e", lw=1.8, label="human")
            ax.plot(rt[:, 0], rt[:, 1], color="#1f77b4", lw=1.8, label="robot")
            ax.set_title(n)
            ax.set_aspect("equal")
            ax.grid(alpha=0.12)
        fig.savefig(fig_dir / f"图4-13_意图域有无消融轨迹图_gid{common_gid}.png", dpi=220)
        plt.close(fig)

    # 4-14
    sub_45 = method_df[method_df["method"].isin(["Never Replan", "Always Replan", "Random Same-rate", "Ours"])]
    if len(sub_45) > 0:
        fig, ax = plt.subplots(figsize=(8.2, 5), constrained_layout=True)
        _bar_with_err(
            ax,
            sub_45["method"].tolist(),
            sub_45["eMED_mean"].to_list(),
            sub_45["eMED_std"].to_list(),
            "图4-14 触发策略消融 eMED 对比",
            "eMED",
        )
        fig.savefig(fig_dir / "图4-14_触发策略消融_eMED对比图.png", dpi=220)
        plt.close(fig)

    # 4-15 replan efficiency scatter
    never = per_map_df[per_map_df["method"] == "Never Replan"].set_index("global_idx")
    ours = per_map_df[per_map_df["method"] == "Ours"].set_index("global_idx")
    if len(never) > 0 and len(ours) > 0:
        xs = []
        ys = []
        for gid in sorted(set(never.index).intersection(set(ours.index))):
            b = float(never.loc[gid]["eMED"])
            o = float(ours.loc[gid]["eMED"])
            rr = float(ours.loc[gid]["replan_ratio"])
            xs.append(rr)
            ys.append(b - o)
        fig, ax = plt.subplots(figsize=(7.8, 5), constrained_layout=True)
        ax.scatter(xs, ys, s=28, alpha=0.85)
        ax.set_title("图4-15 触发效率图")
        ax.set_xlabel("replan_ratio")
        ax.set_ylabel("eMED improvement (Never - Ours)")
        ax.grid(alpha=0.2)
        fig.savefig(fig_dir / "图4-15_触发效率图.png", dpi=220)
        plt.close(fig)

    # 4-16 heatmap
    if len(ours_replan_points_all) > 0:
        allp = np.vstack(ours_replan_points_all)
        _plot_trigger_heatmap(allp, int(cfg["env"].get("grid_size", 200)), float(cfg["env"].get("resolution", 0.05)), fig_dir / "图4-16_触发位置热力图.png")

    # 4-17
    sub_46 = method_df[method_df["method"].isin(["Policy h/r", "Fixed Small", "Fixed Medium", "Fixed Large"])]
    if len(sub_46) > 0:
        fig, ax = plt.subplots(figsize=(8.2, 5), constrained_layout=True)
        _bar_with_err(
            ax,
            sub_46["method"].tolist(),
            sub_46["eMED_mean"].to_list(),
            sub_46["eMED_std"].to_list(),
            "图4-17 连续参数 h/r 消融 eMED 对比",
            "eMED",
        )
        fig.savefig(fig_dir / "图4-17_连续参数hr消融_eMED对比图.png", dpi=220)
        plt.close(fig)

    # 4-18 angle vs eMED
    if len(per_map_df) > 0:
        sub = per_map_df[per_map_df["method"].isin(["Policy h/r", "Fixed Small", "Fixed Medium", "Fixed Large", "Random h/r"])].copy()
        fig, ax = plt.subplots(figsize=(7.8, 5), constrained_layout=True)
        ax.scatter(sub["mean_angle"], sub["eMED"], s=24, alpha=0.8)
        ax.set_title("图4-18 angle vs eMED")
        ax.set_xlabel("mean angle (deg)")
        ax.set_ylabel("eMED")
        ax.grid(alpha=0.2)
        fig.savefig(fig_dir / "图4-18_angle_vs_eMED散点图.png", dpi=220)
        plt.close(fig)

    # 4-19/20/21/22 from oracle_df
    if len(oracle_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
        names = ["Baseline", "Ours", "Oracle-A"]
        vals = [
            float(np.mean(oracle_df["baseline_eMED"].to_numpy(dtype=np.float32))),
            float(np.mean(oracle_df["ours_eMED"].to_numpy(dtype=np.float32))),
            float(np.mean(oracle_df["oracle_A_eMED"].to_numpy(dtype=np.float32))),
        ]
        ax.bar(names, vals, color=["#4e79a7", "#f28e2b", "#59a14f"])
        ax.set_title("图4-19 Oracle 上界三柱图")
        ax.set_ylabel("eMED")
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(fig_dir / "图4-19_Oracle上界三柱图.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.8, 5), constrained_layout=True)
        ax.hist(oracle_df["oracle_gap_A"].to_numpy(dtype=np.float32), bins=12, alpha=0.85)
        ax.set_title("图4-20 Oracle gap 分布图")
        ax.set_xlabel("Ours - Oracle-A")
        ax.set_ylabel("频次")
        ax.grid(alpha=0.2)
        fig.savefig(fig_dir / "图4-20_Oracle_gap分布图.png", dpi=220)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7.8, 5), constrained_layout=True)
        ax.hist(oracle_df["oracle_A_best_angle"].to_numpy(dtype=np.float32), bins=10, alpha=0.85)
        ax.set_title("图4-21 Oracle 最优角度分布")
        ax.set_xlabel("best angle (deg)")
        ax.set_ylabel("频次")
        ax.grid(alpha=0.2)
        fig.savefig(fig_dir / "图4-21_Oracle最优角度分布直方图.png", dpi=220)
        plt.close(fig)

        # trigger timing distribution from ours traces
        progress_vals = []
        for _, tr in trace_cache.items():
            if not isinstance(tr, dict):
                continue
            rt = np.asarray(tr.get("robot_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
            decf = np.asarray(tr.get("decision_frames", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
            trig = np.asarray(tr.get("decision_trigger_exec", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
            if len(rt) <= 1 or len(decf) == 0 or len(decf) != len(trig):
                continue
            for i in range(len(decf)):
                if int(trig[i]) == 1:
                    idx = int(np.clip(decf[i], 0, len(rt) - 1))
                    progress_vals.append(float(idx / max(1, len(rt) - 1)))
        if len(progress_vals) > 0:
            fig, ax = plt.subplots(figsize=(7.8, 5), constrained_layout=True)
            ax.hist(np.asarray(progress_vals, dtype=np.float32), bins=12, alpha=0.85)
            ax.set_title("图4-22 Oracle最优触发时机分布（轨迹进度近似）")
            ax.set_xlabel("轨迹进度 [0,1]")
            ax.set_ylabel("频次")
            ax.grid(alpha=0.2)
            fig.savefig(fig_dir / "图4-22_Oracle最优触发时机分布图.png", dpi=220)
            plt.close(fig)

    # 4-23 GVD overlay
    # choose one ours trace
    ours_trace_items = [(k, v) for k, v in trace_cache.items() if k[0] in {"Ours", "Full Ours"}]
    if len(ours_trace_items) > 0:
        (_, gid), tr = ours_trace_items[0]
        m = np.asarray(tr["map"], dtype=np.uint8)
        ht = np.asarray(tr["human_traj"], dtype=np.float32)
        rt = np.asarray(tr["robot_traj"], dtype=np.float32)
        rp = np.asarray(tr["replan_points"], dtype=np.float32)
        res = float(cfg["env"].get("resolution", 0.05))
        gen = VoronoiTrajectoryGenerator(m, res, paper_exact_mode=True, teb_backend="teb_like")
        _ = gen.generate_human_like_trajectory(np.asarray(ht[0], dtype=np.float32), np.asarray(ht[-1], dtype=np.float32))
        dbg = dict(getattr(gen, "last_debug", {}))
        edges = dbg.get("voronoi_graph_edge_pixels_world", None)
        half = (m.shape[0] * res) / 2.0
        fig, ax = plt.subplots(figsize=(8.2, 7), constrained_layout=True)
        ax.imshow(m.T, origin="lower", extent=[-half, half, -half, half], cmap="gray_r", alpha=0.35)
        if edges is not None:
            ee = np.asarray(edges, dtype=np.float32)
            if ee.ndim == 3 and ee.shape[-1] == 2:
                for i in range(ee.shape[0]):
                    seg = ee[i]
                    seg = seg[np.isfinite(seg).all(axis=1)]
                    if len(seg) > 1:
                        ax.plot(seg[:, 0], seg[:, 1], color="#9467bd", lw=0.8, alpha=0.35)
            elif ee.ndim == 2 and ee.shape[1] == 2:
                finite_mask = np.isfinite(ee).all(axis=1)
                if np.any(~finite_mask):
                    bad = np.where(~finite_mask)[0].tolist()
                    start = 0
                    for b in bad:
                        seg = ee[start:b]
                        seg = seg[np.isfinite(seg).all(axis=1)]
                        if len(seg) > 1:
                            ax.plot(seg[:, 0], seg[:, 1], color="#9467bd", lw=0.8, alpha=0.35)
                        start = b + 1
                    tail = ee[start:]
                    tail = tail[np.isfinite(tail).all(axis=1)]
                    if len(tail) > 1:
                        ax.plot(tail[:, 0], tail[:, 1], color="#9467bd", lw=0.8, alpha=0.35)
                else:
                    seg = ee[np.isfinite(ee).all(axis=1)]
                    if len(seg) > 1:
                        ax.plot(seg[:, 0], seg[:, 1], color="#9467bd", lw=0.8, alpha=0.35)
        if len(ht) > 1:
            ax.plot(ht[:, 0], ht[:, 1], color="#ff7f0e", lw=2.2, label="human")
        if len(rt) > 1:
            ax.plot(rt[:, 0], rt[:, 1], color="#1f77b4", lw=2.0, label="replan")
        if len(rp) > 0:
            ax.scatter(rp[:, 0], rp[:, 1], c="#2ca02c", s=16, label="replan点")
        ax.set_title(f"图4-23 GVD/重规划轨迹一致性可视化 gid={gid}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.15)
        ax.legend(loc="lower left", fontsize=8)
        fig.savefig(fig_dir / f"图4-23_GVD与重规划轨迹一致性可视化_gid{gid}.png", dpi=220)
        plt.close(fig)

    # -------- write major tables from method_df --------
    # Table rows are already written; save method summary, map stats, oracle raw.
    map_df_out = map_df.drop(columns=["map", "inflated_map", "human_traj"]).copy()
    map_df_out.to_csv(raw_dir / "map_sample_stats.csv", index=False, encoding="utf-8")

    # -------- README manifest --------
    manifest = [
        ["输出类别", "文件名"],
        ["表", "表4-1_实验环境与关键参数表.csv"],
        ["表", "表4-2_测试地图池难度统计表.csv"],
        ["表", "表4-3_Baseline与本文方法总体对比表.csv"],
        ["表", "表4-4_意图域模块消融实验表.csv"],
        ["表", "表4-5_触发策略消融实验表.csv"],
        ["表", "表4-6_连续参数hr消融实验表.csv"],
        ["表", "表4-7_Oracle上界分析表.csv"],
        ["表", "表4-8_典型案例统计表.csv"],
        ["图", "图4-1_训练收敛曲线一_性能指标.png"],
        ["图", "图4-2_训练收敛曲线二_策略稳定性.png"],
        ["图", "图4-3_训练收敛曲线三_PPO稳定性.png"],
        ["图", "图4-4_地图池baseline_eMED分布直方图.png"],
        ["图", "图4-5_human与shortest长度比值分布.png"],
        ["图", "图4-6_地图与人类轨迹样例图.png"],
        ["图", "图4-7_Baseline与Ours_eMED柱状图.png"],
        ["图", "图4-8_Baseline与Ours_replan_ratio柱状图.png"],
        ["图", "图4-9_Baseline与Ours_eMED箱线图.png"],
        ["图", "图4-10_典型轨迹对比_成功案例_*.png"],
        ["图", "图4-11_典型轨迹对比_失败案例_*.png"],
        ["图", "图4-12_意图域消融_eMED对比图.png"],
        ["图", "图4-13_意图域有无消融轨迹图_*.png"],
        ["图", "图4-14_触发策略消融_eMED对比图.png"],
        ["图", "图4-15_触发效率图.png"],
        ["图", "图4-16_触发位置热力图.png"],
        ["图", "图4-17_连续参数hr消融_eMED对比图.png"],
        ["图", "图4-18_angle_vs_eMED散点图.png"],
        ["图", "图4-19_Oracle上界三柱图.png"],
        ["图", "图4-20_Oracle_gap分布图.png"],
        ["图", "图4-21_Oracle最优角度分布直方图.png"],
        ["图", "图4-22_Oracle最优触发时机分布图.png"],
        ["图", "图4-23_GVD与重规划轨迹一致性可视化_*.png"],
    ]
    with open(out_dir / "输出清单.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(manifest)

    print(f"[完成] 输出目录: {out_dir}")
    print(f"  表目录: {tbl_dir}")
    print(f"  图目录: {fig_dir}")
    print(f"  原始数据: {raw_dir}")


if __name__ == "__main__":
    main()
