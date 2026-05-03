#!/usr/bin/env python3
"""
Run isolated E-line training from D-line baseline, with a calibrated
"low-value adjacent replan" penalty from D rollout data.

Safety:
- Never edits real subtrain2 source files.
- Only runtime_copy config is changed.
- D-line checkpoints/logs stay untouched.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = [
    "train.py",
    "config.yaml",
    "env",
    "planner",
    "model",
    "utils",
]

DEFAULT_D_ROLLOUT_ROOT = (
    ROOT
    / "experiments"
    / "dual_20m_cd_official_20260423_1"
    / "version_d_no_gate_w1_3"
    / "rollout_latest_ckpt_5maps"
)


def _copy_runtime_tree(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = ROOT / item
        out = dst / item
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _read_frame_log(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"frame", "reward"}
    miss = required.difference(df.columns)
    if miss:
        raise RuntimeError(f"Missing columns {sorted(miss)} in {path}")
    return df


def _extract_adjacent_pairs(rollout_root: Path, head_points: int) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for mp in sorted(rollout_root.glob("map_seed_*")):
        arr_path = mp / "arrays.npz"
        csv_path = mp / "frame_log.csv"
        if not arr_path.exists() or not csv_path.exists():
            continue

        arr = np.load(arr_path)
        if "triggered" not in arr or "replan_path_stack" not in arr or "replan_path_len" not in arr:
            continue

        df = _read_frame_log(csv_path)
        trig_frames = np.where(arr["triggered"].astype(np.int32) == 1)[0]
        path_stack = arr["replan_path_stack"]
        path_len = arr["replan_path_len"].astype(np.int32)

        n = min(len(trig_frames), len(path_len), int(path_stack.shape[0]))
        if n < 2:
            continue
        trig_frames = trig_frames[:n]

        for i in range(1, n):
            f_prev = int(trig_frames[i - 1])
            f_cur = int(trig_frames[i])
            gap = int(f_cur - f_prev)

            l0 = max(1, int(path_len[i - 1]))
            l1 = max(1, int(path_len[i]))
            p0 = np.asarray(path_stack[i - 1, :l0, :2], dtype=np.float32)
            p1 = np.asarray(path_stack[i, :l1, :2], dtype=np.float32)
            m = int(min(max(1, head_points), len(p0), len(p1)))
            if m <= 0:
                continue
            d_head = float(np.linalg.norm(p0[:m] - p1[:m], axis=1).mean())

            if f_prev >= len(df) or f_cur >= len(df):
                continue
            r_prev = float(df.iloc[f_prev]["reward"])
            r_cur = float(df.iloc[f_cur]["reward"])
            d_reward = float(r_cur - r_prev)

            rows.append(
                {
                    "map_seed": mp.name,
                    "pair_idx": int(i),
                    "frame_prev": f_prev,
                    "frame_cur": f_cur,
                    "gap_steps": gap,
                    "d_head": d_head,
                    "reward_prev": r_prev,
                    "reward_cur": r_cur,
                    "delta_reward": d_reward,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=[
                "map_seed",
                "pair_idx",
                "frame_prev",
                "frame_cur",
                "gap_steps",
                "d_head",
                "reward_prev",
                "reward_cur",
                "delta_reward",
            ]
        )

    return pd.DataFrame(rows)


def _quantile_safe(series: pd.Series, q: float, default: float) -> float:
    if series is None or len(series) == 0:
        return float(default)
    return float(series.quantile(q))


def _calibrate_penalty(
    pairs: pd.DataFrame,
    adjacent_gap_steps: int,
    reward_outlier_cap: float,
    d0_quantile: float,
    d0_offset: float,
    d0_min: float,
    d0_max: float,
    gain_quantile: float,
    base_margin: float,
    extra_margin: float,
    target_net_positive_ratio: float,
    max_base: float,
) -> Dict[str, float]:
    if pairs.empty:
        return {
            "adjacent_pair_count": 0,
            "effective_pair_count": 0,
            "low_pair_count": 0,
            "d0": 0.30,
            "alpha_base": 0.30,
            "alpha_extra": 0.08,
            "gain_q": 0.0,
            "gain_p95": 0.0,
            "low_gain_mean": 0.0,
            "pred_net_positive_ratio": 0.0,
            "pred_penalty_min": 0.30,
            "pred_penalty_max": 0.38,
            "note": "fallback_defaults_used_due_to_empty_pairs",
        }

    adj = pairs[pairs["gap_steps"] <= int(adjacent_gap_steps)].copy()
    adj = adj[np.isfinite(adj["d_head"]) & np.isfinite(adj["delta_reward"])].copy()
    if reward_outlier_cap > 0:
        adj = adj[adj["delta_reward"] < float(reward_outlier_cap)].copy()

    if adj.empty:
        return {
            "adjacent_pair_count": 0,
            "effective_pair_count": 0,
            "low_pair_count": 0,
            "d0": 0.30,
            "alpha_base": 0.30,
            "alpha_extra": 0.08,
            "gain_q": 0.0,
            "gain_p95": 0.0,
            "low_gain_mean": 0.0,
            "pred_net_positive_ratio": 0.0,
            "pred_penalty_min": 0.30,
            "pred_penalty_max": 0.38,
            "note": "fallback_defaults_used_due_to_empty_adjacent_pairs",
        }

    d0_raw = _quantile_safe(adj["d_head"], float(d0_quantile), default=0.28) + float(d0_offset)
    d0 = float(np.clip(d0_raw, float(d0_min), float(d0_max)))

    low = adj[adj["d_head"] <= d0].copy()
    pos_gain = low[low["delta_reward"] > 0]["delta_reward"] if not low.empty else pd.Series(dtype=float)

    gain_q = _quantile_safe(pos_gain, float(gain_quantile), default=0.25)
    gain_p95 = _quantile_safe(pos_gain, 0.95, default=gain_q)

    alpha_base = float(np.clip(gain_q + float(base_margin), 0.20, max_base))
    alpha_extra = float(np.clip((gain_p95 - gain_q) + float(extra_margin), 0.05, 0.15))

    pred_net_positive_ratio = 0.0
    if not low.empty:
        scale = 1.0 - np.clip(low["d_head"] / max(1e-6, d0), 0.0, 1.0)
        net = low["delta_reward"] - (alpha_base + alpha_extra * scale)
        pred_net_positive_ratio = float((net > 0.0).mean())
        while pred_net_positive_ratio > float(target_net_positive_ratio) and alpha_base < float(max_base):
            alpha_base = float(min(float(max_base), alpha_base + 0.01))
            net = low["delta_reward"] - (alpha_base + alpha_extra * scale)
            pred_net_positive_ratio = float((net > 0.0).mean())

    return {
        "adjacent_pair_count": int(len(adj)),
        "effective_pair_count": int(len(adj)),
        "low_pair_count": int(len(low)),
        "d0": float(d0),
        "alpha_base": float(alpha_base),
        "alpha_extra": float(alpha_extra),
        "gain_q": float(gain_q),
        "gain_p95": float(gain_p95),
        "low_gain_mean": float(low["delta_reward"].mean()) if not low.empty else 0.0,
        "pred_net_positive_ratio": float(pred_net_positive_ratio),
        "pred_penalty_min": float(alpha_base),
        "pred_penalty_max": float(alpha_base + alpha_extra),
        "note": "calibrated_from_rollout",
    }


def _prepare_cfg(
    cfg: dict,
    total_steps: int,
    save_interval: int,
    penalty_cfg: Dict[str, float],
    num_envs: int | None,
    torch_num_threads: int | None,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    rew_cfg = cfg["reward"]

    # D-line baseline settings (copied to E).
    train_cfg["total_steps"] = int(total_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["resume_max_step"] = 0
    train_cfg["rebuild_map_bank_before_train"] = False
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    train_cfg["save_interval"] = int(save_interval)
    # E-line requested learning-rate setting.
    train_cfg["lr"] = 1e-4

    train_cfg["entropy_adapt_enabled"] = False
    train_cfg["entropy_coef_d"] = 0.04
    train_cfg["entropy_coef_c"] = 0.008
    train_cfg["entropy_coef_d_fixed"] = 0.04
    train_cfg["entropy_coef_c_fixed"] = 0.008
    # Common PPO practice: if entropy adaptation is enabled later, allow
    # continuous entropy coefficient to decay to 0 instead of a positive floor.
    train_cfg["entropy_coef_c_min"] = 0.0
    train_cfg["anti_collapse_enabled"] = False

    # Stability-first KL guard for E line: avoid post-4M continuous blow-up.
    train_cfg["target_kl"] = 0.05
    train_cfg["target_kl_d"] = 0.04
    train_cfg["target_kl_c"] = 0.08
    train_cfg["kl_precheck_enabled"] = True
    train_cfg["kl_guard_enabled"] = True
    train_cfg["kl_hard_stop_mult"] = 2.0
    train_cfg["kl_rollback_enabled"] = True
    train_cfg["kl_rollback_full_state"] = True
    train_cfg["action_squash_eps"] = 1e-4

    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False
    if torch_num_threads is not None:
        train_cfg["torch_num_threads"] = int(torch_num_threads)

    env_cfg["human_involvement_gate_enabled"] = False
    env_cfg["resolution"] = 0.05
    env_cfg["control_step_m"] = 0.05
    env_cfg["delta_t"] = 0.1
    env_cfg["T_decision"] = 0.5
    env_cfg["H_r"] = 100
    env_cfg["H_h"] = 20
    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    rew_cfg["w1"] = 3.0
    rew_cfg["w2"] = 10.0
    rew_cfg["beta"] = 0.2
    rew_cfg["lambda_val"] = 0.99

    rew_cfg["low_value_replan_penalty_enabled"] = True
    rew_cfg["low_value_replan_head_points"] = int(penalty_cfg["head_points"])
    rew_cfg["low_value_replan_adjacent_gap_steps"] = int(penalty_cfg["adjacent_gap_steps"])
    rew_cfg["low_value_replan_d0"] = float(penalty_cfg["d0"])
    rew_cfg["low_value_replan_alpha_base"] = float(penalty_cfg["alpha_base"])
    rew_cfg["low_value_replan_alpha_extra"] = float(penalty_cfg["alpha_extra"])


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path) -> int:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            [python_exec, "-u", "train.py"],
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        return int(proc.wait())


def _read_last_row(csv_path: Path) -> Dict[str, str]:
    if not csv_path.exists():
        return {}
    with open(csv_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def _find_last_checkpoint(ckpt_dir: Path) -> str:
    best_step = -1
    best_name = ""
    for path in ckpt_dir.glob("model_step_*.pth"):
        stem = path.stem
        try:
            step = int(stem.split("_")[-1])
        except ValueError:
            continue
        if step > best_step:
            best_step = step
            best_name = path.name
    return best_name


def _write_summary(
    out_path: Path,
    cfg: dict,
    calibrate: Dict[str, float],
    last_row: Dict[str, str],
    exit_code: int,
    last_ckpt: str,
) -> None:
    rec = {
        "exit_code": str(exit_code),
        "last_checkpoint": last_ckpt,
        "total_steps": str(cfg["train"].get("total_steps", "")),
        "gate_enabled": str(int(bool(cfg["env"].get("human_involvement_gate_enabled", False)))),
        "w1": str(cfg["reward"].get("w1", "")),
        "w2": str(cfg["reward"].get("w2", "")),
        "beta": str(cfg["reward"].get("beta", "")),
        "lambda_val": str(cfg["reward"].get("lambda_val", "")),
        "penalty_enabled": str(int(bool(cfg["reward"].get("low_value_replan_penalty_enabled", False)))),
        "penalty_head_points": str(cfg["reward"].get("low_value_replan_head_points", "")),
        "penalty_adjacent_gap_steps": str(cfg["reward"].get("low_value_replan_adjacent_gap_steps", "")),
        "penalty_d0": str(cfg["reward"].get("low_value_replan_d0", "")),
        "penalty_alpha_base": str(cfg["reward"].get("low_value_replan_alpha_base", "")),
        "penalty_alpha_extra": str(cfg["reward"].get("low_value_replan_alpha_extra", "")),
        "calib_adjacent_pair_count": str(calibrate.get("adjacent_pair_count", "")),
        "calib_low_pair_count": str(calibrate.get("low_pair_count", "")),
        "calib_gain_q": str(calibrate.get("gain_q", "")),
        "calib_gain_p95": str(calibrate.get("gain_p95", "")),
        "calib_pred_net_positive_ratio": str(calibrate.get("pred_net_positive_ratio", "")),
        "calib_pred_penalty_min": str(calibrate.get("pred_penalty_min", "")),
        "calib_pred_penalty_max": str(calibrate.get("pred_penalty_max", "")),
        "calib_note": str(calibrate.get("note", "")),
        "step_last": last_row.get("step", ""),
        "reward_last": last_row.get("avg_reward_per_step", ""),
        "replan_ratio_last": last_row.get("replan_ratio", ""),
        "can_replan_ratio_last": last_row.get("can_replan_ratio", ""),
        "trigger_given_can_last": last_row.get("trigger_given_can", ""),
        "invalid_trigger_rate_last": last_row.get("invalid_trigger_rate", ""),
        "mu_h_mean_last": last_row.get("mu_h_mean", ""),
        "mu_r_mean_last": last_row.get("mu_r_mean", ""),
        "std_h_mean_last": last_row.get("std_h_mean", ""),
        "std_r_mean_last": last_row.get("std_r_mean", ""),
        "angle_trig_last": last_row.get("angle_trig", ""),
        "approx_kl_d_last": last_row.get("approx_kl_d", ""),
        "approx_kl_c_last": last_row.get("approx_kl_c", ""),
        "update_early_stop_last": last_row.get("update_early_stop", ""),
    }
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        w.writeheader()
        w.writerow(rec)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Create/run isolated E-line with low-value adjacent replan penalty "
            "calibrated from D rollout data."
        )
    )
    p.add_argument("--rollout-root", type=str, default=str(DEFAULT_D_ROLLOUT_ROOT))
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--total-steps", type=int, default=20_000_000)
    p.add_argument("--override-total-steps", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--head-points", type=int, default=20)
    p.add_argument("--adjacent-gap-steps", type=int, default=0)
    p.add_argument("--reward-outlier-cap", type=float, default=2.0)
    p.add_argument("--d0-quantile", type=float, default=0.75)
    p.add_argument("--d0-offset", type=float, default=0.02)
    p.add_argument("--d0-min", type=float, default=0.25)
    p.add_argument("--d0-max", type=float, default=0.35)
    p.add_argument("--gain-quantile", type=float, default=0.90)
    p.add_argument("--base-margin", type=float, default=0.03)
    p.add_argument("--extra-margin", type=float, default=0.05)
    p.add_argument("--target-net-positive-ratio", type=float, default=0.10)
    p.add_argument("--max-base", type=float, default=0.45)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"line_e_replan_value_penalty_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rollout_root = Path(args.rollout_root).resolve()
    if not rollout_root.exists():
        raise FileNotFoundError(f"rollout root not found: {rollout_root}")

    # Decide adjacent gap from config semantics if not explicitly provided.
    if int(args.adjacent_gap_steps) > 0:
        adjacent_gap_steps = int(args.adjacent_gap_steps)
    else:
        adjacent_gap_steps = int(max(1, round(0.5 / 0.1)))

    pairs = _extract_adjacent_pairs(rollout_root, head_points=int(args.head_points))
    calibrate = _calibrate_penalty(
        pairs,
        adjacent_gap_steps=adjacent_gap_steps,
        reward_outlier_cap=float(args.reward_outlier_cap),
        d0_quantile=float(args.d0_quantile),
        d0_offset=float(args.d0_offset),
        d0_min=float(args.d0_min),
        d0_max=float(args.d0_max),
        gain_quantile=float(args.gain_quantile),
        base_margin=float(args.base_margin),
        extra_margin=float(args.extra_margin),
        target_net_positive_ratio=float(args.target_net_positive_ratio),
        max_base=float(args.max_base),
    )

    calib_dir = output_root / "calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(calib_dir / "replan_pair_stats.csv", index=False)
    with open(calib_dir / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(calibrate, f, ensure_ascii=False, indent=2)

    penalty_cfg = {
        "head_points": int(args.head_points),
        "adjacent_gap_steps": int(adjacent_gap_steps),
        "d0": float(calibrate["d0"]),
        "alpha_base": float(calibrate["alpha_base"]),
        "alpha_extra": float(calibrate["alpha_extra"]),
    }

    exp_root = output_root / "version_e_no_gate_w1_3_value_penalty"
    runtime_dir = exp_root / "runtime_copy"
    logs_dir = exp_root / "logs"
    exp_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    _copy_runtime_tree(runtime_dir)

    cfg_path = runtime_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    total_steps = int(args.override_total_steps) if int(args.override_total_steps) > 0 else int(args.total_steps)
    _prepare_cfg(
        cfg,
        total_steps=total_steps,
        save_interval=int(args.save_interval),
        penalty_cfg=penalty_cfg,
        num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
        torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
    )
    _save_cfg(cfg_path, cfg)

    if args.dry_run:
        print(f"output_root={output_root}")
        print(f"rollout_root={rollout_root}")
        print(f"runtime_dir={runtime_dir}")
        print(f"calibration_json={calib_dir / 'calibration_summary.json'}")
        print("calibrated_params=" + json.dumps(penalty_cfg, ensure_ascii=False))
        return 0

    stdout_path = logs_dir / "train.stdout.log"
    exit_code = _run_train(runtime_dir, python_exec=args.python_exec, stdout_path=stdout_path)

    runtime_logs_dir = runtime_dir / "logs"
    if runtime_logs_dir.exists():
        for item in runtime_logs_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, logs_dir / item.name)

    last_row = _read_last_row(logs_dir / "train_log.csv")
    last_ckpt = _find_last_checkpoint(runtime_dir / "checkpoints")
    _write_summary(exp_root / "summary.csv", cfg, calibrate, last_row, exit_code, last_ckpt)

    print(f"output_root={output_root}")
    print(f"experiment_dir={exp_root}")
    print(f"runtime_dir={runtime_dir}")
    print(f"stdout_log={stdout_path}")
    print(f"summary_csv={exp_root / 'summary.csv'}")
    print(f"calibration_json={calib_dir / 'calibration_summary.json'}")
    print(f"exit_code={exit_code}")
    return 0 if exit_code == 0 else int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
