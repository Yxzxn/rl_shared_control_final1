#!/usr/bin/env python3
"""
Run isolated G-line training.

G-line design:
- Base semantics selected as the most paper-aligned variant in this project:
  * three-term reward only
  * reward weights: w1=2.0, w2=10.0, beta=0.5, lambda=0.98
  * no extra replan penalty term
  * human trajectory mode = paper
  * gate disabled in training-style path (human involvement always-on signal)
- Hyperparameters aligned with current F-line:
  * lr=1e-4
  * logstd_min=-5.0
  * entropy_coef_d=0.01
  * entropy_coef_c=0.001
  * same KL guard settings as F-line

Safety:
- Never edits real subtrain2 source files.
- Only runtime_copy config is changed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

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


def _prepare_cfg(
    cfg: dict,
    total_steps: int,
    save_interval: int,
    num_envs: int | None,
    torch_num_threads: int | None,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    rew_cfg = cfg["reward"]

    # F-line aligned train hyperparameters.
    train_cfg["total_steps"] = int(total_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["resume_max_step"] = 0
    train_cfg["rebuild_map_bank_before_train"] = False
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    train_cfg["save_interval"] = int(save_interval)

    train_cfg["lr"] = 1e-4
    train_cfg["entropy_adapt_enabled"] = False
    train_cfg["entropy_coef_d"] = 0.01
    train_cfg["entropy_coef_c"] = 0.001
    train_cfg["entropy_coef_d_fixed"] = 0.01
    train_cfg["entropy_coef_c_fixed"] = 0.001
    train_cfg["entropy_coef_c_min"] = 0.0
    train_cfg["anti_collapse_enabled"] = False

    train_cfg["target_kl"] = 0.05
    train_cfg["target_kl_d"] = 0.04
    train_cfg["target_kl_c"] = 0.08
    train_cfg["kl_precheck_enabled"] = True
    train_cfg["kl_guard_enabled"] = True
    train_cfg["kl_hard_stop_mult"] = 2.0
    train_cfg["kl_rollback_enabled"] = True
    train_cfg["kl_rollback_full_state"] = True
    train_cfg["action_squash_eps"] = 1e-4
    train_cfg["logstd_min"] = -5.0

    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False
    if torch_num_threads is not None:
        train_cfg["torch_num_threads"] = int(torch_num_threads)

    # Paper-aligned environment semantics.
    env_cfg["human_involvement_gate_enabled"] = False
    env_cfg["human_traj_mode"] = "paper"
    env_cfg["resolution"] = 0.05
    env_cfg["control_step_m"] = 0.05
    env_cfg["delta_t"] = 0.1
    env_cfg["T_decision"] = 0.5
    env_cfg["H_r"] = 100
    env_cfg["H_h"] = 20
    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    # Paper reward coefficients (no extra penalty term).
    rew_cfg["w1"] = 2.0
    rew_cfg["w2"] = 10.0
    rew_cfg["beta"] = 0.5
    rew_cfg["lambda_val"] = 0.98
    rew_cfg["low_value_replan_penalty_enabled"] = False
    rew_cfg.pop("low_value_replan_head_points", None)
    rew_cfg.pop("low_value_replan_adjacent_gap_steps", None)
    rew_cfg.pop("low_value_replan_d0", None)
    rew_cfg.pop("low_value_replan_alpha_base", None)
    rew_cfg.pop("low_value_replan_alpha_extra", None)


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
    last_row: Dict[str, str],
    exit_code: int,
    last_ckpt: str,
) -> None:
    rec = {
        "exit_code": str(exit_code),
        "last_checkpoint": last_ckpt,
        "total_steps": str(cfg["train"].get("total_steps", "")),
        "lr": str(cfg["train"].get("lr", "")),
        "logstd_min": str(cfg["train"].get("logstd_min", "")),
        "entropy_coef_d": str(cfg["train"].get("entropy_coef_d", "")),
        "entropy_coef_c": str(cfg["train"].get("entropy_coef_c", "")),
        "gate_enabled": str(int(bool(cfg["env"].get("human_involvement_gate_enabled", False)))),
        "human_traj_mode": str(cfg["env"].get("human_traj_mode", "")),
        "w1": str(cfg["reward"].get("w1", "")),
        "w2": str(cfg["reward"].get("w2", "")),
        "beta": str(cfg["reward"].get("beta", "")),
        "lambda_val": str(cfg["reward"].get("lambda_val", "")),
        "low_value_replan_penalty_enabled": str(
            int(bool(cfg["reward"].get("low_value_replan_penalty_enabled", False)))
        ),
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
            "Create/run isolated G-line (paper semantics) with F-line-aligned "
            "training hyperparameters."
        )
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--total-steps", type=int, default=20_000_000)
    p.add_argument("--override-total-steps", type=int, default=0)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"line_g_paper_semantics_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    exp_root = output_root / "version_g_paper_semantics_f_hparams"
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
        num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
        torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
    )
    _save_cfg(cfg_path, cfg)

    if args.dry_run:
        print(f"output_root={output_root}")
        print(f"runtime_dir={runtime_dir}")
        print(
            "g_key_overrides="
            + str(
                {
                    "train.lr": cfg["train"].get("lr"),
                    "train.logstd_min": cfg["train"].get("logstd_min"),
                    "train.entropy_coef_d": cfg["train"].get("entropy_coef_d"),
                    "train.entropy_coef_c": cfg["train"].get("entropy_coef_c"),
                    "env.human_involvement_gate_enabled": cfg["env"].get("human_involvement_gate_enabled"),
                    "env.human_traj_mode": cfg["env"].get("human_traj_mode"),
                    "reward.w1": cfg["reward"].get("w1"),
                    "reward.w2": cfg["reward"].get("w2"),
                    "reward.beta": cfg["reward"].get("beta"),
                    "reward.lambda_val": cfg["reward"].get("lambda_val"),
                    "reward.low_value_replan_penalty_enabled": cfg["reward"].get(
                        "low_value_replan_penalty_enabled"
                    ),
                }
            )
        )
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
    _write_summary(exp_root / "summary.csv", cfg, last_row, exit_code, last_ckpt)

    print(f"output_root={output_root}")
    print(f"experiment_dir={exp_root}")
    print(f"runtime_dir={runtime_dir}")
    print(f"stdout_log={stdout_path}")
    print(f"summary_csv={exp_root / 'summary.csv'}")
    print(f"exit_code={exit_code}")
    return 0 if exit_code == 0 else int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
