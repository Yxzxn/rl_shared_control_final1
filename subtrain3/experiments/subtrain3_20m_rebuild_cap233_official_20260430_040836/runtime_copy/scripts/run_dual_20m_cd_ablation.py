#!/usr/bin/env python3
"""
Run two isolated 20M trainings (C/D) sequentially without touching the real subtrain2 tree.

Experiment C:
  - gated deploy candidate (same semantics as previous A)
  - reward: w1=3.0, w2=10.0, beta=0.1, lambda_val=0.98
  - gate enabled
  - original gate semantics from main code:
      * no human involvement -> clear intervention buffer
      * human involvement -> accumulate until H_h before replanning is allowed

Experiment D:
  - B variant with reward tweak
  - reward: w1=3.0, w2=10.0, beta=0.2, lambda_val=0.99
  - gate disabled

Both experiments:
  - total_steps=20_000_000
  - no resume
  - no replanning penalty or extra reward terms
  - original three-term reward only
  - isolated runtime copy under subtrain2/experiments
  - KL guard knobs tuned to reduce excessive early-stop frequency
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
from typing import Dict, List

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


EXPERIMENTS = [
    {
        "name": "version_d_no_gate_w1_3",
        "reward": {"w1": 3.0, "w2": 10.0, "beta": 0.2, "lambda_val": 0.99},
        "env": {
            "human_involvement_gate_enabled": False,
            "resolution": 0.05,
            "control_step_m": 0.05,
            "delta_t": 0.1,
            "T_decision": 0.5,
            "H_r": 100,
            "H_h": 20,
        },
        "train": {
            "total_steps": 20_000_000,
            "resume_from_checkpoint": False,
            "resume_max_step": 0,
            "entropy_adapt_enabled": False,
            "entropy_coef_d": 0.04,
            "entropy_coef_c": 0.008,
            "entropy_coef_d_fixed": 0.04,
            "entropy_coef_c_fixed": 0.008,
            "anti_collapse_enabled": False,
            "target_kl": 0.08,
            "target_kl_d": 0.06,
            "target_kl_c": 0.12,
            "kl_precheck_enabled": False,
            "kl_guard_enabled": True,
            "kl_hard_stop_mult": 3.0,
            "kl_rollback_enabled": False,
        },
    },
    {
        "name": "version_c_gated_deploy_candidate",
        "reward": {"w1": 3.0, "w2": 10.0, "beta": 0.1, "lambda_val": 0.98},
        "env": {
            "human_involvement_gate_enabled": True,
            "resolution": 0.05,
            "control_step_m": 0.05,
            "delta_t": 0.1,
            "T_decision": 0.5,
            "H_r": 100,
            "H_h": 20,
        },
        "train": {
            "total_steps": 20_000_000,
            "resume_from_checkpoint": False,
            "resume_max_step": 0,
            "entropy_adapt_enabled": False,
            "entropy_coef_d": 0.03,
            "entropy_coef_c": 0.006,
            "entropy_coef_d_fixed": 0.03,
            "entropy_coef_c_fixed": 0.006,
            "anti_collapse_enabled": False,
            "target_kl": 0.08,
            "target_kl_d": 0.06,
            "target_kl_c": 0.12,
            "kl_precheck_enabled": False,
            "kl_guard_enabled": True,
            "kl_hard_stop_mult": 3.0,
            "kl_rollback_enabled": False,
        },
    },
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
    exp: dict,
    save_interval: int,
    log_name: str,
    checkpoint_dir: str,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    reward_cfg = cfg["reward"]

    train_cfg["total_steps"] = int(exp["train"]["total_steps"])
    train_cfg["resume_from_checkpoint"] = bool(exp["train"]["resume_from_checkpoint"])
    train_cfg["resume_max_step"] = int(exp["train"]["resume_max_step"])
    train_cfg["entropy_adapt_enabled"] = bool(exp["train"]["entropy_adapt_enabled"])
    train_cfg["entropy_coef_d"] = float(exp["train"]["entropy_coef_d"])
    train_cfg["entropy_coef_c"] = float(exp["train"]["entropy_coef_c"])
    train_cfg["entropy_coef_d_fixed"] = float(exp["train"]["entropy_coef_d_fixed"])
    train_cfg["entropy_coef_c_fixed"] = float(exp["train"]["entropy_coef_c_fixed"])
    train_cfg["anti_collapse_enabled"] = bool(exp["train"]["anti_collapse_enabled"])
    train_cfg["target_kl"] = float(exp["train"]["target_kl"])
    train_cfg["target_kl_d"] = float(exp["train"]["target_kl_d"])
    train_cfg["target_kl_c"] = float(exp["train"]["target_kl_c"])
    train_cfg["kl_precheck_enabled"] = bool(exp["train"]["kl_precheck_enabled"])
    train_cfg["kl_guard_enabled"] = bool(exp["train"]["kl_guard_enabled"])
    train_cfg["kl_hard_stop_mult"] = float(exp["train"]["kl_hard_stop_mult"])
    train_cfg["kl_rollback_enabled"] = bool(exp["train"]["kl_rollback_enabled"])
    train_cfg["log_csv_path"] = f"logs/{log_name}"
    train_cfg["checkpoint_dir"] = checkpoint_dir
    train_cfg["save_interval"] = int(save_interval)

    env_cfg["human_involvement_gate_enabled"] = bool(exp["env"]["human_involvement_gate_enabled"])
    env_cfg["resolution"] = float(exp["env"]["resolution"])
    env_cfg["control_step_m"] = float(exp["env"]["control_step_m"])
    env_cfg["delta_t"] = float(exp["env"]["delta_t"])
    env_cfg["T_decision"] = float(exp["env"]["T_decision"])
    env_cfg["H_r"] = int(exp["env"]["H_r"])
    env_cfg["H_h"] = int(exp["env"]["H_h"])
    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    reward_cfg["w1"] = float(exp["reward"]["w1"])
    reward_cfg["w2"] = float(exp["reward"]["w2"])
    reward_cfg["beta"] = float(exp["reward"]["beta"])
    reward_cfg["lambda_val"] = float(exp["reward"]["lambda_val"])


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


def _write_experiment_summary(path: Path, cfg: dict, last_row: Dict[str, str], exit_code: int, last_ckpt: str) -> None:
    record = {
        "exit_code": str(exit_code),
        "total_steps": str(cfg["train"].get("total_steps", "")),
        "checkpoint_dir": str(cfg["train"].get("checkpoint_dir", "")),
        "last_checkpoint": last_ckpt,
        "gate_enabled": str(int(bool(cfg["env"].get("human_involvement_gate_enabled", False)))),
        "resolution": str(cfg["env"].get("resolution", "")),
        "control_step_m": str(cfg["env"].get("control_step_m", "")),
        "delta_t": str(cfg["env"].get("delta_t", "")),
        "T_decision": str(cfg["env"].get("T_decision", "")),
        "H_r": str(cfg["env"].get("H_r", "")),
        "H_h": str(cfg["env"].get("H_h", "")),
        "lambda_val": str(cfg["reward"].get("lambda_val", "")),
        "w1": str(cfg["reward"].get("w1", "")),
        "w2": str(cfg["reward"].get("w2", "")),
        "beta": str(cfg["reward"].get("beta", "")),
        "entropy_adapt_enabled": str(int(bool(cfg["train"].get("entropy_adapt_enabled", False)))),
        "entropy_coef_d": str(cfg["train"].get("entropy_coef_d", "")),
        "entropy_coef_c": str(cfg["train"].get("entropy_coef_c", "")),
        "target_kl_d": str(cfg["train"].get("target_kl_d", "")),
        "target_kl_c": str(cfg["train"].get("target_kl_c", "")),
        "kl_hard_stop_mult": str(cfg["train"].get("kl_hard_stop_mult", "")),
        "kl_rollback_enabled": str(int(bool(cfg["train"].get("kl_rollback_enabled", False)))),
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
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(record.keys()))
        writer.writeheader()
        writer.writerow(record)


def _write_master_summary(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run two isolated 20M C/D trainings sequentially.")
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--override-total-steps", type=int, default=0)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"dual_20m_cd_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: List[Dict[str, str]] = []
    for index, exp in enumerate(EXPERIMENTS, start=1):
        exp_root = output_root / exp["name"]
        runtime_dir = exp_root / "runtime_copy"
        logs_dir = exp_root / "logs"
        runtime_logs_dir = runtime_dir / "logs"
        ckpt_dir_name = "checkpoints"
        exp_root.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        _copy_runtime_tree(runtime_dir)
        cfg_path = runtime_dir / "config.yaml"
        cfg = _load_cfg(cfg_path)
        if int(args.override_total_steps) > 0:
            exp = {
                **exp,
                "train": {
                    **exp["train"],
                    "total_steps": int(args.override_total_steps),
                },
            }
        _prepare_cfg(
            cfg,
            exp=exp,
            save_interval=args.save_interval,
            log_name="train_log.csv",
            checkpoint_dir=ckpt_dir_name,
        )
        _save_cfg(cfg_path, cfg)

        stdout_path = logs_dir / "train.stdout.log"
        summary_path = exp_root / "summary.csv"
        if args.dry_run:
            exit_code = 0
        else:
            exit_code = _run_train(runtime_dir, args.python_exec, stdout_path)
            if runtime_logs_dir.exists():
                for item in runtime_logs_dir.iterdir():
                    if item.is_file():
                        shutil.copy2(item, logs_dir / item.name)

        last_row = _read_last_row(logs_dir / "train_log.csv")
        last_ckpt = _find_last_checkpoint(runtime_dir / ckpt_dir_name)
        _write_experiment_summary(summary_path, cfg, last_row, exit_code, last_ckpt)

        manifest_rows.append(
            {
                "order": str(index),
                "name": exp["name"],
                "exit_code": str(exit_code),
                "experiment_dir": str(exp_root),
                "runtime_dir": str(runtime_dir),
                "stdout_log": str(stdout_path),
                "csv_log": str(logs_dir / "train_log.csv"),
                "checkpoint_dir": str(runtime_dir / ckpt_dir_name),
                "last_checkpoint": last_ckpt,
                "gate_enabled": str(int(bool(cfg["env"].get("human_involvement_gate_enabled", False)))),
                "w1": str(cfg["reward"].get("w1", "")),
                "w2": str(cfg["reward"].get("w2", "")),
                "beta": str(cfg["reward"].get("beta", "")),
                "lambda_val": str(cfg["reward"].get("lambda_val", "")),
                "entropy_coef_d": str(cfg["train"].get("entropy_coef_d", "")),
                "entropy_coef_c": str(cfg["train"].get("entropy_coef_c", "")),
                "target_kl_d": str(cfg["train"].get("target_kl_d", "")),
                "target_kl_c": str(cfg["train"].get("target_kl_c", "")),
                "kl_hard_stop_mult": str(cfg["train"].get("kl_hard_stop_mult", "")),
                "kl_rollback_enabled": str(int(bool(cfg["train"].get("kl_rollback_enabled", False)))),
            }
        )

        if exit_code != 0:
            _write_master_summary(output_root / "master_summary.csv", manifest_rows)
            return exit_code

    _write_master_summary(output_root / "master_summary.csv", manifest_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
