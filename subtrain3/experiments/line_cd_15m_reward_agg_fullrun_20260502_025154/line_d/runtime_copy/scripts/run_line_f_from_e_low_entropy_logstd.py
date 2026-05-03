#!/usr/bin/env python3
"""
Run isolated F-line training.

F-line is identical to E-line runtime workflow, except for three train config
overrides in runtime_copy/config.yaml:
  - train.logstd_min = -5
  - train.entropy_coef_d = 0.01
  - train.entropy_coef_c = 0.001

Safety:
- Never edits real subtrain2 source files.
- Only runtime_copy config is changed.
- Existing E/D experiment outputs stay untouched.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict

import yaml


ROOT = Path(__file__).resolve().parent.parent
E_SCRIPT_PATH = ROOT / "scripts" / "run_line_e_from_d_with_replan_value_penalty.py"
DEFAULT_D_ROLLOUT_ROOT = (
    ROOT
    / "experiments"
    / "dual_20m_cd_official_20260423_1"
    / "version_d_no_gate_w1_3"
    / "rollout_latest_ckpt_5maps"
)


def _load_e_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("line_e_runner", str(E_SCRIPT_PATH))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load E-line script: {E_SCRIPT_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _apply_f_overrides(cfg: dict, logstd_min: float, entropy_d: float, entropy_c: float) -> None:
    cfg.setdefault("train", {})
    train_cfg = cfg["train"]
    train_cfg["logstd_min"] = float(logstd_min)
    train_cfg["entropy_coef_d"] = float(entropy_d)
    train_cfg["entropy_coef_c"] = float(entropy_c)
    train_cfg["entropy_coef_d_fixed"] = float(entropy_d)
    train_cfg["entropy_coef_c_fixed"] = float(entropy_c)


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


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Create/run isolated F-line from E-line workflow with logstd_min and "
            "fixed entropy overrides."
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

    p.add_argument("--f-logstd-min", type=float, default=-5.0)
    p.add_argument("--f-entropy-coef-d", type=float, default=0.01)
    p.add_argument("--f-entropy-coef-c", type=float, default=0.001)
    return p


def main() -> int:
    args = _build_parser().parse_args()
    line_e = _load_e_module()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"line_f_from_e_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rollout_root = Path(args.rollout_root).resolve()
    if not rollout_root.exists():
        raise FileNotFoundError(f"rollout root not found: {rollout_root}")

    if int(args.adjacent_gap_steps) > 0:
        adjacent_gap_steps = int(args.adjacent_gap_steps)
    else:
        adjacent_gap_steps = int(max(1, round(0.5 / 0.1)))

    pairs = line_e._extract_adjacent_pairs(rollout_root, head_points=int(args.head_points))
    calibrate = line_e._calibrate_penalty(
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

    exp_root = output_root / "version_f_no_gate_w1_3_value_penalty_low_entropy"
    runtime_dir = exp_root / "runtime_copy"
    logs_dir = exp_root / "logs"
    exp_root.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    line_e._copy_runtime_tree(runtime_dir)

    cfg_path = runtime_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    total_steps = int(args.override_total_steps) if int(args.override_total_steps) > 0 else int(args.total_steps)
    line_e._prepare_cfg(
        cfg,
        total_steps=total_steps,
        save_interval=int(args.save_interval),
        penalty_cfg=penalty_cfg,
        num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
        torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
    )
    _apply_f_overrides(
        cfg,
        logstd_min=float(args.f_logstd_min),
        entropy_d=float(args.f_entropy_coef_d),
        entropy_c=float(args.f_entropy_coef_c),
    )
    _save_cfg(cfg_path, cfg)

    with open(exp_root / "f_overrides.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "f_logstd_min": float(args.f_logstd_min),
                "f_entropy_coef_d": float(args.f_entropy_coef_d),
                "f_entropy_coef_c": float(args.f_entropy_coef_c),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    if args.dry_run:
        print(f"output_root={output_root}")
        print(f"rollout_root={rollout_root}")
        print(f"runtime_dir={runtime_dir}")
        print(f"calibration_json={calib_dir / 'calibration_summary.json'}")
        print("calibrated_params=" + json.dumps(penalty_cfg, ensure_ascii=False))
        print(
            "f_overrides="
            + json.dumps(
                {
                    "logstd_min": float(args.f_logstd_min),
                    "entropy_coef_d": float(args.f_entropy_coef_d),
                    "entropy_coef_c": float(args.f_entropy_coef_c),
                },
                ensure_ascii=False,
            )
        )
        return 0

    stdout_path = logs_dir / "train.stdout.log"
    exit_code = line_e._run_train(runtime_dir, python_exec=args.python_exec, stdout_path=stdout_path)

    runtime_logs_dir = runtime_dir / "logs"
    if runtime_logs_dir.exists():
        for item in runtime_logs_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, logs_dir / item.name)

    last_row = _read_last_row(logs_dir / "train_log.csv")
    last_ckpt = _find_last_checkpoint(runtime_dir / "checkpoints")
    line_e._write_summary(exp_root / "summary.csv", cfg, calibrate, last_row, exit_code, last_ckpt)

    print(f"output_root={output_root}")
    print(f"experiment_dir={exp_root}")
    print(f"runtime_dir={runtime_dir}")
    print(f"stdout_log={stdout_path}")
    print(f"summary_csv={exp_root / 'summary.csv'}")
    print(f"calibration_json={calib_dir / 'calibration_summary.json'}")
    print(f"f_overrides_json={exp_root / 'f_overrides.json'}")
    print(f"exit_code={exit_code}")
    return 0 if exit_code == 0 else int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())

