#!/usr/bin/env python3
"""
Run full F+G pipeline with built-in dynamic validation.

Workflow:
1) Dry-run validate F and G config generation.
2) Smoke-run validate F and G training execution.
3) Run full F then full G sequentially.

Target total training volume by default: F 20M + G 20M = 40M.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import yaml


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
F_SCRIPT = SCRIPTS_DIR / "run_line_f_from_e_low_entropy_logstd.py"
G_SCRIPT = SCRIPTS_DIR / "run_line_g_paper_semantics.py"
DEFAULT_D_ROLLOUT_ROOT = (
    ROOT
    / "experiments"
    / "dual_20m_cd_official_20260423_1"
    / "version_d_no_gate_w1_3"
    / "rollout_latest_ckpt_5maps"
)


def _run(
    cmd: List[str],
    cwd: Path,
    log_path: Path,
) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    with open(log_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        return int(proc.wait())


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _read_summary_csv(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def _assert_f_cfg(cfg: dict) -> None:
    t = cfg.get("train", {})
    r = cfg.get("reward", {})
    assert abs(float(t.get("lr", -1.0)) - 1e-4) < 1e-12, "F lr mismatch"
    assert abs(float(t.get("logstd_min", 0.0)) - (-5.0)) < 1e-8, "F logstd_min mismatch"
    assert abs(float(t.get("entropy_coef_d", -1.0)) - 0.01) < 1e-12, "F entropy_coef_d mismatch"
    assert abs(float(t.get("entropy_coef_c", -1.0)) - 0.001) < 1e-12, "F entropy_coef_c mismatch"
    assert bool(r.get("low_value_replan_penalty_enabled", False)) is True, "F penalty flag expected True"


def _assert_g_cfg(cfg: dict) -> None:
    t = cfg.get("train", {})
    e = cfg.get("env", {})
    r = cfg.get("reward", {})
    assert abs(float(t.get("lr", -1.0)) - 1e-4) < 1e-12, "G lr mismatch"
    assert abs(float(t.get("logstd_min", 0.0)) - (-5.0)) < 1e-8, "G logstd_min mismatch"
    assert abs(float(t.get("entropy_coef_d", -1.0)) - 0.01) < 1e-12, "G entropy_coef_d mismatch"
    assert abs(float(t.get("entropy_coef_c", -1.0)) - 0.001) < 1e-12, "G entropy_coef_c mismatch"
    assert bool(e.get("human_involvement_gate_enabled", True)) is False, "G gate expected disabled"
    assert str(e.get("human_traj_mode", "")).strip().lower() == "paper", "G human_traj_mode expected paper"
    assert abs(float(r.get("w1", -1.0)) - 2.0) < 1e-12, "G w1 mismatch"
    assert abs(float(r.get("w2", -1.0)) - 10.0) < 1e-12, "G w2 mismatch"
    assert abs(float(r.get("beta", -1.0)) - 0.5) < 1e-12, "G beta mismatch"
    assert abs(float(r.get("lambda_val", -1.0)) - 0.98) < 1e-12, "G lambda_val mismatch"
    assert bool(r.get("low_value_replan_penalty_enabled", False)) is False, "G penalty flag expected False"


def _find_f_cfg(output_root: Path) -> Path:
    return output_root / "version_f_no_gate_w1_3_value_penalty_low_entropy" / "runtime_copy" / "config.yaml"


def _find_g_cfg(output_root: Path) -> Path:
    return output_root / "version_g_paper_semantics_f_hparams" / "runtime_copy" / "config.yaml"


def _find_f_summary(output_root: Path) -> Path:
    return output_root / "version_f_no_gate_w1_3_value_penalty_low_entropy" / "summary.csv"


def _find_g_summary(output_root: Path) -> Path:
    return output_root / "version_g_paper_semantics_f_hparams" / "summary.csv"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Auto-run F+G with dynamic validation (default 20M+20M)."
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--rollout-root", type=str, default=str(DEFAULT_D_ROLLOUT_ROOT))
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--f-total-steps", type=int, default=20_000_000)
    p.add_argument("--g-total-steps", type=int, default=20_000_000)
    p.add_argument("--validation-steps", type=int, default=50_000)
    p.add_argument("--skip-smoke-validation", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"fg_40m_auto_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, str]] = []
    logs_dir = output_root / "orchestrator_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    # ----------------------------
    # 1) Dry-run dynamic validation
    # ----------------------------
    f_dry_root = output_root / "validation" / "f_dry"
    g_dry_root = output_root / "validation" / "g_dry"

    f_dry_cmd = [
        args.python_exec,
        str(F_SCRIPT),
        "--dry-run",
        "--output-root",
        str(f_dry_root),
        "--rollout-root",
        str(Path(args.rollout_root).resolve()),
        "--num-envs",
        str(int(args.num_envs)),
        "--torch-num-threads",
        str(int(args.torch_num_threads)),
        "--save-interval",
        str(int(args.save_interval)),
    ]
    f_dry_ec = _run(f_dry_cmd, cwd=ROOT, log_path=logs_dir / "01_f_dry.log")
    records.append({"stage": "validate_dry", "line": "F", "exit_code": str(f_dry_ec), "output_root": str(f_dry_root)})
    if f_dry_ec != 0:
        with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["stage", "line", "exit_code", "output_root"])
            w.writeheader()
            w.writerows(records)
        return f_dry_ec

    g_dry_cmd = [
        args.python_exec,
        str(G_SCRIPT),
        "--dry-run",
        "--output-root",
        str(g_dry_root),
        "--num-envs",
        str(int(args.num_envs)),
        "--torch-num-threads",
        str(int(args.torch_num_threads)),
        "--save-interval",
        str(int(args.save_interval)),
    ]
    g_dry_ec = _run(g_dry_cmd, cwd=ROOT, log_path=logs_dir / "02_g_dry.log")
    records.append({"stage": "validate_dry", "line": "G", "exit_code": str(g_dry_ec), "output_root": str(g_dry_root)})
    if g_dry_ec != 0:
        with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["stage", "line", "exit_code", "output_root"])
            w.writeheader()
            w.writerows(records)
        return g_dry_ec

    f_cfg = _load_yaml(_find_f_cfg(f_dry_root))
    g_cfg = _load_yaml(_find_g_cfg(g_dry_root))
    _assert_f_cfg(f_cfg)
    _assert_g_cfg(g_cfg)

    # ----------------------------
    # 2) Smoke-run dynamic validation
    # ----------------------------
    if not bool(args.skip_smoke_validation):
        f_smoke_root = output_root / "validation" / "f_smoke"
        g_smoke_root = output_root / "validation" / "g_smoke"
        smoke_steps = int(max(1_000, int(args.validation_steps)))

        f_smoke_cmd = [
            args.python_exec,
            str(F_SCRIPT),
            "--output-root",
            str(f_smoke_root),
            "--rollout-root",
            str(Path(args.rollout_root).resolve()),
            "--num-envs",
            str(int(args.num_envs)),
            "--torch-num-threads",
            str(int(args.torch_num_threads)),
            "--save-interval",
            str(int(args.save_interval)),
            "--override-total-steps",
            str(smoke_steps),
        ]
        f_smoke_ec = _run(f_smoke_cmd, cwd=ROOT, log_path=logs_dir / "03_f_smoke.log")
        f_smoke_summary = _read_summary_csv(_find_f_summary(f_smoke_root))
        records.append(
            {
                "stage": "validate_smoke",
                "line": "F",
                "exit_code": str(f_smoke_ec),
                "output_root": str(f_smoke_root),
                "step_last": str(f_smoke_summary.get("step_last", "")),
                "last_checkpoint": str(f_smoke_summary.get("last_checkpoint", "")),
            }
        )
        if f_smoke_ec != 0:
            with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["stage", "line", "exit_code", "output_root", "step_last", "last_checkpoint"],
                )
                w.writeheader()
                w.writerows(records)
            return f_smoke_ec

        g_smoke_cmd = [
            args.python_exec,
            str(G_SCRIPT),
            "--output-root",
            str(g_smoke_root),
            "--num-envs",
            str(int(args.num_envs)),
            "--torch-num-threads",
            str(int(args.torch_num_threads)),
            "--save-interval",
            str(int(args.save_interval)),
            "--override-total-steps",
            str(smoke_steps),
        ]
        g_smoke_ec = _run(g_smoke_cmd, cwd=ROOT, log_path=logs_dir / "04_g_smoke.log")
        g_smoke_summary = _read_summary_csv(_find_g_summary(g_smoke_root))
        records.append(
            {
                "stage": "validate_smoke",
                "line": "G",
                "exit_code": str(g_smoke_ec),
                "output_root": str(g_smoke_root),
                "step_last": str(g_smoke_summary.get("step_last", "")),
                "last_checkpoint": str(g_smoke_summary.get("last_checkpoint", "")),
            }
        )
        if g_smoke_ec != 0:
            with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["stage", "line", "exit_code", "output_root", "step_last", "last_checkpoint"],
                )
                w.writeheader()
                w.writerows(records)
            return g_smoke_ec

    if bool(args.validate_only):
        with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
            fields = sorted({k for r in records for k in r.keys()})
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)
        return 0

    # ----------------------------
    # 3) Full sequential run: F then G
    # ----------------------------
    f_full_root = output_root / "full_run" / "line_f"
    g_full_root = output_root / "full_run" / "line_g"

    f_full_cmd = [
        args.python_exec,
        str(F_SCRIPT),
        "--output-root",
        str(f_full_root),
        "--rollout-root",
        str(Path(args.rollout_root).resolve()),
        "--num-envs",
        str(int(args.num_envs)),
        "--torch-num-threads",
        str(int(args.torch_num_threads)),
        "--save-interval",
        str(int(args.save_interval)),
        "--override-total-steps",
        str(int(args.f_total_steps)),
    ]
    f_full_ec = _run(f_full_cmd, cwd=ROOT, log_path=logs_dir / "05_f_full.log")
    f_full_summary = _read_summary_csv(_find_f_summary(f_full_root))
    records.append(
        {
            "stage": "full_run",
            "line": "F",
            "exit_code": str(f_full_ec),
            "output_root": str(f_full_root),
            "step_last": str(f_full_summary.get("step_last", "")),
            "last_checkpoint": str(f_full_summary.get("last_checkpoint", "")),
        }
    )
    if f_full_ec != 0:
        with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
            fields = sorted({k for r in records for k in r.keys()})
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(records)
        return f_full_ec

    g_full_cmd = [
        args.python_exec,
        str(G_SCRIPT),
        "--output-root",
        str(g_full_root),
        "--num-envs",
        str(int(args.num_envs)),
        "--torch-num-threads",
        str(int(args.torch_num_threads)),
        "--save-interval",
        str(int(args.save_interval)),
        "--override-total-steps",
        str(int(args.g_total_steps)),
    ]
    g_full_ec = _run(g_full_cmd, cwd=ROOT, log_path=logs_dir / "06_g_full.log")
    g_full_summary = _read_summary_csv(_find_g_summary(g_full_root))
    records.append(
        {
            "stage": "full_run",
            "line": "G",
            "exit_code": str(g_full_ec),
            "output_root": str(g_full_root),
            "step_last": str(g_full_summary.get("step_last", "")),
            "last_checkpoint": str(g_full_summary.get("last_checkpoint", "")),
        }
    )

    with open(output_root / "master_summary.csv", "w", encoding="utf-8", newline="") as f:
        fields = sorted({k for r in records for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)

    return 0 if g_full_ec == 0 else int(g_full_ec)


if __name__ == "__main__":
    raise SystemExit(main())
