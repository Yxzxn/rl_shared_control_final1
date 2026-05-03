#!/usr/bin/env python3
"""
Run a minimal 4-variant matrix under a strict total-step budget (<= 40M by default)
using H-line batch/update settings.

Design goals:
- Autonomous: one command runs all variants sequentially.
- Isolated: no edits to real subtrain2 source/config; each variant runs in runtime_copy.
- Reproducible: writes full matrix plan + per-variant summary CSVs.

Matrix factors (2x2):
- gate_enabled: {False, True}
- kl_relaxed: {False, True}

Kept fixed across all variants:
- H-line batch settings: batch_size=2048, ppo_epochs=4, mini_batch_size=1024
- same base config except explicit variant toggles above.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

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

H_LINE_CFG_CANDIDATE = (
    ROOT
    / "experiments"
    / "line_h_from_f_w2_1_20260424_131315"
    / "version_h_from_f_w2_1"
    / "runtime_copy"
    / "config.yaml"
)


@dataclass(frozen=True)
class VariantSpec:
    idx: int
    name: str
    gate_enabled: bool
    kl_relaxed: bool
    steps: int = 0


def _to_float(value) -> Optional[float]:
    try:
        if value is None:
            return None
        txt = str(value).strip()
        if txt == "":
            return None
        return float(txt)
    except Exception:
        return None


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _safe_mean(xs: List[Optional[float]]) -> Optional[float]:
    vals = [x for x in xs if x is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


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


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({str(k).replace("\ufeff", "").replace("\r", ""): v for k, v in row.items()})
    return rows


def _build_matrix(total_steps: int) -> List[VariantSpec]:
    if int(total_steps) <= 0:
        raise ValueError("total_steps must be positive.")
    names = [
        ("hA_gate0_klstrict", False, False),
        ("hB_gate1_klstrict", True, False),
        ("hC_gate0_klrelaxed", False, True),
        ("hD_gate1_klrelaxed", True, True),
    ]
    n = len(names)
    base = int(total_steps) // n
    rem = int(total_steps) - (base * n)
    out: List[VariantSpec] = []
    for i, (name, gate, kl_relaxed) in enumerate(names):
        steps_i = base + (1 if i < rem else 0)
        out.append(
            VariantSpec(
                idx=i + 1,
                name=name,
                gate_enabled=bool(gate),
                kl_relaxed=bool(kl_relaxed),
                steps=int(steps_i),
            )
        )
    return out


def _apply_variant_cfg(
    cfg: dict,
    spec: VariantSpec,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    disk_map_bank_dir: Optional[str],
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})
    train = cfg["train"]
    env = cfg["env"]

    # Core training budget and runtime behavior.
    train["total_steps"] = int(spec.steps)
    train["resume_from_checkpoint"] = False
    train["resume_max_step"] = 0
    train["log_csv_path"] = "logs/train_log.csv"
    train["checkpoint_dir"] = "checkpoints"
    train["save_interval"] = int(save_interval)

    # Force H-line batch/update settings.
    train["batch_size"] = 2048
    train["ppo_epochs"] = 4
    train["mini_batch_size"] = 1024

    # Keep vec-env style aligned with recent H runs.
    train["use_subproc_envs"] = True
    train["subproc_start_method"] = str(train.get("subproc_start_method", "fork"))

    if num_envs is not None:
        train["num_envs"] = int(num_envs)
        train["auto_num_envs"] = False
    if torch_num_threads is not None:
        train["torch_num_threads"] = int(torch_num_threads)

    # Gate factor in matrix.
    env["human_involvement_gate_enabled"] = bool(spec.gate_enabled)

    # Keep map source fixed.
    env["use_disk_map_bank"] = True
    if disk_map_bank_dir:
        env["disk_map_bank_dir"] = str(Path(disk_map_bank_dir).resolve())
    else:
        env["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    # KL factor in matrix.
    if not spec.kl_relaxed:
        train["target_kl"] = 0.05
        train["target_kl_d"] = 0.04
        train["target_kl_c"] = 0.08
        train["kl_precheck_enabled"] = True
        train["kl_guard_enabled"] = True
        train["kl_hard_stop_mult"] = 2.0
        train["kl_rollback_enabled"] = True
        train["kl_rollback_full_state"] = True
    else:
        train["target_kl"] = 0.08
        train["target_kl_d"] = 0.06
        train["target_kl_c"] = 0.12
        train["kl_precheck_enabled"] = False
        train["kl_guard_enabled"] = True
        train["kl_hard_stop_mult"] = 3.0
        train["kl_rollback_enabled"] = False
        # Keep full-state flag explicit for traceability even if rollback is off.
        train["kl_rollback_full_state"] = True


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path, gpu_id: int) -> int:
    cmd = [python_exec, "-u", "train.py"]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if int(gpu_id) >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        return int(proc.wait())


def _tail_mean(rows: List[Dict[str, str]], key: str, tail_n: int) -> Optional[float]:
    if not rows:
        return None
    tail = rows[-max(1, min(int(tail_n), len(rows))):]
    return _safe_mean([_to_float(r.get(key)) for r in tail])


def _build_variant_summary(spec: VariantSpec, cfg: dict, rows: List[Dict[str, str]], exit_code: int) -> Dict[str, str]:
    last = rows[-1] if rows else {}
    rec = {
        "variant_id": str(spec.idx),
        "variant_name": spec.name,
        "steps_budget": str(spec.steps),
        "gate_enabled": "1" if spec.gate_enabled else "0",
        "kl_relaxed": "1" if spec.kl_relaxed else "0",
        "exit_code": str(exit_code),
        "rows": str(len(rows)),
        "batch_size": str(cfg.get("train", {}).get("batch_size", "")),
        "ppo_epochs": str(cfg.get("train", {}).get("ppo_epochs", "")),
        "mini_batch_size": str(cfg.get("train", {}).get("mini_batch_size", "")),
        "num_envs": str(cfg.get("train", {}).get("num_envs", "")),
        "torch_num_threads": str(cfg.get("train", {}).get("torch_num_threads", "")),
        "step_last": _fmt(_to_float(last.get("step"))),
        "reward_last": _fmt(_to_float(last.get("avg_reward_per_step")), digits=8),
        "replan_ratio_last": _fmt(_to_float(last.get("replan_ratio")), digits=8),
        "can_replan_ratio_last": _fmt(_to_float(last.get("can_replan_ratio")), digits=8),
        "trigger_given_can_last": _fmt(_to_float(last.get("trigger_given_can")), digits=8),
        "invalid_trigger_rate_last": _fmt(_to_float(last.get("invalid_trigger_rate")), digits=8),
        "mu_h_mean_last": _fmt(_to_float(last.get("mu_h_mean")), digits=8),
        "mu_r_mean_last": _fmt(_to_float(last.get("mu_r_mean")), digits=8),
        "std_h_mean_last": _fmt(_to_float(last.get("std_h_mean")), digits=8),
        "std_r_mean_last": _fmt(_to_float(last.get("std_r_mean")), digits=8),
        "entropy_d_last": _fmt(_to_float(last.get("entropy_d")), digits=8),
        "entropy_c_last": _fmt(_to_float(last.get("entropy_c")), digits=8),
        "approx_kl_d_last": _fmt(_to_float(last.get("approx_kl_d")), digits=8),
        "approx_kl_c_last": _fmt(_to_float(last.get("approx_kl_c")), digits=8),
        "update_early_stop_last": _fmt(_to_float(last.get("update_early_stop")), digits=8),
        "reward_tail20": _fmt(_tail_mean(rows, "avg_reward_per_step", 20), digits=8),
        "replan_ratio_tail20": _fmt(_tail_mean(rows, "replan_ratio", 20), digits=8),
        "can_replan_ratio_tail20": _fmt(_tail_mean(rows, "can_replan_ratio", 20), digits=8),
        "trigger_given_can_tail20": _fmt(_tail_mean(rows, "trigger_given_can", 20), digits=8),
        "invalid_trigger_rate_tail20": _fmt(_tail_mean(rows, "invalid_trigger_rate", 20), digits=8),
        "mu_r_mean_tail20": _fmt(_tail_mean(rows, "mu_r_mean", 20), digits=8),
        "std_r_mean_tail20": _fmt(_tail_mean(rows, "std_r_mean", 20), digits=8),
        "entropy_d_tail20": _fmt(_tail_mean(rows, "entropy_d", 20), digits=8),
        "entropy_c_tail20": _fmt(_tail_mean(rows, "entropy_c", 20), digits=8),
        "approx_kl_c_tail20": _fmt(_tail_mean(rows, "approx_kl_c", 20), digits=8),
        "update_early_stop_tail20": _fmt(_tail_mean(rows, "update_early_stop", 20), digits=8),
    }
    return rec


def _write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in keys})


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run minimal H-line 4-variant matrix under total-step budget (default 40M)."
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--total-steps", type=int, default=40_000_000, help="Total budget across all variants.")
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--gpu-id", type=int, default=0, help="CUDA_VISIBLE_DEVICES id; set -1 to not force.")
    p.add_argument("--disk-map-bank-dir", type=str, default="")
    p.add_argument("--base-config", type=str, default="")
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    total_steps = int(args.total_steps)
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0.")
    if total_steps > 40_000_000:
        raise ValueError("total_steps must be <= 40_000_000 for this minimal matrix.")

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"h_minimal_matrix_40m_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.base_config:
        base_cfg_path = Path(args.base_config).resolve()
    elif H_LINE_CFG_CANDIDATE.exists():
        base_cfg_path = H_LINE_CFG_CANDIDATE.resolve()
    else:
        base_cfg_path = (ROOT / "config.yaml").resolve()
    if not base_cfg_path.exists():
        raise FileNotFoundError(f"base_config not found: {base_cfg_path}")

    variants = _build_matrix(total_steps=total_steps)
    plan_rows: List[Dict[str, str]] = []
    for v in variants:
        plan_rows.append(
            {
                "variant_id": str(v.idx),
                "variant_name": v.name,
                "steps": str(v.steps),
                "gate_enabled": "1" if v.gate_enabled else "0",
                "kl_relaxed": "1" if v.kl_relaxed else "0",
            }
        )
    _write_csv(output_root / "matrix_plan.csv", plan_rows)

    print(f"output_root={output_root}")
    print(f"base_config={base_cfg_path}")
    print(f"total_steps={total_steps}")
    print(f"total_steps_used={sum(v.steps for v in variants)}")
    print(f"h_batch_settings=batch_size=2048 ppo_epochs=4 mini_batch_size=1024")
    print(f"gpu_id={int(args.gpu_id)}")
    print(f"num_envs={int(args.num_envs)} torch_num_threads={int(args.torch_num_threads)}")

    if args.dry_run:
        print("dry_run=1 (plan generated, no training launched)")
        return 0

    summary_rows: List[Dict[str, str]] = []
    for spec in variants:
        var_root = output_root / f"{spec.idx:02d}_{spec.name}"
        runtime_dir = var_root / "runtime_copy"
        logs_dir = var_root / "logs"
        var_root.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        _copy_runtime_tree(runtime_dir)
        runtime_cfg_path = runtime_dir / "config.yaml"
        cfg = _load_cfg(runtime_cfg_path)
        base_cfg = _load_cfg(base_cfg_path)
        # Use selected base config as starting point for maximum H-line fidelity.
        cfg = base_cfg
        _apply_variant_cfg(
            cfg,
            spec=spec,
            save_interval=int(args.save_interval),
            num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
            torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
            disk_map_bank_dir=str(args.disk_map_bank_dir).strip() if str(args.disk_map_bank_dir).strip() else None,
        )
        _save_cfg(runtime_cfg_path, cfg)

        stdout_path = logs_dir / "train.stdout.log"
        print(
            f"[{spec.idx}/4] start variant={spec.name} steps={spec.steps} "
            f"gate={int(spec.gate_enabled)} kl_relaxed={int(spec.kl_relaxed)}"
        )
        exit_code = _run_train(
            runtime_dir=runtime_dir,
            python_exec=str(args.python_exec),
            stdout_path=stdout_path,
            gpu_id=int(args.gpu_id),
        )
        train_log = runtime_dir / "logs" / "train_log.csv"
        rows = _read_csv_rows(train_log)
        rec = _build_variant_summary(spec, cfg, rows, exit_code=exit_code)
        rec["variant_root"] = str(var_root)
        rec["runtime_dir"] = str(runtime_dir)
        rec["stdout_log"] = str(stdout_path)
        rec["train_log"] = str(train_log)
        summary_rows.append(rec)
        _write_csv(var_root / "summary.csv", [rec])
        print(
            f"[{spec.idx}/4] done variant={spec.name} exit={exit_code} "
            f"step_last={rec.get('step_last','')} reward_last={rec.get('reward_last','')}"
        )

    _write_csv(output_root / "matrix_summary.csv", summary_rows)
    print(f"matrix_plan={output_root / 'matrix_plan.csv'}")
    print(f"matrix_summary={output_root / 'matrix_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

