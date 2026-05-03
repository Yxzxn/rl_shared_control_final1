#!/usr/bin/env python3
"""
Isolated Phase-1 continuation run for subtrain3:
- Resume from a near-20M checkpoint (default: 19.5M)
- Continue to 30M with Phase-1 (default) reward/config semantics
- No pollution to main subtrain3 working tree
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import yaml


ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = ["train.py", "config.yaml", "env", "planner", "model", "utils"]


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _copy_runtime(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = ROOT / item
        out = dst / item
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _scan_steps(ckpt_dir: Path) -> list[int]:
    steps: list[int] = []
    for p in ckpt_dir.glob("model_step_*.pth"):
        try:
            steps.append(int(p.stem.split("_")[-1]))
        except Exception:
            continue
    return sorted(set(steps))


def _pick_resume_step(ckpt_dir: Path, prefer_step: int) -> Optional[int]:
    steps = _scan_steps(ckpt_dir)
    if not steps:
        return None
    candidates = [s for s in steps if s <= int(prefer_step)]
    if candidates:
        return int(candidates[-1])
    return int(steps[-1])


def _run(runtime_dir: Path, python_exec: str, gpu_id: int, stdout_path: Path) -> int:
    env = os.environ.copy()
    if gpu_id >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            [python_exec, "-u", "train.py"],
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        return int(proc.wait())


def main() -> int:
    p = argparse.ArgumentParser(description="Resume subtrain3 phase1 from ~20M to 30M in isolated runtime.")
    p.add_argument("--source-runtime", type=str, required=True, help="Path to source runtime_copy with checkpoints.")
    p.add_argument("--output-root", type=str, default="", help="Experiment output dir. Auto when empty.")
    p.add_argument("--resume-prefer-step", type=int, default=19_500_000)
    p.add_argument("--target-total-steps", type=int, default=30_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--validate-only", action="store_true")
    args = p.parse_args()

    source_runtime = Path(args.source_runtime).resolve()
    source_ckpt_dir = source_runtime / "checkpoints"
    if not source_ckpt_dir.exists():
        raise FileNotFoundError(f"checkpoint dir not found: {source_ckpt_dir}")

    resume_step = _pick_resume_step(source_ckpt_dir, int(args.resume_prefer_step))
    if resume_step is None:
        raise RuntimeError(f"no checkpoint found in {source_ckpt_dir}")

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if str(args.output_root).strip():
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"subtrain3_phase1_resume_20to30m_{ts}").resolve()
    runtime_dir = output_root / "runtime_copy"
    logs_dir = output_root / "logs"
    runtime_logs = runtime_dir / "logs"
    runtime_ckpt = runtime_dir / "checkpoints"

    _copy_runtime(runtime_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    runtime_logs.mkdir(parents=True, exist_ok=True)
    runtime_ckpt.mkdir(parents=True, exist_ok=True)

    src_ckpt = source_ckpt_dir / f"model_step_{resume_step}.pth"
    if not src_ckpt.exists():
        raise FileNotFoundError(f"resume checkpoint missing: {src_ckpt}")
    shutil.copy2(src_ckpt, runtime_ckpt / src_ckpt.name)

    cfg = _load_yaml(runtime_dir / "config.yaml")
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    cfg["train"]["resume_from_checkpoint"] = True
    cfg["train"]["resume_max_step"] = int(resume_step)
    cfg["train"]["total_steps"] = int(args.target_total_steps)
    cfg["train"]["save_interval"] = int(args.save_interval)
    cfg["train"]["rebuild_map_bank_before_train"] = False
    cfg["train"]["log_csv_path"] = "logs/train_phase1_resume_20to30.csv"
    cfg["train"]["checkpoint_dir"] = "checkpoints"

    # Keep phase-1 default reward semantics.
    cfg["reward"]["w1"] = 2.0
    cfg["reward"]["w2"] = 10.0
    cfg["reward"]["beta"] = 0.5
    cfg["reward"]["lambda_val"] = 0.98
    cfg["reward"]["low_value_replan_penalty_enabled"] = False
    cfg["reward"]["low_value_replan_alpha_base"] = 0.0
    cfg["reward"]["low_value_replan_alpha_extra"] = 0.0

    # Always point to the real map bank.
    cfg["env"]["use_disk_map_bank"] = True
    cfg["env"]["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    _save_yaml(runtime_dir / "config.yaml", cfg)

    meta = {
        "source_runtime": str(source_runtime),
        "source_ckpt": str(src_ckpt),
        "resume_step": int(resume_step),
        "target_total_steps": int(args.target_total_steps),
        "runtime_dir": str(runtime_dir),
        "train_log_csv": str(runtime_dir / "logs" / "train_phase1_resume_20to30.csv"),
    }
    _save_yaml(output_root / "run_meta.yaml", meta)

    if args.validate_only:
        print(f"[VALID] resume_step={resume_step}")
        print(f"[VALID] runtime={runtime_dir}")
        print(f"[VALID] train_log={runtime_dir / 'logs' / 'train_phase1_resume_20to30.csv'}")
        return 0

    rc = _run(
        runtime_dir=runtime_dir,
        python_exec=str(args.python_exec),
        gpu_id=int(args.gpu_id),
        stdout_path=logs_dir / "phase1_resume.stdout.log",
    )
    print(f"[DONE] rc={rc} runtime={runtime_dir}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

