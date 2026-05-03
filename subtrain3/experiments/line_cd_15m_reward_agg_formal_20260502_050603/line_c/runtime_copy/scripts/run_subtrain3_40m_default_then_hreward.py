#!/usr/bin/env python3
"""
Run isolated subtrain3 two-phase 40M training:

Phase 1 (0 -> 20M):
- default subtrain3 config

Phase 2 (20M -> 40M):
- resume from Phase-1 checkpoint
- switch reward block to subtrain2 H-line reward config

Design goals:
- no pollution to main subtrain3 code/config
- fully automatic, no mid-run intervention
- built-in dynamic validation (dry-run + smoke-run)
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

H_REWARD_CFG_CANDIDATES = [
    ROOT.parent
    / "subtrain2"
    / "experiments"
    / "line_h_from_f_w2_1_20260424_131355"
    / "version_h_from_f_w2_1"
    / "runtime_copy"
    / "config.yaml",
    ROOT.parent
    / "subtrain2"
    / "experiments"
    / "line_h_from_f_w2_1_20260424_131315"
    / "version_h_from_f_w2_1"
    / "runtime_copy"
    / "config.yaml",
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


def _load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_yaml(path: Path, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def _read_last_row(path: Path) -> Dict[str, str]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def _scan_ckpt_steps(ckpt_dir: Path) -> List[int]:
    out: List[int] = []
    for p in ckpt_dir.glob("model_step_*.pth"):
        name = p.stem
        try:
            step = int(name.split("_")[-1])
        except Exception:
            continue
        out.append(step)
    return sorted(set(out))


def _find_resume_step(ckpt_dir: Path, max_step: int) -> Optional[int]:
    steps = _scan_ckpt_steps(ckpt_dir)
    if not steps:
        return None
    cand = [s for s in steps if int(s) <= int(max_step)]
    if not cand:
        return None
    return int(cand[-1])


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path, gpu_id: int) -> int:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if int(gpu_id) >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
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


def _select_h_reward_cfg(user_path: str) -> Tuple[Path, dict]:
    if str(user_path).strip():
        p = Path(user_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--h-reward-config not found: {p}")
        cfg = _load_yaml(p)
        return p, cfg.get("reward", {})
    for p in H_REWARD_CFG_CANDIDATES:
        if p.exists():
            cfg = _load_yaml(p)
            rew = cfg.get("reward", {})
            if abs(float(rew.get("w2", -999.0)) - 1.0) < 1e-9:
                return p.resolve(), rew
    for p in H_REWARD_CFG_CANDIDATES:
        if p.exists():
            cfg = _load_yaml(p)
            return p.resolve(), cfg.get("reward", {})
    raise FileNotFoundError("No usable H-line reward config found in subtrain2 experiments.")


def _prepare_common_train_cfg(
    cfg: dict,
    *,
    total_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    log_csv_name: str,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    t = cfg["train"]
    e = cfg["env"]

    t["total_steps"] = int(total_steps)
    t["save_interval"] = int(save_interval)
    t["rebuild_map_bank_before_train"] = False
    t["log_csv_path"] = f"logs/{log_csv_name}"
    t["checkpoint_dir"] = "checkpoints"

    if num_envs is not None:
        t["num_envs"] = int(num_envs)
        t["auto_num_envs"] = False
    if torch_num_threads is not None:
        t["torch_num_threads"] = int(torch_num_threads)

    e["use_disk_map_bank"] = bool(e.get("use_disk_map_bank", True))
    # Always bind to the real subtrain3 map bank path (absolute), so isolated
    # runtime copies do not accidentally resolve to their own local data/ dir.
    e["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _prepare_phase1_cfg(
    cfg: dict,
    *,
    steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
) -> None:
    _prepare_common_train_cfg(
        cfg,
        total_steps=int(steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        log_csv_name="train_phase1.csv",
    )
    cfg.setdefault("train", {})
    cfg["train"]["resume_from_checkpoint"] = False
    cfg["train"]["resume_max_step"] = 0


def _prepare_phase2_cfg(
    cfg: dict,
    *,
    total_steps: int,
    resume_step: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    h_reward: dict,
) -> None:
    _prepare_common_train_cfg(
        cfg,
        total_steps=int(total_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        log_csv_name="train_phase2.csv",
    )
    cfg.setdefault("train", {})
    cfg["train"]["resume_from_checkpoint"] = True
    cfg["train"]["resume_max_step"] = int(resume_step)
    cfg["reward"] = dict(h_reward)


def _write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _dry_validate(
    output_root: Path,
    *,
    phase1_steps: int,
    phase2_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    h_reward: dict,
) -> Dict[str, str]:
    dry_dir = output_root / "validation" / "dry_run" / "runtime_copy"
    _copy_runtime_tree(dry_dir)
    cfg = _load_yaml(dry_dir / "config.yaml")

    cfg_p1 = copy.deepcopy(cfg)
    _prepare_phase1_cfg(
        cfg_p1,
        steps=int(phase1_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
    )
    _save_yaml(dry_dir / "config.phase1.dry.yaml", cfg_p1)

    cfg_p2 = copy.deepcopy(cfg_p1)
    _prepare_phase2_cfg(
        cfg_p2,
        total_steps=int(phase1_steps + phase2_steps),
        resume_step=int(phase1_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        h_reward=h_reward,
    )
    _save_yaml(dry_dir / "config.phase2.dry.yaml", cfg_p2)

    pass_p1 = int(
        (int(cfg_p1["train"]["total_steps"]) == int(phase1_steps))
        and (bool(cfg_p1["train"]["resume_from_checkpoint"]) is False)
        and (str(cfg_p1["train"]["log_csv_path"]) == "logs/train_phase1.csv")
    )
    pass_p2 = int(
        (int(cfg_p2["train"]["total_steps"]) == int(phase1_steps + phase2_steps))
        and (bool(cfg_p2["train"]["resume_from_checkpoint"]) is True)
        and (int(cfg_p2["train"]["resume_max_step"]) == int(phase1_steps))
        and (str(cfg_p2["train"]["log_csv_path"]) == "logs/train_phase2.csv")
    )
    pass_reward = int(
        abs(float(cfg_p2["reward"].get("w1", -999.0)) - float(h_reward.get("w1", -999.0))) < 1e-9
        and abs(float(cfg_p2["reward"].get("w2", -999.0)) - float(h_reward.get("w2", -999.0))) < 1e-9
        and abs(float(cfg_p2["reward"].get("beta", -999.0)) - float(h_reward.get("beta", -999.0))) < 1e-9
        and abs(float(cfg_p2["reward"].get("lambda_val", -999.0)) - float(h_reward.get("lambda_val", -999.0))) < 1e-9
    )

    return {
        "stage": "dry_validate",
        "status": "ok" if (pass_p1 and pass_p2 and pass_reward) else "fail",
        "phase1_cfg_ok": str(pass_p1),
        "phase2_cfg_ok": str(pass_p2),
        "h_reward_switch_ok": str(pass_reward),
        "runtime_dir": str(dry_dir),
    }


def _smoke_validate(
    output_root: Path,
    *,
    python_exec: str,
    gpu_id: int,
    smoke_steps_each: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    h_reward: dict,
) -> Dict[str, str]:
    smoke_root = output_root / "validation" / "smoke_run"
    runtime_dir = smoke_root / "runtime_copy"
    logs_dir = smoke_root / "logs"
    _copy_runtime_tree(runtime_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_yaml(runtime_dir / "config.yaml")
    smoke_save_interval = int(max(5_000, min(20_000, smoke_steps_each // 2)))

    # Phase 1 smoke
    _prepare_phase1_cfg(
        cfg,
        steps=int(smoke_steps_each),
        save_interval=smoke_save_interval,
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
    )
    _save_yaml(runtime_dir / "config.yaml", cfg)
    p1_exit = _run_train(runtime_dir, python_exec, logs_dir / "phase1.stdout.log", gpu_id=gpu_id)

    ckpt_dir = runtime_dir / "checkpoints"
    resume_step = _find_resume_step(ckpt_dir, max_step=int(smoke_steps_each))
    p1_last = _read_last_row(runtime_dir / "logs" / "train_phase1.csv")

    if p1_exit != 0 or resume_step is None:
        return {
            "stage": "smoke_validate",
            "status": "fail",
            "phase1_exit": str(p1_exit),
            "phase1_last_step": str(p1_last.get("step", "")),
            "phase1_resume_step_found": str(resume_step if resume_step is not None else ""),
            "phase2_exit": "",
            "phase2_last_step": "",
            "runtime_dir": str(runtime_dir),
        }

    # Phase 2 smoke
    cfg2 = _load_yaml(runtime_dir / "config.yaml")
    _prepare_phase2_cfg(
        cfg2,
        total_steps=int(smoke_steps_each * 2),
        resume_step=int(resume_step),
        save_interval=smoke_save_interval,
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        h_reward=h_reward,
    )
    _save_yaml(runtime_dir / "config.yaml", cfg2)
    p2_exit = _run_train(runtime_dir, python_exec, logs_dir / "phase2.stdout.log", gpu_id=gpu_id)
    p2_last = _read_last_row(runtime_dir / "logs" / "train_phase2.csv")

    p2_step = int(float(p2_last.get("step", "0") or 0))
    switched_ok = int(
        abs(float(cfg2["reward"].get("w1", -999.0)) - float(h_reward.get("w1", -999.0))) < 1e-9
        and abs(float(cfg2["reward"].get("w2", -999.0)) - float(h_reward.get("w2", -999.0))) < 1e-9
    )
    resume_ok = int(p2_step > int(resume_step))
    status = "ok" if (p2_exit == 0 and switched_ok == 1 and resume_ok == 1) else "fail"

    return {
        "stage": "smoke_validate",
        "status": status,
        "phase1_exit": str(p1_exit),
        "phase1_last_step": str(p1_last.get("step", "")),
        "phase1_resume_step_found": str(resume_step),
        "phase2_exit": str(p2_exit),
        "phase2_last_step": str(p2_last.get("step", "")),
        "phase2_resume_effective": str(resume_ok),
        "phase2_reward_switched": str(switched_ok),
        "runtime_dir": str(runtime_dir),
    }


def _run_full_two_phase(
    output_root: Path,
    *,
    python_exec: str,
    gpu_id: int,
    phase1_steps: int,
    phase2_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    h_reward: dict,
) -> Dict[str, str]:
    full_root = output_root / "full_run"
    runtime_dir = full_root / "runtime_copy"
    logs_dir = full_root / "logs"
    _copy_runtime_tree(runtime_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    cfg = _load_yaml(runtime_dir / "config.yaml")
    _prepare_phase1_cfg(
        cfg,
        steps=int(phase1_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
    )
    _save_yaml(runtime_dir / "config.yaml", cfg)
    p1_exit = _run_train(runtime_dir, python_exec, logs_dir / "phase1.stdout.log", gpu_id=gpu_id)

    ckpt_dir = runtime_dir / "checkpoints"
    resume_step = _find_resume_step(ckpt_dir, max_step=int(phase1_steps))
    p1_last = _read_last_row(runtime_dir / "logs" / "train_phase1.csv")

    if p1_exit != 0 or resume_step is None:
        return {
            "stage": "full_run",
            "status": "fail",
            "phase1_exit": str(p1_exit),
            "phase1_last_step": str(p1_last.get("step", "")),
            "phase1_resume_step_found": str(resume_step if resume_step is not None else ""),
            "phase2_exit": "",
            "phase2_last_step": "",
            "runtime_dir": str(runtime_dir),
        }

    cfg2 = _load_yaml(runtime_dir / "config.yaml")
    _prepare_phase2_cfg(
        cfg2,
        total_steps=int(phase1_steps + phase2_steps),
        resume_step=int(resume_step),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        h_reward=h_reward,
    )
    _save_yaml(runtime_dir / "config.yaml", cfg2)
    p2_exit = _run_train(runtime_dir, python_exec, logs_dir / "phase2.stdout.log", gpu_id=gpu_id)
    p2_last = _read_last_row(runtime_dir / "logs" / "train_phase2.csv")

    status = "ok" if int(p2_exit) == 0 else "fail"
    return {
        "stage": "full_run",
        "status": status,
        "phase1_exit": str(p1_exit),
        "phase1_last_step": str(p1_last.get("step", "")),
        "phase1_resume_step_found": str(resume_step),
        "phase2_exit": str(p2_exit),
        "phase2_last_step": str(p2_last.get("step", "")),
        "runtime_dir": str(runtime_dir),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run isolated subtrain3 two-phase 40M (default -> H-line reward)."
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--h-reward-config", type=str, default="")
    p.add_argument("--phase1-steps", type=int, default=20_000_000)
    p.add_argument("--phase2-steps", type=int, default=20_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--smoke-steps-each", type=int, default=50_000)
    p.add_argument("--skip-smoke-validation", action="store_true")
    p.add_argument("--validate-only", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"subtrain3_40m_default_then_hreward_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    h_cfg_path, h_reward = _select_h_reward_cfg(args.h_reward_config)

    rows: List[Dict[str, str]] = []
    rows.append(
        {
            "stage": "meta",
            "status": "ok",
            "h_reward_config": str(h_cfg_path),
            "h_w1": str(h_reward.get("w1", "")),
            "h_w2": str(h_reward.get("w2", "")),
            "h_beta": str(h_reward.get("beta", "")),
            "h_lambda_val": str(h_reward.get("lambda_val", "")),
        }
    )

    dry = _dry_validate(
        output_root,
        phase1_steps=int(args.phase1_steps),
        phase2_steps=int(args.phase2_steps),
        save_interval=int(args.save_interval),
        num_envs=int(args.num_envs),
        torch_num_threads=int(args.torch_num_threads),
        h_reward=h_reward,
    )
    rows.append(dry)
    if dry.get("status") != "ok":
        _write_rows(output_root / "master_summary.csv", rows)
        return 2

    if not bool(args.skip_smoke_validation):
        smoke = _smoke_validate(
            output_root,
            python_exec=str(args.python_exec),
            gpu_id=int(args.gpu_id),
            smoke_steps_each=int(args.smoke_steps_each),
            num_envs=int(args.num_envs),
            torch_num_threads=int(args.torch_num_threads),
            h_reward=h_reward,
        )
        rows.append(smoke)
        if smoke.get("status") != "ok":
            _write_rows(output_root / "master_summary.csv", rows)
            return 3

    if not bool(args.validate_only):
        full = _run_full_two_phase(
            output_root,
            python_exec=str(args.python_exec),
            gpu_id=int(args.gpu_id),
            phase1_steps=int(args.phase1_steps),
            phase2_steps=int(args.phase2_steps),
            save_interval=int(args.save_interval),
            num_envs=int(args.num_envs),
            torch_num_threads=int(args.torch_num_threads),
            h_reward=h_reward,
        )
        rows.append(full)
        _write_rows(output_root / "master_summary.csv", rows)
        return 0 if full.get("status") == "ok" else 4

    _write_rows(output_root / "master_summary.csv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
