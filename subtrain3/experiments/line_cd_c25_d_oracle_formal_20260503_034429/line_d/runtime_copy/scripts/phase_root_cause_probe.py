#!/usr/bin/env python3
"""
Root-cause probe for subtrain2 without polluting the main codebase.

Default mode (`trunk_branch`) uses a 30M budget as:
- 5M shared trunk
- 5 independent branches x 5M each

This reduces path dependence substantially compared to sequential phase
switching while keeping the total budget fixed at 30M.

Why this is safe for the main branch:
- it never edits the real subtrain2/train.py or config.yaml
- all training happens inside copied runtime trees
- logs/checkpoints/derived CSVs are written under the experiment output folder

Available modes:
- `trunk_branch`: recommended under a strict 30M total budget
- `sequential`: one-model staged switching diagnostic
- `independent`: each condition from scratch (stricter, more expensive)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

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


@dataclass(frozen=True)
class PhaseSpec:
    phase_id: int
    name: str
    start_step: int
    end_step: int
    beta: float
    gate_enabled: bool
    reward_w1: float

    @property
    def span_steps(self) -> int:
        return int(self.end_step - self.start_step)


@dataclass(frozen=True)
class BranchSpec:
    branch_id: int
    name: str
    beta: float
    gate_enabled: bool
    reward_w1: float


def _default_phases(total_steps: int) -> List[PhaseSpec]:
    if int(total_steps) != 30_000_000:
        raise ValueError("This probe currently expects total_steps == 30000000.")
    phase_edges = [0, 6_000_000, 12_000_000, 18_000_000, 24_000_000, 30_000_000]
    return [
        PhaseSpec(1, "baseline", phase_edges[0], phase_edges[1], beta=0.5, gate_enabled=False, reward_w1=2.0),
        PhaseSpec(2, "beta_low", phase_edges[1], phase_edges[2], beta=0.1, gate_enabled=False, reward_w1=2.0),
        PhaseSpec(3, "gate_only", phase_edges[2], phase_edges[3], beta=0.5, gate_enabled=True, reward_w1=2.0),
        PhaseSpec(4, "beta_low_gate", phase_edges[3], phase_edges[4], beta=0.1, gate_enabled=True, reward_w1=2.0),
        PhaseSpec(5, "reward_tweak", phase_edges[4], phase_edges[5], beta=0.1, gate_enabled=True, reward_w1=3.0),
    ]


def _default_branches() -> List[BranchSpec]:
    return [
        BranchSpec(1, "baseline", beta=0.5, gate_enabled=False, reward_w1=2.0),
        BranchSpec(2, "beta_low", beta=0.1, gate_enabled=False, reward_w1=2.0),
        BranchSpec(3, "gate_on", beta=0.5, gate_enabled=True, reward_w1=2.0),
        BranchSpec(4, "beta_low_gate_on", beta=0.1, gate_enabled=True, reward_w1=2.0),
        BranchSpec(5, "beta_low_gate_on_reward_tweak", beta=0.1, gate_enabled=True, reward_w1=3.0),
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


def _copy_dir_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return
    for item in src.iterdir():
        if item.is_dir():
            shutil.copytree(item, dst / item.name)
        else:
            shutil.copy2(item, dst / item.name)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cleaned = {}
            for k, v in row.items():
                cleaned[str(k).replace("\ufeff", "").replace("\r", "")] = v
            rows.append(cleaned)
    return rows


def _to_float(value) -> Optional[float]:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in values if x is not None]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _prepare_phase_cfg(
    cfg: dict,
    phase: PhaseSpec,
    phase_log_name: str,
    checkpoint_dir: str,
    save_interval: int,
    num_envs: Optional[int],
    resume: bool,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    reward_cfg = cfg["reward"]

    train_cfg["total_steps"] = int(phase.end_step)
    train_cfg["resume_from_checkpoint"] = bool(resume)
    train_cfg["resume_max_step"] = int(phase.start_step if resume else 0)
    train_cfg["log_csv_path"] = f"logs/{phase_log_name}"
    train_cfg["checkpoint_dir"] = checkpoint_dir
    train_cfg["save_interval"] = int(save_interval)
    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())
    env_cfg["human_involvement_gate_enabled"] = bool(phase.gate_enabled)

    reward_cfg["beta"] = float(phase.beta)
    reward_cfg["w1"] = float(phase.reward_w1)


def _prepare_trunk_cfg(
    cfg: dict,
    trunk_steps: int,
    save_interval: int,
    num_envs: Optional[int],
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]

    train_cfg["total_steps"] = int(trunk_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["resume_max_step"] = 0
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    train_cfg["save_interval"] = int(save_interval)
    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _prepare_branch_cfg(
    cfg: dict,
    branch: BranchSpec,
    trunk_steps: int,
    branch_steps: int,
    save_interval: int,
    num_envs: Optional[int],
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    reward_cfg = cfg["reward"]

    train_cfg["total_steps"] = int(trunk_steps + branch_steps)
    train_cfg["resume_from_checkpoint"] = True
    train_cfg["resume_max_step"] = int(trunk_steps)
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    train_cfg["save_interval"] = int(save_interval)
    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())
    env_cfg["human_involvement_gate_enabled"] = bool(branch.gate_enabled)

    reward_cfg["beta"] = float(branch.beta)
    reward_cfg["w1"] = float(branch.reward_w1)


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path) -> int:
    cmd = [python_exec, "-u", "train.py"]
    env = os.environ.copy()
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


def _derive_augmented_rows(rows: List[Dict[str, str]], phase: PhaseSpec) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for row in rows:
        new_row = dict(row)
        reward_total = _to_float(row.get("avg_reward_per_step"))
        reward_recon = _to_float(row.get("reward_recon_per_step"))
        r_task = _to_float(row.get("r_task"))
        r_reg = _to_float(row.get("r_reg"))
        r_term = _to_float(row.get("r_term"))
        replan_ratio = _to_float(row.get("replan_ratio"))
        invalid_trigger_rate = _to_float(row.get("invalid_trigger_rate"))
        mu_r_mean = _to_float(row.get("mu_r_mean"))
        r_trig_mean = _to_float(row.get("r_trig_mean"))

        weighted_r_task = None if r_task is None else (phase.reward_w1 * r_task)
        weighted_r_term = None if r_term is None else (10.0 * r_term)

        denom = reward_recon if reward_recon is not None and abs(reward_recon) > 1e-9 else None
        r_task_frac = None if (weighted_r_task is None or denom is None) else (weighted_r_task / denom)
        r_reg_frac = None if (r_reg is None or denom is None) else (r_reg / denom)
        r_term_frac = None if (weighted_r_term is None or denom is None) else (weighted_r_term / denom)

        valid_trigger_rate = None
        if replan_ratio is not None and invalid_trigger_rate is not None:
            valid_trigger_rate = replan_ratio - invalid_trigger_rate

        avg_trigger_interval = None
        if replan_ratio is not None and replan_ratio > 1e-9:
            avg_trigger_interval = 1.0 / replan_ratio

        new_row["phase_id"] = str(phase.phase_id)
        new_row["phase_name"] = phase.name
        new_row["phase_start_step"] = str(phase.start_step)
        new_row["phase_end_step"] = str(phase.end_step)
        new_row["phase_beta"] = _fmt(phase.beta)
        new_row["phase_gate_enabled"] = "1" if phase.gate_enabled else "0"
        new_row["phase_reward_w1"] = _fmt(phase.reward_w1)
        new_row["reward_total"] = _fmt(reward_total, digits=8)
        new_row["weighted_r_task"] = _fmt(weighted_r_task, digits=8)
        new_row["weighted_r_term"] = _fmt(weighted_r_term, digits=8)
        new_row["r_task_frac"] = _fmt(r_task_frac, digits=8)
        new_row["r_reg_frac"] = _fmt(r_reg_frac, digits=8)
        new_row["r_term_frac"] = _fmt(r_term_frac, digits=8)
        new_row["valid_trigger_rate"] = _fmt(valid_trigger_rate, digits=8)
        new_row["avg_trigger_interval"] = _fmt(avg_trigger_interval, digits=8)
        new_row["mu_r_trig_proxy"] = _fmt(r_trig_mean, digits=8)
        new_row["mu_r_notrig"] = ""
        new_row["root_cause_note"] = (
            "mu_r_notrig unavailable without instrumenting train.py; "
            "use mu_r_mean plus r_trig_mean proxy."
        )
        out.append(new_row)
    return out


def _write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _phase_summary(rows: List[Dict[str, str]], phase: PhaseSpec, exit_code: int) -> Dict[str, str]:
    last = rows[-1] if rows else {}
    tail = rows[-min(5, len(rows)) :] if rows else []

    def tail_mean(key: str) -> Optional[float]:
        return _safe_mean(_to_float(r.get(key)) for r in tail)

    result = {
        "phase_id": str(phase.phase_id),
        "phase_name": phase.name,
        "start_step": str(phase.start_step),
        "end_step": str(phase.end_step),
        "beta": _fmt(phase.beta),
        "gate_enabled": "1" if phase.gate_enabled else "0",
        "reward_w1": _fmt(phase.reward_w1),
        "exit_code": str(exit_code),
        "rows": str(len(rows)),
        "step_last": _fmt(_to_float(last.get("step"))),
        "reward_last": _fmt(_to_float(last.get("avg_reward_per_step")), digits=8),
        "replan_ratio_last": _fmt(_to_float(last.get("replan_ratio")), digits=8),
        "can_replan_ratio_last": _fmt(_to_float(last.get("can_replan_ratio")), digits=8),
        "trigger_given_can_last": _fmt(_to_float(last.get("trigger_given_can")), digits=8),
        "invalid_trigger_rate_last": _fmt(_to_float(last.get("invalid_trigger_rate")), digits=8),
        "valid_trigger_rate_last": _fmt(
            (
                (_to_float(last.get("replan_ratio")) or 0.0)
                - (_to_float(last.get("invalid_trigger_rate")) or 0.0)
            ),
            digits=8,
        ),
        "avg_trigger_interval_last": _fmt(
            (1.0 / (_to_float(last.get("replan_ratio")) or math.inf))
            if (_to_float(last.get("replan_ratio")) or 0.0) > 1e-9
            else None,
            digits=8,
        ),
        "mu_h_mean_last": _fmt(_to_float(last.get("mu_h_mean")), digits=8),
        "mu_r_mean_last": _fmt(_to_float(last.get("mu_r_mean")), digits=8),
        "std_h_mean_last": _fmt(_to_float(last.get("std_h_mean")), digits=8),
        "std_r_mean_last": _fmt(_to_float(last.get("std_r_mean")), digits=8),
        "angle_trig_last": _fmt(_to_float(last.get("angle_trig")), digits=8),
        "mu_r_trig_proxy_last": _fmt(_to_float(last.get("r_trig_mean")), digits=8),
        "mu_r_notrig": "",
        "approx_kl_d_last": _fmt(_to_float(last.get("approx_kl_d")), digits=8),
        "approx_kl_c_last": _fmt(_to_float(last.get("approx_kl_c")), digits=8),
        "entropy_d_last": _fmt(_to_float(last.get("entropy_d")), digits=8),
        "entropy_c_last": _fmt(_to_float(last.get("entropy_c")), digits=8),
        "update_early_stop_last": _fmt(_to_float(last.get("update_early_stop")), digits=8),
        "reward_tail5": _fmt(tail_mean("avg_reward_per_step"), digits=8),
        "replan_ratio_tail5": _fmt(tail_mean("replan_ratio"), digits=8),
        "mu_r_mean_tail5": _fmt(tail_mean("mu_r_mean"), digits=8),
        "std_r_mean_tail5": _fmt(tail_mean("std_r_mean"), digits=8),
        "angle_trig_tail5": _fmt(tail_mean("angle_trig"), digits=8),
        "approx_kl_c_tail5": _fmt(tail_mean("approx_kl_c"), digits=8),
        "update_early_stop_tail5": _fmt(tail_mean("update_early_stop"), digits=8),
    }
    return result


def _window_mean(rows: List[Dict[str, str]], key: str, start: int, stop: int) -> Optional[float]:
    if not rows:
        return None
    clipped = rows[start:stop]
    return _safe_mean(_to_float(r.get(key)) for r in clipped)


def _branch_augmented_rows(rows: List[Dict[str, str]], branch: BranchSpec, trunk_steps: int) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for row in rows:
        step_val = _to_float(row.get("step"))
        if step_val is None or step_val < float(trunk_steps):
            continue
        new_row = dict(row)
        reward_total = _to_float(row.get("avg_reward_per_step"))
        reward_recon = _to_float(row.get("reward_recon_per_step"))
        r_task = _to_float(row.get("r_task"))
        r_reg = _to_float(row.get("r_reg"))
        r_term = _to_float(row.get("r_term"))
        replan_ratio = _to_float(row.get("replan_ratio"))
        invalid_trigger_rate = _to_float(row.get("invalid_trigger_rate"))
        r_trig_mean = _to_float(row.get("r_trig_mean"))

        weighted_r_task = None if r_task is None else (branch.reward_w1 * r_task)
        weighted_r_term = None if r_term is None else (10.0 * r_term)
        denom = reward_recon if reward_recon is not None and abs(reward_recon) > 1e-9 else None
        r_task_frac = None if (weighted_r_task is None or denom is None) else (weighted_r_task / denom)
        r_reg_frac = None if (r_reg is None or denom is None) else (r_reg / denom)
        r_term_frac = None if (weighted_r_term is None or denom is None) else (weighted_r_term / denom)

        valid_trigger_rate = None
        if replan_ratio is not None and invalid_trigger_rate is not None:
            valid_trigger_rate = replan_ratio - invalid_trigger_rate

        avg_trigger_interval = None
        if replan_ratio is not None and replan_ratio > 1e-9:
            avg_trigger_interval = 1.0 / replan_ratio

        new_row["branch_id"] = str(branch.branch_id)
        new_row["branch_name"] = branch.name
        new_row["trunk_step"] = str(trunk_steps)
        new_row["branch_beta"] = _fmt(branch.beta)
        new_row["branch_gate_enabled"] = "1" if branch.gate_enabled else "0"
        new_row["branch_reward_w1"] = _fmt(branch.reward_w1)
        new_row["reward_total"] = _fmt(reward_total, digits=8)
        new_row["weighted_r_task"] = _fmt(weighted_r_task, digits=8)
        new_row["weighted_r_term"] = _fmt(weighted_r_term, digits=8)
        new_row["r_task_frac"] = _fmt(r_task_frac, digits=8)
        new_row["r_reg_frac"] = _fmt(r_reg_frac, digits=8)
        new_row["r_term_frac"] = _fmt(r_term_frac, digits=8)
        new_row["valid_trigger_rate"] = _fmt(valid_trigger_rate, digits=8)
        new_row["avg_trigger_interval"] = _fmt(avg_trigger_interval, digits=8)
        new_row["mu_r_trig_proxy"] = _fmt(r_trig_mean, digits=8)
        new_row["mu_r_notrig"] = ""
        out.append(new_row)
    return out


def _branch_summary(
    rows: List[Dict[str, str]],
    branch: BranchSpec,
    trunk_steps: int,
    branch_steps: int,
    exit_code: int,
) -> Dict[str, str]:
    branch_rows = [r for r in rows if (_to_float(r.get("step")) or -1.0) >= float(trunk_steps)]
    last = branch_rows[-1] if branch_rows else {}
    n_rows = len(branch_rows)
    window = max(1, int(math.ceil(n_rows * 0.2))) if n_rows > 0 else 0
    head = branch_rows[:window]
    tail = branch_rows[-window:] if window > 0 else []

    def mean_on(source: List[Dict[str, str]], key: str) -> Optional[float]:
        return _safe_mean(_to_float(r.get(key)) for r in source)

    def delta(key: str) -> Optional[float]:
        head_mean = mean_on(head, key)
        tail_mean = mean_on(tail, key)
        if head_mean is None or tail_mean is None:
            return None
        return tail_mean - head_mean

    replan_last = _to_float(last.get("replan_ratio"))
    invalid_last = _to_float(last.get("invalid_trigger_rate"))
    result = {
        "branch_id": str(branch.branch_id),
        "branch_name": branch.name,
        "trunk_step": str(trunk_steps),
        "branch_steps": str(branch_steps),
        "beta": _fmt(branch.beta),
        "gate_enabled": "1" if branch.gate_enabled else "0",
        "reward_w1": _fmt(branch.reward_w1),
        "exit_code": str(exit_code),
        "rows": str(n_rows),
        "step_last": _fmt(_to_float(last.get("step"))),
        "reward_last": _fmt(_to_float(last.get("avg_reward_per_step")), digits=8),
        "replan_ratio_last": _fmt(replan_last, digits=8),
        "can_replan_ratio_last": _fmt(_to_float(last.get("can_replan_ratio")), digits=8),
        "trigger_given_can_last": _fmt(_to_float(last.get("trigger_given_can")), digits=8),
        "invalid_trigger_rate_last": _fmt(invalid_last, digits=8),
        "valid_trigger_rate_last": _fmt(
            (replan_last - invalid_last) if (replan_last is not None and invalid_last is not None) else None,
            digits=8,
        ),
        "avg_trigger_interval_last": _fmt((1.0 / replan_last) if (replan_last or 0.0) > 1e-9 else None, digits=8),
        "mu_h_mean_last": _fmt(_to_float(last.get("mu_h_mean")), digits=8),
        "mu_r_mean_last": _fmt(_to_float(last.get("mu_r_mean")), digits=8),
        "std_h_mean_last": _fmt(_to_float(last.get("std_h_mean")), digits=8),
        "std_r_mean_last": _fmt(_to_float(last.get("std_r_mean")), digits=8),
        "angle_trig_last": _fmt(_to_float(last.get("angle_trig")), digits=8),
        "mu_r_trig_proxy_last": _fmt(_to_float(last.get("r_trig_mean")), digits=8),
        "mu_r_notrig": "",
        "approx_kl_d_last": _fmt(_to_float(last.get("approx_kl_d")), digits=8),
        "approx_kl_c_last": _fmt(_to_float(last.get("approx_kl_c")), digits=8),
        "entropy_d_last": _fmt(_to_float(last.get("entropy_d")), digits=8),
        "entropy_c_last": _fmt(_to_float(last.get("entropy_c")), digits=8),
        "update_early_stop_last": _fmt(_to_float(last.get("update_early_stop")), digits=8),
        "reward_front20": _fmt(mean_on(head, "avg_reward_per_step"), digits=8),
        "reward_tail20": _fmt(mean_on(tail, "avg_reward_per_step"), digits=8),
        "reward_delta_20": _fmt(delta("avg_reward_per_step"), digits=8),
        "replan_ratio_front20": _fmt(mean_on(head, "replan_ratio"), digits=8),
        "replan_ratio_tail20": _fmt(mean_on(tail, "replan_ratio"), digits=8),
        "replan_ratio_delta_20": _fmt(delta("replan_ratio"), digits=8),
        "mu_r_mean_front20": _fmt(mean_on(head, "mu_r_mean"), digits=8),
        "mu_r_mean_tail20": _fmt(mean_on(tail, "mu_r_mean"), digits=8),
        "mu_r_mean_delta_20": _fmt(delta("mu_r_mean"), digits=8),
        "std_r_mean_front20": _fmt(mean_on(head, "std_r_mean"), digits=8),
        "std_r_mean_tail20": _fmt(mean_on(tail, "std_r_mean"), digits=8),
        "std_r_mean_delta_20": _fmt(delta("std_r_mean"), digits=8),
        "angle_trig_front20": _fmt(mean_on(head, "angle_trig"), digits=8),
        "angle_trig_tail20": _fmt(mean_on(tail, "angle_trig"), digits=8),
        "angle_trig_delta_20": _fmt(delta("angle_trig"), digits=8),
        "approx_kl_c_front20": _fmt(mean_on(head, "approx_kl_c"), digits=8),
        "approx_kl_c_tail20": _fmt(mean_on(tail, "approx_kl_c"), digits=8),
        "approx_kl_c_delta_20": _fmt(delta("approx_kl_c"), digits=8),
        "update_early_stop_front20": _fmt(mean_on(head, "update_early_stop"), digits=8),
        "update_early_stop_tail20": _fmt(mean_on(tail, "update_early_stop"), digits=8),
        "update_early_stop_delta_20": _fmt(delta("update_early_stop"), digits=8),
    }
    return result


def _write_phase_plan(path: Path, phases: List[PhaseSpec]) -> None:
    rows = []
    for phase in phases:
        rows.append(
            {
                "phase_id": str(phase.phase_id),
                "phase_name": phase.name,
                "start_step": str(phase.start_step),
                "end_step": str(phase.end_step),
                "span_steps": str(phase.span_steps),
                "beta": _fmt(phase.beta),
                "gate_enabled": "1" if phase.gate_enabled else "0",
                "reward_w1": _fmt(phase.reward_w1),
            }
        )
    _write_csv(
        path,
        rows,
        ["phase_id", "phase_name", "start_step", "end_step", "span_steps", "beta", "gate_enabled", "reward_w1"],
    )


def _run_sequential(
    output_root: Path,
    python_exec: str,
    phases: List[PhaseSpec],
    save_interval: int,
    num_envs: Optional[int],
    dry_run: bool,
) -> Dict[str, Path]:
    runtime_dir = output_root / "runtime_copy"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    _copy_runtime_tree(runtime_dir)

    phase_logs_dir = output_root / "phase_logs"
    phase_logs_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: List[Dict[str, str]] = []
    merged_rows: List[Dict[str, str]] = []

    checkpoint_dir = "phase_probe_ckpts"
    if dry_run:
        _write_phase_plan(output_root / "phase_plan.csv", phases)
        return {
            "runtime_dir": runtime_dir,
            "phase_plan": output_root / "phase_plan.csv",
        }

    for idx, phase in enumerate(phases):
        cfg_path = runtime_dir / "config.yaml"
        cfg = _load_cfg(cfg_path)
        phase_log_name = f"phase_{phase.phase_id}_{phase.name}.csv"
        _prepare_phase_cfg(
            cfg,
            phase=phase,
            phase_log_name=phase_log_name,
            checkpoint_dir=checkpoint_dir,
            save_interval=save_interval,
            num_envs=num_envs,
            resume=(idx > 0),
        )
        _save_cfg(cfg_path, cfg)

        stdout_path = phase_logs_dir / f"phase_{phase.phase_id}_{phase.name}.stdout.log"
        exit_code = _run_train(runtime_dir, python_exec=python_exec, stdout_path=stdout_path)

        train_log_path = runtime_dir / "logs" / phase_log_name
        rows = _read_csv_rows(train_log_path)
        merged_rows.extend(_derive_augmented_rows(rows, phase))
        summary_rows.append(_phase_summary(rows, phase, exit_code))
        if exit_code != 0:
            break

    _write_phase_plan(output_root / "phase_plan.csv", phases)
    if merged_rows:
        fieldnames = list(merged_rows[0].keys())
        _write_csv(output_root / "combined_phase_log.csv", merged_rows, fieldnames)
    if summary_rows:
        _write_csv(output_root / "phase_summary.csv", summary_rows, list(summary_rows[0].keys()))
    return {
        "runtime_dir": runtime_dir,
        "phase_plan": output_root / "phase_plan.csv",
        "combined_log": output_root / "combined_phase_log.csv",
        "phase_summary": output_root / "phase_summary.csv",
    }


def _run_independent(
    output_root: Path,
    python_exec: str,
    phases: List[PhaseSpec],
    save_interval: int,
    num_envs: Optional[int],
    dry_run: bool,
) -> Dict[str, Path]:
    summary_rows: List[Dict[str, str]] = []
    merged_rows: List[Dict[str, str]] = []

    if dry_run:
        _write_phase_plan(output_root / "phase_plan.csv", phases)
        return {"phase_plan": output_root / "phase_plan.csv"}

    for phase in phases:
        runtime_dir = output_root / f"runtime_phase_{phase.phase_id}"
        runtime_dir.mkdir(parents=True, exist_ok=True)
        _copy_runtime_tree(runtime_dir)

        cfg_path = runtime_dir / "config.yaml"
        cfg = _load_cfg(cfg_path)
        phase_log_name = f"phase_{phase.phase_id}_{phase.name}.csv"
        phase_local = PhaseSpec(
            phase_id=phase.phase_id,
            name=phase.name,
            start_step=0,
            end_step=phase.span_steps,
            beta=phase.beta,
            gate_enabled=phase.gate_enabled,
            reward_w1=phase.reward_w1,
        )
        _prepare_phase_cfg(
            cfg,
            phase=phase_local,
            phase_log_name=phase_log_name,
            checkpoint_dir="phase_probe_ckpts",
            save_interval=save_interval,
            num_envs=num_envs,
            resume=False,
        )
        _save_cfg(cfg_path, cfg)

        stdout_path = output_root / f"phase_{phase.phase_id}_{phase.name}.stdout.log"
        exit_code = _run_train(runtime_dir, python_exec=python_exec, stdout_path=stdout_path)
        train_log_path = runtime_dir / "logs" / phase_log_name
        rows = _read_csv_rows(train_log_path)
        merged_rows.extend(_derive_augmented_rows(rows, phase))
        summary_rows.append(_phase_summary(rows, phase, exit_code))

    _write_phase_plan(output_root / "phase_plan.csv", phases)
    if merged_rows:
        _write_csv(output_root / "combined_phase_log.csv", merged_rows, list(merged_rows[0].keys()))
    if summary_rows:
        _write_csv(output_root / "phase_summary.csv", summary_rows, list(summary_rows[0].keys()))
    return {
        "phase_plan": output_root / "phase_plan.csv",
        "combined_log": output_root / "combined_phase_log.csv",
        "phase_summary": output_root / "phase_summary.csv",
    }


def _write_trunk_branch_plan(path: Path, trunk_steps: int, branch_steps: int, branches: List[BranchSpec]) -> None:
    rows = [
        {
            "kind": "trunk",
            "id": "0",
            "name": "trunk",
            "start_step": "0",
            "end_step": str(trunk_steps),
            "span_steps": str(trunk_steps),
            "beta": "",
            "gate_enabled": "",
            "reward_w1": "",
        }
    ]
    for branch in branches:
        rows.append(
            {
                "kind": "branch",
                "id": str(branch.branch_id),
                "name": branch.name,
                "start_step": str(trunk_steps),
                "end_step": str(trunk_steps + branch_steps),
                "span_steps": str(branch_steps),
                "beta": _fmt(branch.beta),
                "gate_enabled": "1" if branch.gate_enabled else "0",
                "reward_w1": _fmt(branch.reward_w1),
            }
        )
    _write_csv(
        path,
        rows,
        ["kind", "id", "name", "start_step", "end_step", "span_steps", "beta", "gate_enabled", "reward_w1"],
    )


def _run_trunk_branch(
    output_root: Path,
    python_exec: str,
    total_steps: int,
    trunk_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    dry_run: bool,
) -> Dict[str, Path]:
    branches = _default_branches()
    branch_count = len(branches)
    if int(total_steps) <= 0:
        raise ValueError("total_steps must be positive.")
    if int(trunk_steps) <= 0:
        raise ValueError("trunk_steps must be positive.")
    if int(trunk_steps) >= int(total_steps):
        raise ValueError("trunk_steps must be smaller than total_steps.")
    branch_steps = int((total_steps - trunk_steps) / branch_count)
    if trunk_steps <= 0 or branch_steps <= 0 or (trunk_steps + branch_steps * branch_count) != int(total_steps):
        raise ValueError("Invalid trunk/branch budget split.")

    if dry_run:
        _write_trunk_branch_plan(output_root / "trunk_branch_plan.csv", trunk_steps, branch_steps, branches)
        return {"plan": output_root / "trunk_branch_plan.csv"}

    trunk_dir = output_root / "trunk"
    branches_root = output_root / "branches"
    trunk_dir.mkdir(parents=True, exist_ok=True)
    branches_root.mkdir(parents=True, exist_ok=True)

    _copy_runtime_tree(trunk_dir)
    trunk_cfg_path = trunk_dir / "config.yaml"
    trunk_cfg = _load_cfg(trunk_cfg_path)
    _prepare_trunk_cfg(trunk_cfg, trunk_steps=trunk_steps, save_interval=save_interval, num_envs=num_envs)
    _save_cfg(trunk_cfg_path, trunk_cfg)
    trunk_stdout = trunk_dir / "logs" / "train.stdout.log"
    trunk_exit = _run_train(trunk_dir, python_exec=python_exec, stdout_path=trunk_stdout)
    trunk_log = trunk_dir / "logs" / "train_log.csv"
    trunk_rows = _read_csv_rows(trunk_log)

    branch_summary_rows: List[Dict[str, str]] = []
    merged_rows: List[Dict[str, str]] = []
    trunk_summary_row: Optional[Dict[str, str]] = None
    if trunk_rows:
        trunk_summary_row = {
            "step_last": _fmt(_to_float(trunk_rows[-1].get("step"))),
            "exit_code": str(trunk_exit),
            "rows": str(len(trunk_rows)),
            "reward_last": _fmt(_to_float(trunk_rows[-1].get("avg_reward_per_step")), digits=8),
            "replan_ratio_last": _fmt(_to_float(trunk_rows[-1].get("replan_ratio")), digits=8),
            "can_replan_ratio_last": _fmt(_to_float(trunk_rows[-1].get("can_replan_ratio")), digits=8),
            "trigger_given_can_last": _fmt(_to_float(trunk_rows[-1].get("trigger_given_can")), digits=8),
            "invalid_trigger_rate_last": _fmt(_to_float(trunk_rows[-1].get("invalid_trigger_rate")), digits=8),
            "mu_h_mean_last": _fmt(_to_float(trunk_rows[-1].get("mu_h_mean")), digits=8),
            "mu_r_mean_last": _fmt(_to_float(trunk_rows[-1].get("mu_r_mean")), digits=8),
            "std_h_mean_last": _fmt(_to_float(trunk_rows[-1].get("std_h_mean")), digits=8),
            "std_r_mean_last": _fmt(_to_float(trunk_rows[-1].get("std_r_mean")), digits=8),
            "angle_trig_last": _fmt(_to_float(trunk_rows[-1].get("angle_trig")), digits=8),
            "approx_kl_d_last": _fmt(_to_float(trunk_rows[-1].get("approx_kl_d")), digits=8),
            "approx_kl_c_last": _fmt(_to_float(trunk_rows[-1].get("approx_kl_c")), digits=8),
            "entropy_d_last": _fmt(_to_float(trunk_rows[-1].get("entropy_d")), digits=8),
            "entropy_c_last": _fmt(_to_float(trunk_rows[-1].get("entropy_c")), digits=8),
            "update_early_stop_last": _fmt(_to_float(trunk_rows[-1].get("update_early_stop")), digits=8),
        }
    if trunk_exit != 0:
        _write_trunk_branch_plan(output_root / "trunk_branch_plan.csv", trunk_steps, branch_steps, branches)
        if trunk_summary_row:
            _write_csv(output_root / "trunk_summary.csv", [trunk_summary_row], list(trunk_summary_row.keys()))
        return {
            "plan": output_root / "trunk_branch_plan.csv",
            "trunk_log": trunk_log,
            "trunk_summary": output_root / "trunk_summary.csv",
        }

    trunk_ckpt_dir = trunk_dir / "checkpoints"
    for branch in branches:
        branch_dir = branches_root / f"branch_{branch.name}"
        _copy_runtime_tree(branch_dir)
        _copy_dir_contents(trunk_ckpt_dir, branch_dir / "checkpoints")

        branch_cfg_path = branch_dir / "config.yaml"
        branch_cfg = _load_cfg(branch_cfg_path)
        _prepare_branch_cfg(
            branch_cfg,
            branch=branch,
            trunk_steps=trunk_steps,
            branch_steps=branch_steps,
            save_interval=save_interval,
            num_envs=num_envs,
        )
        _save_cfg(branch_cfg_path, branch_cfg)

        branch_stdout = branch_dir / "logs" / "train.stdout.log"
        branch_exit = _run_train(branch_dir, python_exec=python_exec, stdout_path=branch_stdout)
        branch_log = branch_dir / "logs" / "train_log.csv"
        branch_rows = _read_csv_rows(branch_log)
        merged_rows.extend(_branch_augmented_rows(branch_rows, branch, trunk_steps=trunk_steps))
        branch_summary_rows.append(
            _branch_summary(
                branch_rows,
                branch=branch,
                trunk_steps=trunk_steps,
                branch_steps=branch_steps,
                exit_code=branch_exit,
            )
        )

    _write_trunk_branch_plan(output_root / "trunk_branch_plan.csv", trunk_steps, branch_steps, branches)
    if trunk_summary_row:
        _write_csv(output_root / "trunk_summary.csv", [trunk_summary_row], list(trunk_summary_row.keys()))
    if merged_rows:
        _write_csv(output_root / "combined_branch_log.csv", merged_rows, list(merged_rows[0].keys()))
    if branch_summary_rows:
        _write_csv(output_root / "root_cause_summary.csv", branch_summary_rows, list(branch_summary_rows[0].keys()))
    return {
        "plan": output_root / "trunk_branch_plan.csv",
        "trunk_log": trunk_log,
        "trunk_summary": output_root / "trunk_summary.csv",
        "combined_log": output_root / "combined_branch_log.csv",
        "root_cause_summary": output_root / "root_cause_summary.csv",
    }


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Isolated 30M phase-switching root-cause probe for subtrain2."
    )
    p.add_argument("--total-steps", type=int, default=30_000_000)
    p.add_argument("--trunk-steps", type=int, default=5_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument(
        "--mode",
        type=str,
        choices=["trunk_branch", "sequential", "independent"],
        default="trunk_branch",
        help="`trunk_branch` is the recommended 30M split: 5M shared trunk + 5x5M branches. "
        "`sequential` keeps the older one-model staged switch. "
        "`independent` is a stricter but more expensive baseline.",
    )
    p.add_argument(
        "--output-root",
        type=str,
        default="",
        help="Optional experiment output folder. Default: subtrain2/experiments/phase_root_probe_<timestamp>",
    )
    p.add_argument("--dry-run", action="store_true", help="Only materialize the phase plan, do not start training.")
    return p


def main() -> int:
    args = _build_argparser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"phase_root_probe_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "trunk_branch":
        outputs = _run_trunk_branch(
            output_root=output_root,
            python_exec=args.python_exec,
            total_steps=args.total_steps,
            trunk_steps=args.trunk_steps,
            save_interval=args.save_interval,
            num_envs=args.num_envs,
            dry_run=bool(args.dry_run),
        )
    elif args.mode == "sequential":
        phases = _default_phases(args.total_steps)
        outputs = _run_sequential(
            output_root=output_root,
            python_exec=args.python_exec,
            phases=phases,
            save_interval=args.save_interval,
            num_envs=args.num_envs,
            dry_run=bool(args.dry_run),
        )
    else:
        phases = _default_phases(args.total_steps)
        outputs = _run_independent(
            output_root=output_root,
            python_exec=args.python_exec,
            phases=phases,
            save_interval=args.save_interval,
            num_envs=args.num_envs,
            dry_run=bool(args.dry_run),
        )

    print(f"mode={args.mode}")
    print(f"output_root={output_root}")
    for key, value in outputs.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
