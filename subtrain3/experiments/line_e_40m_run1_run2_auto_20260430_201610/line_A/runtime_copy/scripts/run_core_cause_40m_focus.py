#!/usr/bin/env python3
"""
Focused 40M root-cause diagnosis for:
- early reward plateau (already observed in historical logs),
- post-plateau policy drift,
- non-convergent replan ratio,
- oscillating discrete entropy.

Design goal:
- no shared trunk burn;
- no gate/KL/batch/map diversity re-test;
- start directly from an existing plateau-stage checkpoint;
- spend all new steps on targeted hypotheses.

Default budget:
- 4 branches x 10M = 40M new environment steps.

Branches:
- b0_baseline: continue current H-line setting.
- b1_reward_agg_fix: decision reward uses inner-step aggregates (runtime patch only).
- b2_entropy_strategy: adaptive entropy + anti-collapse tuned for post-plateau stability.
- b3_policy_frozen_eval: post-plateau freeze (all LR=0) to test optimizer-induced drift.

All training artifacts are isolated under the experiment output directory.
Main codebase files are never modified.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from torch.distributions import Categorical, Normal


ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = [
    "train.py",
    "config.yaml",
    "env",
    "planner",
    "model",
    "utils",
]

DEFAULT_SOURCE_RUNTIME_CANDIDATES = [
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131355" / "version_h_from_f_w2_1" / "runtime_copy",
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131315" / "version_h_from_f_w2_1" / "runtime_copy",
    ROOT / "experiments" / "line_f_from_e_20260423_215421" / "version_f_no_gate_w1_3_value_penalty_low_entropy" / "runtime_copy",
]


@dataclass(frozen=True)
class BranchSpec:
    branch_id: int
    name: str
    mode: str
    steps: int


def _to_float(v) -> Optional[float]:
    try:
        if v is None:
            return None
        s = str(v).strip()
        if s == "":
            return None
        return float(s)
    except Exception:
        return None


def _to_int(v) -> Optional[int]:
    fv = _to_float(v)
    if fv is None:
        return None
    try:
        return int(round(float(fv)))
    except Exception:
        return None


def _fmt(v, digits: int = 6) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if (not np.isfinite(v)):
            return ""
        return f"{v:.{digits}f}"
    return str(v)


def _safe_mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in vals if x is not None]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


def _safe_std(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in vals if x is not None]
    if not xs:
        return None
    return float(np.std(np.asarray(xs, dtype=np.float64)))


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


def _read_rows(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append({str(k).replace("\ufeff", "").replace("\r", ""): v for k, v in row.items()})
    return rows


def _write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})


def _select_source_runtime(user_path: str) -> Path:
    if str(user_path).strip():
        p = Path(user_path).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--source-runtime not found: {p}")
        if not (p / "config.yaml").exists():
            raise FileNotFoundError(f"source runtime missing config.yaml: {p}")
        if not (p / "checkpoints").exists():
            raise FileNotFoundError(f"source runtime missing checkpoints/: {p}")
        return p
    for p in DEFAULT_SOURCE_RUNTIME_CANDIDATES:
        if p.exists() and (p / "config.yaml").exists() and (p / "checkpoints").exists():
            return p.resolve()
    raise FileNotFoundError("No valid default source runtime candidate found.")


def _scan_checkpoint_steps(ckpt_dir: Path) -> List[int]:
    out: List[int] = []
    for f in ckpt_dir.glob("model_step_*.pth"):
        m = re.search(r"model_step_(\d+)\.pth$", f.name)
        if m:
            out.append(int(m.group(1)))
    out = sorted(set(out))
    return out


def _choose_resume_checkpoint(ckpt_dir: Path, target_step: int) -> Tuple[Path, int]:
    steps = _scan_checkpoint_steps(ckpt_dir)
    if not steps:
        raise FileNotFoundError(f"No checkpoints under {ckpt_dir}")
    if int(target_step) <= 0:
        s = int(steps[-1])
        return ckpt_dir / f"model_step_{s}.pth", s
    cands = [s for s in steps if s <= int(target_step)]
    if not cands:
        raise RuntimeError(f"No checkpoint <= target step {target_step} under {ckpt_dir}")
    s = int(cands[-1])
    return ckpt_dir / f"model_step_{s}.pth", s


def _copy_single_checkpoint(src_ckpt: Path, dst_ckpt_dir: Path) -> None:
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_ckpt, dst_ckpt_dir / src_ckpt.name)


def _prepare_common_cfg(
    cfg: dict,
    total_steps: int,
    resume_step: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    gpu_amp: bool,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train = cfg["train"]
    env = cfg["env"]

    train["total_steps"] = int(total_steps)
    train["resume_from_checkpoint"] = True
    train["resume_max_step"] = int(resume_step)
    train["log_csv_path"] = "logs/train_log.csv"
    train["checkpoint_dir"] = "checkpoints"
    train["save_interval"] = int(save_interval)

    if num_envs is not None:
        train["num_envs"] = int(num_envs)
        train["auto_num_envs"] = False
    if torch_num_threads is not None:
        train["torch_num_threads"] = int(torch_num_threads)

    train["use_amp"] = bool(gpu_amp)
    train["amp_dtype"] = str(train.get("amp_dtype", "float16"))

    env["use_disk_map_bank"] = bool(env.get("use_disk_map_bank", True))
    if str(env.get("disk_map_bank_dir", "")).strip() == "":
        env["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _apply_branch_mode(cfg: dict, mode: str) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train = cfg["train"]

    if mode == "baseline":
        return

    if mode == "reward_agg_fix":
        return

    if mode == "entropy_strategy":
        train["entropy_adapt_enabled"] = True
        train["anti_collapse_enabled"] = True

        # Stabilize post-plateau entropy oscillation with tighter bounds.
        train["entropy_coef_d"] = float(train.get("entropy_coef_d", 0.01))
        train["entropy_coef_c"] = float(train.get("entropy_coef_c", 0.001))
        train["entropy_coef_d_min"] = 0.004
        train["entropy_coef_d_max"] = 0.020
        train["entropy_coef_c_min"] = 0.0001
        train["entropy_coef_c_max"] = 0.004
        train["entropy_adapt_step_up"] = 0.0006
        train["entropy_adapt_step_down"] = 0.0006
        train["entropy_adapt_step_up_c"] = 0.0003
        train["entropy_adapt_step_down_c"] = 0.0003

        # Soften anti-collapse trigger to avoid sharp oscillatory boosts.
        train["anti_collapse_patience_updates"] = 4
        train["anti_collapse_can_replan_min"] = 0.85
        train["anti_collapse_sampled_rr_min"] = 0.16
        train["anti_collapse_trigger_given_can_min"] = 0.16
        train["anti_collapse_entropy_d_boost"] = 0.018
        train["anti_collapse_entropy_c_boost"] = 0.003
        train["anti_collapse_entropy_d_step"] = 0.0008
        train["anti_collapse_entropy_c_step"] = 0.0004
        return

    if mode == "policy_frozen_eval":
        # Freeze all parameter updates after plateau-stage resume.
        train["lr"] = 0.0
        train["continuous_mu_lr"] = 0.0
        train["continuous_logstd_lr"] = 0.0
        train["ppo_epochs"] = 1
        train["entropy_adapt_enabled"] = False
        train["anti_collapse_enabled"] = False
        train["entropy_coef_d_fixed"] = float(train.get("entropy_coef_d", 0.01))
        train["entropy_coef_c_fixed"] = float(train.get("entropy_coef_c", 0.001))
        return

    raise ValueError(f"unknown branch mode: {mode}")


def _patch_reward_aggregation(shared_env_path: Path) -> None:
    text = shared_env_path.read_text(encoding="utf-8")
    marker = "# [RC40M-FOCUS] aggregated inner-step decision reward patch"
    if marker in text:
        return

    old_init = (
        "        first_info = {}\n"
        "        terminal_r_term = 0.0\n"
        "        decision_term_goal = 0.0\n"
        "        decision_term_invalid = 0.0\n"
    )
    new_init = (
        "        first_info = {}\n"
        "        terminal_r_term = 0.0\n"
        "        decision_term_goal = 0.0\n"
        "        decision_term_invalid = 0.0\n"
        "        # [RC40M-FOCUS] aggregated inner-step decision reward patch\n"
        "        sum_r_task = 0.0\n"
        "        sum_r_reg = 0.0\n"
        "        sum_r_replan_pen = 0.0\n"
    )
    if old_init not in text:
        raise RuntimeError("reward-agg patch failed: init block not found")
    text = text.replace(old_init, new_init, 1)

    old_loop_tail = (
        "            decision_term_invalid = max(\n"
        "                decision_term_invalid,\n"
        "                float(info.get(\"term_invalid\", 1.0 if cur_r_term < -0.5 else 0.0)),\n"
        "            )\n"
        "            steps_taken += 1\n"
    )
    new_loop_tail = (
        "            decision_term_invalid = max(\n"
        "                decision_term_invalid,\n"
        "                float(info.get(\"term_invalid\", 1.0 if cur_r_term < -0.5 else 0.0)),\n"
        "            )\n"
        "            sum_r_task += float(info.get(\"r_task\", 0.0))\n"
        "            sum_r_reg += float(info.get(\"r_reg\", 0.0))\n"
        "            sum_r_replan_pen += float(info.get(\"r_replan_value_penalty\", 0.0))\n"
        "            steps_taken += 1\n"
    )
    if old_loop_tail not in text:
        raise RuntimeError("reward-agg patch failed: loop block not found")
    text = text.replace(old_loop_tail, new_loop_tail, 1)

    old_dec = (
        "            r_task_dec = float(decision_info.get(\"r_task\", 0.0))\n"
        "            r_reg_dec = float(decision_info.get(\"r_reg\", 0.0))\n"
        "            r_term_dec = float(decision_info.get(\"r_term\", 0.0))\n"
        "            r_replan_pen_dec = float(decision_info.get(\"r_replan_value_penalty\", 0.0))\n"
        "            decision_reward = (w1 * r_task_dec) + (w2 * r_term_dec) + r_reg_dec + r_replan_pen_dec\n"
    )
    new_dec = (
        "            denom = float(max(1, steps_taken))\n"
        "            r_task_dec = float(sum_r_task / denom)\n"
        "            r_reg_dec = float(sum_r_reg / denom)\n"
        "            r_term_dec = float(decision_info.get(\"r_term\", 0.0))\n"
        "            r_replan_pen_dec = float(sum_r_replan_pen / denom)\n"
        "            decision_info[\"r_task\"] = float(r_task_dec)\n"
        "            decision_info[\"r_reg\"] = float(r_reg_dec)\n"
        "            decision_info[\"r_replan_value_penalty\"] = float(r_replan_pen_dec)\n"
        "            decision_reward = (w1 * r_task_dec) + (w2 * r_term_dec) + r_reg_dec + r_replan_pen_dec\n"
    )
    if old_dec not in text:
        raise RuntimeError("reward-agg patch failed: decision block not found")
    text = text.replace(old_dec, new_dec, 1)

    shared_env_path.write_text(text, encoding="utf-8")


def _patch_train_lr_override(train_py_path: Path) -> None:
    text = train_py_path.read_text(encoding="utf-8")
    marker = "# [RC40M-FOCUS] optimizer lr override helper"
    if marker not in text:
        hook = (
            "\n\n"
            "def _override_optimizer_lrs(agent, train_cfg):\n"
            "    # [RC40M-FOCUS] optimizer lr override helper\n"
            "    base_lr = float(train_cfg.get(\"lr\", 3e-4))\n"
            "    cont_mu_lr = float(train_cfg.get(\"continuous_mu_lr\", base_lr))\n"
            "    cont_logstd_lr = float(train_cfg.get(\"continuous_logstd_lr\", cont_mu_lr))\n"
            "    groups = list(getattr(agent.optimizer, \"param_groups\", []))\n"
            "    if len(groups) >= 1:\n"
            "        groups[0][\"lr\"] = float(base_lr)\n"
            "    if len(groups) >= 2:\n"
            "        groups[1][\"lr\"] = float(cont_mu_lr)\n"
            "    if len(groups) >= 3:\n"
            "        groups[2][\"lr\"] = float(cont_logstd_lr)\n"
            "    print(\n"
            "        f\"🔧 LR override(after resume) | base={base_lr:.6f} | \"\n"
            "        f\"cont_mu={cont_mu_lr:.6f} | cont_logstd={cont_logstd_lr:.6f}\"\n"
            "    )\n"
        )
        if "\ndef main():\n" not in text:
            raise RuntimeError("train.py patch failed: main() anchor missing")
        text = text.replace("\ndef main():\n", hook + "\ndef main():\n", 1)

    call_marker = "# [RC40M-FOCUS] apply lr override after optional resume"
    if call_marker not in text:
        anchor = "    log_csv_path = str(config[\"train\"].get(\"log_csv_path\", \"logs/train_log.csv\"))\n"
        insert = (
            "    # [RC40M-FOCUS] apply lr override after optional resume\n"
            "    _override_optimizer_lrs(agent, config[\"train\"])\n"
        )
        if anchor not in text:
            raise RuntimeError("train.py patch failed: log_csv_path anchor missing")
        text = text.replace(anchor, insert + anchor, 1)

    train_py_path.write_text(text, encoding="utf-8")


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path, gpu_id: int) -> int:
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if int(gpu_id) >= 0:
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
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


def _moving_average(arr: np.ndarray, window: int) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float64).reshape(-1)
    if x.size <= 0:
        return x
    w = int(max(1, window))
    if (w <= 1) or (x.size < 3):
        return x.copy()
    if x.size < w:
        w = int(max(1, x.size))
    kernel = np.ones((w,), dtype=np.float64) / float(w)
    return np.convolve(x, kernel, mode="same")


def _linear_slope(step_arr: np.ndarray, y_arr: np.ndarray) -> float:
    x = np.asarray(step_arr, dtype=np.float64).reshape(-1)
    y = np.asarray(y_arr, dtype=np.float64).reshape(-1)
    if (x.size < 2) or (y.size != x.size):
        return 0.0
    x0 = x - float(x.mean())
    y0 = y - float(y.mean())
    den = float(np.dot(x0, x0))
    if den <= 1e-12:
        return 0.0
    return float(np.dot(x0, y0) / den)


def _sign_change_rate(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=np.float64).reshape(-1)
    if arr.size < 4:
        return 0.0
    d = np.diff(arr)
    s = np.sign(d)
    s = s[s != 0]
    if s.size < 2:
        return 0.0
    return float(np.mean(s[1:] != s[:-1]))


def _detect_plateau_step(
    steps: np.ndarray,
    rewards: np.ndarray,
    smooth_window: int = 9,
    warmup_frac: float = 0.20,
    patience_rows: int = 35,
    eps_reward: float = 0.01,
) -> Optional[int]:
    if (steps.size <= 0) or (rewards.size != steps.size):
        return None
    sm = _moving_average(rewards, int(max(1, smooth_window)))
    n = int(sm.size)
    warm = int(min(max(0, round(float(warmup_frac) * n)), max(0, n - 1)))
    patience = int(max(3, patience_rows))
    best = float(sm[warm])
    stale = 0
    for i in range(warm + 1, n):
        cur = float(sm[i])
        if cur > (best + float(eps_reward)):
            best = cur
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            return int(steps[i - patience + 1])
    return None


def _summarize_branch(rows_all: List[Dict[str, str]], resume_step: int, target_kl_c: float) -> Dict[str, Optional[float]]:
    rows = [r for r in rows_all if (_to_float(r.get("step")) or -1.0) >= float(resume_step)]
    out: Dict[str, Optional[float]] = {
        "rows_total": int(len(rows)),
        "step_first": None,
        "step_last": None,
        "reward_last": None,
        "reward_tail20": None,
        "reward_slope_per1m": None,
        "plateau_step": None,
        "replan_ratio_last": None,
        "trigger_given_can_last": None,
        "can_replan_ratio_last": None,
        "entropy_d_last": None,
        "entropy_c_last": None,
        "mu_h_mean_last": None,
        "mu_r_mean_last": None,
        "std_r_mean_last": None,
        "approx_kl_c_last": None,
        "update_early_stop_last": None,
        "drift_score": None,
        "replan_nonconv_score": None,
        "entropy_osc_score": None,
        "replan_ratio_tail20": None,
        "trigger_given_can_tail20": None,
        "entropy_d_tail20": None,
        "update_early_stop_tail20": None,
    }
    if not rows:
        return out

    last = rows[-1]
    steps = np.asarray([_to_float(r.get("step")) for r in rows], dtype=np.float64)
    reward = np.asarray([_to_float(r.get("avg_reward_per_step")) for r in rows], dtype=np.float64)
    rr = np.asarray([_to_float(r.get("replan_ratio")) for r in rows], dtype=np.float64)
    tgc = np.asarray([_to_float(r.get("trigger_given_can")) for r in rows], dtype=np.float64)
    entd = np.asarray([_to_float(r.get("entropy_d")) for r in rows], dtype=np.float64)
    muh = np.asarray([_to_float(r.get("mu_h_mean")) for r in rows], dtype=np.float64)
    mur = np.asarray([_to_float(r.get("mu_r_mean")) for r in rows], dtype=np.float64)
    stdr = np.asarray([_to_float(r.get("std_r_mean")) for r in rows], dtype=np.float64)
    klc = np.asarray([_to_float(r.get("approx_kl_c")) for r in rows], dtype=np.float64)

    mask = np.isfinite(steps) & np.isfinite(reward)
    step_s = steps[mask]
    rew_s = reward[mask]
    if step_s.size <= 0:
        return out

    pstep = _detect_plateau_step(step_s, rew_s)
    slope_reward = float(_linear_slope(step_s, rew_s) * 1_000_000.0)

    # Drift score.
    m1 = np.isfinite(muh)
    m2 = np.isfinite(mur)
    m3 = np.isfinite(stdr)
    m4 = np.isfinite(klc)
    h_range_n = float((np.max(muh[m1]) - np.min(muh[m1])) / 4.5) if np.sum(m1) > 1 else 0.0
    r_range_n = float((np.max(mur[m2]) - np.min(mur[m2])) / 3.4) if np.sum(m2) > 1 else 0.0
    stdr_cv = float(np.std(stdr[m3]) / max(1e-6, np.mean(stdr[m3]))) if np.sum(m3) > 1 else 0.0
    klc_norm = float(np.mean(np.abs(klc[m4])) / max(1e-6, float(target_kl_c))) if np.sum(m4) > 0 else 0.0
    drift_score = float((0.30 * h_range_n) + (0.35 * r_range_n) + (0.20 * stdr_cv) + (0.15 * klc_norm))

    # Replan non-convergence score.
    tail_n = min(len(rows), 120)
    rr_t = rr[-tail_n:]
    tgc_t = tgc[-tail_n:]
    st_t = steps[-tail_n:]
    mrr = np.isfinite(rr_t) & np.isfinite(st_t)
    mtg = np.isfinite(tgc_t)
    rr_std = float(np.std(rr_t[mrr])) if np.sum(mrr) > 0 else 0.0
    tgc_std = float(np.std(tgc_t[mtg])) if np.sum(mtg) > 0 else 0.0
    rr_slope = float(_linear_slope(st_t[mrr], rr_t[mrr]) * 1_000_000.0) if np.sum(mrr) >= 3 else 0.0
    replan_nonconv_score = float(rr_std + (0.8 * tgc_std) + (0.2 * abs(rr_slope)))

    # Discrete entropy oscillation score.
    ent_t = entd[-tail_n:]
    m_ent = np.isfinite(ent_t) & np.isfinite(st_t)
    ent_std = float(np.std(ent_t[m_ent])) if np.sum(m_ent) > 0 else 0.0
    ent_slope = float(_linear_slope(st_t[m_ent], ent_t[m_ent]) * 1_000_000.0) if np.sum(m_ent) >= 3 else 0.0
    ent_sgr = _sign_change_rate(_moving_average(ent_t[m_ent], 5)) if np.sum(m_ent) >= 6 else 0.0
    entropy_osc_score = float(ent_std + (0.40 * ent_sgr) + (0.15 * abs(ent_slope)))

    out.update(
        {
            "rows_total": int(len(rows)),
            "step_first": _to_int(rows[0].get("step")),
            "step_last": _to_int(last.get("step")),
            "reward_last": _to_float(last.get("avg_reward_per_step")),
            "reward_tail20": _safe_mean(_to_float(r.get("avg_reward_per_step")) for r in rows[-20:]),
            "reward_slope_per1m": slope_reward,
            "plateau_step": int(pstep) if pstep is not None else None,
            "replan_ratio_last": _to_float(last.get("replan_ratio")),
            "trigger_given_can_last": _to_float(last.get("trigger_given_can")),
            "can_replan_ratio_last": _to_float(last.get("can_replan_ratio")),
            "entropy_d_last": _to_float(last.get("entropy_d")),
            "entropy_c_last": _to_float(last.get("entropy_c")),
            "mu_h_mean_last": _to_float(last.get("mu_h_mean")),
            "mu_r_mean_last": _to_float(last.get("mu_r_mean")),
            "std_r_mean_last": _to_float(last.get("std_r_mean")),
            "approx_kl_c_last": _to_float(last.get("approx_kl_c")),
            "update_early_stop_last": _to_float(last.get("update_early_stop")),
            "drift_score": drift_score,
            "replan_nonconv_score": replan_nonconv_score,
            "entropy_osc_score": entropy_osc_score,
            "replan_ratio_tail20": _safe_mean(_to_float(r.get("replan_ratio")) for r in rows[-20:]),
            "trigger_given_can_tail20": _safe_mean(_to_float(r.get("trigger_given_can")) for r in rows[-20:]),
            "entropy_d_tail20": _safe_mean(_to_float(r.get("entropy_d")) for r in rows[-20:]),
            "update_early_stop_tail20": _safe_mean(_to_float(r.get("update_early_stop")) for r in rows[-20:]),
        }
    )
    return out


def _norm_gain(delta: Optional[float], ref_scale: Optional[float]) -> float:
    if delta is None:
        return 0.0
    s = float(abs(ref_scale) if (ref_scale is not None) else 1.0)
    s = max(1e-6, s)
    return float(delta / s)


def _build_root_cause_report(branch_rows: List[Dict[str, str]]) -> Tuple[List[Dict[str, str]], Dict[str, object]]:
    by_name = {r.get("branch_name", ""): r for r in branch_rows}
    base = by_name.get("b0_baseline")
    if base is None:
        raise RuntimeError("baseline summary missing")

    b_reward_slope = _to_float(base.get("reward_slope_per1m"))
    b_drift = _to_float(base.get("drift_score"))
    b_replan = _to_float(base.get("replan_nonconv_score"))
    b_entosc = _to_float(base.get("entropy_osc_score"))
    b_eval_gap = _to_float(base.get("eval_det_minus_stoch_reward"))

    hypotheses = [
        ("b1_reward_agg_fix", "decision_reward_short_horizon_bias"),
        ("b2_entropy_strategy", "entropy_control_mismatch"),
        ("b3_policy_frozen_eval", "optimizer_induced_post_plateau_drift"),
    ]

    ranking_rows: List[Dict[str, str]] = []
    for bname, cause in hypotheses:
        r = by_name.get(bname, {})
        s_reward = _to_float(r.get("reward_slope_per1m"))
        s_drift = _to_float(r.get("drift_score"))
        s_replan = _to_float(r.get("replan_nonconv_score"))
        s_entosc = _to_float(r.get("entropy_osc_score"))
        s_gap = _to_float(r.get("eval_det_minus_stoch_reward"))

        d_reward = (s_reward - b_reward_slope) if (s_reward is not None and b_reward_slope is not None) else None
        d_drift = (b_drift - s_drift) if (s_drift is not None and b_drift is not None) else None
        d_replan = (b_replan - s_replan) if (s_replan is not None and b_replan is not None) else None
        d_entosc = (b_entosc - s_entosc) if (s_entosc is not None and b_entosc is not None) else None
        d_gap = (b_eval_gap - s_gap) if (s_gap is not None and b_eval_gap is not None) else None

        g_reward = _norm_gain(d_reward, max(1e-3, abs(b_reward_slope or 1.0)))
        g_drift = _norm_gain(d_drift, max(1e-6, abs(b_drift or 1.0)))
        g_replan = _norm_gain(d_replan, max(1e-6, abs(b_replan or 1.0)))
        g_entosc = _norm_gain(d_entosc, max(1e-6, abs(b_entosc or 1.0)))
        g_gap = _norm_gain(d_gap, max(1e-3, abs(b_eval_gap or 1.0)))

        score = float(
            (0.25 * g_reward)
            + (0.25 * g_drift)
            + (0.25 * g_replan)
            + (0.15 * g_entosc)
            + (0.10 * g_gap)
        )

        ranking_rows.append(
            {
                "branch_name": bname,
                "hypothesized_cause": cause,
                "delta_reward_slope_per1m": _fmt(d_reward, 6),
                "delta_drift_score": _fmt(d_drift, 6),
                "delta_replan_nonconv": _fmt(d_replan, 6),
                "delta_entropy_osc": _fmt(d_entosc, 6),
                "delta_eval_det_minus_stoch_gap": _fmt(d_gap, 6),
                "gain_reward": _fmt(g_reward, 6),
                "gain_drift": _fmt(g_drift, 6),
                "gain_replan": _fmt(g_replan, 6),
                "gain_entropy_osc": _fmt(g_entosc, 6),
                "gain_eval_gap": _fmt(g_gap, 6),
                "support_score": _fmt(score, 6),
            }
        )

    ranking_rows.sort(key=lambda x: float(_to_float(x.get("support_score")) or -1e9), reverse=True)
    top = ranking_rows[0] if ranking_rows else {}

    report = {
        "baseline": {
            "reward_slope_per1m": b_reward_slope,
            "drift_score": b_drift,
            "replan_nonconv_score": b_replan,
            "entropy_osc_score": b_entosc,
            "eval_det_minus_stoch_reward": b_eval_gap,
        },
        "top_supported_cause": top.get("hypothesized_cause"),
        "top_branch": top.get("branch_name"),
        "top_support_score": _to_float(top.get("support_score")),
        "note": (
            "support_score>0 means this branch reduced post-plateau instability versus baseline. "
            "If all support_score<=0, this 40M focused matrix is inconclusive."
        ),
        "ranking": ranking_rows,
    }
    return ranking_rows, report


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_eval_net(cfg: dict, device: torch.device):
    from model.network import SharedControlNet

    train = cfg.get("train", {})
    env = cfg.get("env", {})
    net = SharedControlNet(
        history_len=int(env.get("H_h", 20)),
        plan_len=int(env.get("H_r", 100)),
        ppo_param_init=bool(train.get("ppo_param_init", True)),
        actor_head_scale=float(train.get("actor_head_scale", 0.01)),
        critic_head_scale=float(train.get("critic_head_scale", 1.0)),
        init_logstd=float(train.get("init_logstd", -1.0)),
        logstd_min=float(train.get("logstd_min", -3.0)),
        logstd_max=float(train.get("logstd_max", 0.2)),
        activation_fn=str(train.get("activation_fn", "relu")),
        activation_negative_slope=float(train.get("activation_negative_slope", 0.01)),
    ).to(device)
    return net


def _policy_action(net, state_map, state_vec, device: torch.device, deterministic: bool):
    low = torch.as_tensor([0.5, 0.1], dtype=torch.float32, device=device).view(1, 2)
    span = torch.as_tensor([4.5, 3.4], dtype=torch.float32, device=device).view(1, 2)
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        dist_d = Categorical(logits=logits)
        entropy_d = float(dist_d.entropy().item())
        if deterministic:
            a_d = int(torch.argmax(logits, dim=-1).item())
            z = mu_raw
        else:
            a_d = int(dist_d.sample().item())
            z = Normal(mu_raw, std).sample()
        a_c = (low + span * torch.sigmoid(z)).squeeze(0).cpu().numpy().astype(np.float32)
    h = float(np.clip(float(a_c[0]), 0.5, 5.0))
    r = float(np.clip(float(a_c[1]), 0.1, 3.5))
    return a_d, h, r, entropy_d


def _rollout_eval_episode(cfg: dict, net, device: torch.device, seed: int, deterministic: bool, max_env_steps: int) -> Dict[str, float]:
    from env.shared_env import SharedEnv

    _set_seed(int(seed))
    env = SharedEnv(copy.deepcopy(cfg))
    state_map, state_vec = env.reset()
    decision_interval = max(1, int(round(float(cfg["env"]["T_decision"]) / max(float(cfg["env"]["delta_t"]), 1e-6))))
    light_inner_reward = bool(cfg.get("train", {}).get("light_inner_reward", False))

    done = False
    env_steps = 0
    decision_rewards: List[float] = []
    triggered: List[float] = []
    can_replan: List[float] = []
    entropy_d_vals: List[float] = []

    while (not done) and (env_steps < int(max_env_steps)):
        a_d, h, r, entd = _policy_action(net, state_map, state_vec, device, deterministic=deterministic)
        (
            next_map,
            next_vec,
            dec_reward,
            done,
            info,
            _robot_pos,
            steps_taken,
        ) = env.rollout_decision(
            int(a_d),
            float(h),
            float(r),
            int(decision_interval),
            light_inner_reward=bool(light_inner_reward),
            return_state=True,
            max_inner_steps=max(0, int(max_env_steps - env_steps)),
        )
        if int(steps_taken) <= 0:
            break
        env_steps += int(steps_taken)
        state_map, state_vec = next_map, next_vec
        decision_rewards.append(float(dec_reward))
        trig = float(info.get("triggered", 0.0))
        can = float(info.get("can_replan", 1.0 if float(info.get("buffer_len", 0.0)) >= float(cfg["env"].get("H_h", 20)) else 0.0))
        triggered.append(trig)
        can_replan.append(can)
        entropy_d_vals.append(float(entd))

    rr = float(np.mean(triggered)) if triggered else 0.0
    can_rr = float(np.mean(can_replan)) if can_replan else 0.0
    if triggered and can_replan:
        trig_arr = np.asarray(triggered, dtype=np.float32)
        can_arr = np.asarray(can_replan, dtype=np.float32)
        den = float(np.sum(can_arr))
        tgc = float(np.sum(trig_arr * can_arr) / den) if den > 1e-6 else 0.0
    else:
        tgc = 0.0

    return {
        "decisions": float(len(decision_rewards)),
        "reward_per_decision": float(np.mean(decision_rewards)) if decision_rewards else 0.0,
        "replan_ratio": rr,
        "can_replan_ratio": can_rr,
        "trigger_given_can": tgc,
        "entropy_d": float(np.mean(entropy_d_vals)) if entropy_d_vals else 0.0,
    }


def _evaluate_checkpoint(
    cfg_path: Path,
    ckpt_path: Path,
    episodes: int,
    max_env_steps: int,
    seed_base: int,
    use_gpu: bool,
) -> Dict[str, float]:
    cfg = _load_cfg(cfg_path)
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    net = _build_eval_net(cfg, device)
    state = torch.load(str(ckpt_path), map_location=device)
    if isinstance(state, dict) and ("net" in state):
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()

    seeds = [int(seed_base + i) for i in range(int(max(1, episodes)))]
    stoch_rows = [
        _rollout_eval_episode(cfg, net, device, seed=sd, deterministic=False, max_env_steps=max_env_steps)
        for sd in seeds
    ]
    det_rows = [
        _rollout_eval_episode(cfg, net, device, seed=sd, deterministic=True, max_env_steps=max_env_steps)
        for sd in seeds
    ]

    def m(rows: List[Dict[str, float]], k: str) -> float:
        if not rows:
            return 0.0
        return float(np.mean([float(r.get(k, 0.0)) for r in rows]))

    stoch_reward = m(stoch_rows, "reward_per_decision")
    det_reward = m(det_rows, "reward_per_decision")

    return {
        "eval_device": 1.0 if device.type == "cuda" else 0.0,
        "eval_episodes": float(len(seeds)),
        "eval_stoch_reward": stoch_reward,
        "eval_stoch_replan_ratio": m(stoch_rows, "replan_ratio"),
        "eval_stoch_trigger_given_can": m(stoch_rows, "trigger_given_can"),
        "eval_stoch_entropy_d": m(stoch_rows, "entropy_d"),
        "eval_det_reward": det_reward,
        "eval_det_replan_ratio": m(det_rows, "replan_ratio"),
        "eval_det_trigger_given_can": m(det_rows, "trigger_given_can"),
        "eval_det_entropy_d": m(det_rows, "entropy_d"),
        "eval_det_minus_stoch_reward": float(det_reward - stoch_reward),
    }


def _find_latest_checkpoint(ckpt_dir: Path) -> Optional[Path]:
    steps = _scan_checkpoint_steps(ckpt_dir)
    if not steps:
        return None
    s = int(steps[-1])
    return ckpt_dir / f"model_step_{s}.pth"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Focused 40M post-plateau root-cause run.")
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--source-runtime", type=str, default="")
    p.add_argument("--resume-step", type=int, default=20_000_000)

    p.add_argument("--branch-steps", type=int, default=10_000_000)
    p.add_argument("--max-total-new-steps", type=int, default=40_000_000)

    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--gpu-amp", action="store_true")

    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--eval-max-env-steps", type=int, default=800)
    p.add_argument("--eval-seed-base", type=int, default=9100)
    p.add_argument("--eval-use-gpu", action="store_true")

    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()

    source_runtime = _select_source_runtime(args.source_runtime)
    source_cfg_path = source_runtime / "config.yaml"
    source_cfg = _load_cfg(source_cfg_path)
    source_ckpt, resume_step_real = _choose_resume_checkpoint(source_runtime / "checkpoints", int(args.resume_step))

    branch_defs = [
        ("b0_baseline", "baseline"),
        ("b1_reward_agg_fix", "reward_agg_fix"),
        ("b2_entropy_strategy", "entropy_strategy"),
        ("b3_policy_frozen_eval", "policy_frozen_eval"),
    ]
    branch_steps = int(args.branch_steps)
    branches = [
        BranchSpec(branch_id=i + 1, name=n, mode=m, steps=branch_steps)
        for i, (n, m) in enumerate(branch_defs)
    ]

    total_new_steps = int(sum(b.steps for b in branches))
    if total_new_steps > int(args.max_total_new_steps):
        raise ValueError(
            f"Requested total new steps {total_new_steps} exceeds --max-total-new-steps={args.max_total_new_steps}."
        )

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if str(args.output_root).strip():
        out_root = Path(args.output_root).resolve()
    else:
        out_root = (ROOT / "experiments" / f"core_cause_40m_focus_{ts}").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    target_kl_c = float(source_cfg.get("train", {}).get("target_kl_c", source_cfg.get("train", {}).get("target_kl", 0.08)))

    plan_rows: List[Dict[str, str]] = [
        {
            "kind": "source",
            "source_runtime": str(source_runtime),
            "source_checkpoint": str(source_ckpt),
            "resume_step_real": str(resume_step_real),
            "branch_steps": str(branch_steps),
            "total_new_steps": str(total_new_steps),
            "base_batch_size": str(source_cfg.get("train", {}).get("batch_size", "")),
            "base_ppo_epochs": str(source_cfg.get("train", {}).get("ppo_epochs", "")),
            "base_mini_batch_size": str(source_cfg.get("train", {}).get("mini_batch_size", "")),
            "base_entropy_adapt_enabled": str(int(bool(source_cfg.get("train", {}).get("entropy_adapt_enabled", False)))),
        }
    ]
    for b in branches:
        plan_rows.append(
            {
                "kind": "branch",
                "source_runtime": str(source_runtime),
                "source_checkpoint": str(source_ckpt),
                "resume_step_real": str(resume_step_real),
                "branch_name": b.name,
                "branch_mode": b.mode,
                "branch_steps": str(b.steps),
                "steps_total_target": str(int(resume_step_real + b.steps)),
                "total_new_steps": str(total_new_steps),
                "base_batch_size": str(source_cfg.get("train", {}).get("batch_size", "")),
                "base_ppo_epochs": str(source_cfg.get("train", {}).get("ppo_epochs", "")),
                "base_mini_batch_size": str(source_cfg.get("train", {}).get("mini_batch_size", "")),
            }
        )
    _write_csv(out_root / "plan.csv", plan_rows)

    print(f"output_root={out_root}")
    print(f"source_runtime={source_runtime}")
    print(f"source_checkpoint={source_ckpt}")
    print(f"resume_step_real={resume_step_real}")
    print(f"total_new_steps={total_new_steps}")
    print("branches=" + ",".join([f"{b.name}:{b.mode}:{b.steps}" for b in branches]))
    if bool(args.dry_run):
        print("dry_run=1")
        return 0

    # Evaluate source checkpoint once for post-plateau anchor.
    source_eval = _evaluate_checkpoint(
        cfg_path=source_cfg_path,
        ckpt_path=source_ckpt,
        episodes=int(args.eval_episodes),
        max_env_steps=int(args.eval_max_env_steps),
        seed_base=int(args.eval_seed_base),
        use_gpu=bool(args.eval_use_gpu),
    )
    _write_csv(
        out_root / "source_eval.csv",
        [
            {
                "source_runtime": str(source_runtime),
                "source_checkpoint": str(source_ckpt),
                "resume_step_real": str(resume_step_real),
                **{k: _fmt(v, 8) for k, v in source_eval.items()},
            }
        ],
    )

    branch_rows_out: List[Dict[str, str]] = []
    for b in branches:
        b_root = out_root / "branches" / b.name
        b_runtime = b_root / "runtime_copy"
        b_logs = b_root / "logs"
        b_root.mkdir(parents=True, exist_ok=True)
        b_logs.mkdir(parents=True, exist_ok=True)

        _copy_runtime_tree(b_runtime)
        _copy_single_checkpoint(source_ckpt, b_runtime / "checkpoints")

        b_cfg = _load_cfg(source_cfg_path)
        _prepare_common_cfg(
            cfg=b_cfg,
            total_steps=int(resume_step_real + b.steps),
            resume_step=int(resume_step_real),
            save_interval=int(args.save_interval),
            num_envs=(int(args.num_envs) if int(args.num_envs) > 0 else None),
            torch_num_threads=(int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None),
            gpu_amp=bool(args.gpu_amp),
        )
        _apply_branch_mode(b_cfg, b.mode)
        _save_cfg(b_runtime / "config.yaml", b_cfg)

        # Runtime-only patches used for focused diagnosis.
        _patch_train_lr_override(b_runtime / "train.py")
        if b.mode == "reward_agg_fix":
            _patch_reward_aggregation(b_runtime / "env" / "shared_env.py")

        b_stdout = b_logs / "train.stdout.log"
        print(f"[branch {b.branch_id}/4] start {b.name} mode={b.mode} target_total={resume_step_real + b.steps}")
        b_exit = _run_train(
            runtime_dir=b_runtime,
            python_exec=str(args.python_exec),
            stdout_path=b_stdout,
            gpu_id=int(args.gpu_id),
        )

        if b_exit != 0:
            print(f"[branch {b.branch_id}/4] failed exit={b_exit} -> stop")
            return int(b_exit)

        b_train_log = b_runtime / "logs" / "train_log.csv"
        b_rows = _read_rows(b_train_log)
        stats = _summarize_branch(b_rows, resume_step=resume_step_real, target_kl_c=target_kl_c)

        last_ckpt = _find_latest_checkpoint(b_runtime / "checkpoints")
        eval_pack = {}
        if last_ckpt is not None:
            eval_pack = _evaluate_checkpoint(
                cfg_path=b_runtime / "config.yaml",
                ckpt_path=last_ckpt,
                episodes=int(args.eval_episodes),
                max_env_steps=int(args.eval_max_env_steps),
                seed_base=int(args.eval_seed_base),
                use_gpu=bool(args.eval_use_gpu),
            )

        rec: Dict[str, str] = {
            "branch_id": str(b.branch_id),
            "branch_name": b.name,
            "branch_mode": b.mode,
            "steps_branch": str(b.steps),
            "steps_total_target": str(int(resume_step_real + b.steps)),
            "exit_code": str(b_exit),
            "resume_step": str(int(resume_step_real)),
            "source_runtime": str(source_runtime),
            "source_checkpoint": str(source_ckpt),
            "runtime_dir": str(b_runtime),
            "stdout_log": str(b_stdout),
            "train_log": str(b_train_log),
            "last_checkpoint": str(last_ckpt) if last_ckpt is not None else "",
            "batch_size": str(b_cfg.get("train", {}).get("batch_size", "")),
            "ppo_epochs": str(b_cfg.get("train", {}).get("ppo_epochs", "")),
            "mini_batch_size": str(b_cfg.get("train", {}).get("mini_batch_size", "")),
            "lr": str(b_cfg.get("train", {}).get("lr", "")),
            "continuous_mu_lr": str(b_cfg.get("train", {}).get("continuous_mu_lr", "")),
            "continuous_logstd_lr": str(b_cfg.get("train", {}).get("continuous_logstd_lr", "")),
            "entropy_adapt_enabled": str(int(bool(b_cfg.get("train", {}).get("entropy_adapt_enabled", False)))),
            "anti_collapse_enabled": str(int(bool(b_cfg.get("train", {}).get("anti_collapse_enabled", False)))),
        }
        for k, v in stats.items():
            if isinstance(v, (int, np.integer)):
                rec[k] = str(int(v))
            elif isinstance(v, (float, np.floating)):
                rec[k] = _fmt(float(v), 8)
            elif v is None:
                rec[k] = ""
            else:
                rec[k] = str(v)
        for k, v in eval_pack.items():
            rec[k] = _fmt(float(v), 8)

        branch_rows_out.append(rec)
        _write_csv(b_root / "summary.csv", [rec])
        print(
            f"[branch {b.branch_id}/4] done {b.name} | "
            f"reward_slope_1m={rec.get('reward_slope_per1m','')} | "
            f"drift={rec.get('drift_score','')} | "
            f"replan_nonconv={rec.get('replan_nonconv_score','')} | "
            f"ent_osc={rec.get('entropy_osc_score','')}"
        )

    _write_csv(out_root / "branch_summary.csv", branch_rows_out)

    ranking_rows, report = _build_root_cause_report(branch_rows_out)
    _write_csv(out_root / "root_cause_ranking.csv", ranking_rows)
    with open(out_root / "root_cause_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"plan_csv={out_root / 'plan.csv'}")
    print(f"source_eval_csv={out_root / 'source_eval.csv'}")
    print(f"branch_summary_csv={out_root / 'branch_summary.csv'}")
    print(f"root_cause_ranking_csv={out_root / 'root_cause_ranking.csv'}")
    print(f"root_cause_report_json={out_root / 'root_cause_report.json'}")
    print(f"top_supported_cause={report.get('top_supported_cause')}")
    print(f"top_branch={report.get('top_branch')}")
    print(f"top_support_score={report.get('top_support_score')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
