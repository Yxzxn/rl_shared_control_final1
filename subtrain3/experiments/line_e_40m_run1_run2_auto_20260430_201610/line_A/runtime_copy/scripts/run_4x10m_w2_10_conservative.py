#!/usr/bin/env python3
"""
4x10M fully automatic experiments for post-plateau stabilization.

Goal:
- keep early fast reward rise,
- then move to slow/stable convergence,
- reduce post-plateau reward oscillation + policy drift + replan/entropy oscillation.

Key constraints from user request:
- no b0 baseline branch from completed H line,
- reward uses F-line setting w2=10 for all runs,
- 4 independent experiments, each 10M steps from scratch,
- suitable for nohup/background GPU execution.

Implementation strategy:
- each 10M experiment is split into two automatic phases:
  phase-1 (pre-plateau): regular PPO
  phase-2 (post-plateau): conservative PPO (variant-specific)
- switch step is selected around observed plateau window (~4.0M-4.8M from H logs).
- all artifacts are isolated under a timestamped experiments folder.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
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

BASE_CFG_CANDIDATES = [
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131355" / "version_h_from_f_w2_1" / "runtime_copy" / "config.yaml",
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131315" / "version_h_from_f_w2_1" / "runtime_copy" / "config.yaml",
    ROOT / "config.yaml",
]


@dataclass(frozen=True)
class ExpSpec:
    exp_id: int
    name: str
    switch_step: int
    phase2_train_overrides: Dict[str, object]
    reward_agg_fix: bool = False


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
        if not np.isfinite(v):
            return ""
        return f"{v:.{digits}f}"
    return str(v)


def _safe_mean(vals: Iterable[Optional[float]]) -> Optional[float]:
    xs = [x for x in vals if x is not None]
    if not xs:
        return None
    return float(sum(xs) / len(xs))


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


def _select_base_cfg(user_cfg: str) -> Path:
    if str(user_cfg).strip():
        p = Path(user_cfg).resolve()
        if not p.exists():
            raise FileNotFoundError(f"--base-config not found: {p}")
        return p
    for p in BASE_CFG_CANDIDATES:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("No valid base config candidate found.")


def _patch_reward_aggregation(shared_env_path: Path) -> None:
    text = shared_env_path.read_text(encoding="utf-8")
    marker = "# [4x10M-W2] aggregated inner-step decision reward patch"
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
        "        # [4x10M-W2] aggregated inner-step decision reward patch\n"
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


def _apply_common_base(cfg: dict, total_steps: int, save_interval: int, num_envs: Optional[int], torch_num_threads: Optional[int], gpu_amp: bool) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train = cfg["train"]
    env = cfg["env"]
    rew = cfg["reward"]

    train["total_steps"] = int(total_steps)
    train["save_interval"] = int(save_interval)
    train["log_csv_path"] = "logs/train_log.csv"
    train["checkpoint_dir"] = "checkpoints"
    train["use_amp"] = bool(gpu_amp)
    train["amp_dtype"] = str(train.get("amp_dtype", "float16"))

    if num_envs is not None:
        train["num_envs"] = int(num_envs)
        train["auto_num_envs"] = False
    if torch_num_threads is not None:
        train["torch_num_threads"] = int(torch_num_threads)

    # User-requested reward shape anchor from F line.
    rew["w2"] = 10.0

    env["use_disk_map_bank"] = bool(env.get("use_disk_map_bank", True))
    if str(env.get("disk_map_bank_dir", "")).strip() == "":
        env["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _apply_train_overrides(cfg: dict, overrides: Dict[str, object]) -> None:
    cfg.setdefault("train", {})
    for k, v in overrides.items():
        cfg["train"][k] = v


def _last_checkpoint_step(ckpt_dir: Path) -> Optional[int]:
    mx = None
    for p in ckpt_dir.glob("model_step_*.pth"):
        m = re.search(r"model_step_(\d+)\.pth$", p.name)
        if not m:
            continue
        s = int(m.group(1))
        mx = s if (mx is None or s > mx) else mx
    return mx


def _linear_slope(step_arr: np.ndarray, y_arr: np.ndarray) -> float:
    x = np.asarray(step_arr, dtype=np.float64).reshape(-1)
    y = np.asarray(y_arr, dtype=np.float64).reshape(-1)
    if x.size < 2 or y.size != x.size:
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


def _moving_average(x: np.ndarray, w: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size <= 0:
        return a
    ww = int(max(1, w))
    if ww <= 1 or a.size < 3:
        return a.copy()
    if a.size < ww:
        ww = int(a.size)
    k = np.ones((ww,), dtype=np.float64) / float(ww)
    return np.convolve(a, k, mode="same")


def _detect_plateau_step(steps: np.ndarray, rewards: np.ndarray) -> Optional[int]:
    if steps.size <= 0 or rewards.size != steps.size:
        return None
    sm = _moving_average(rewards, 9)
    warm = int(min(max(0, round(0.20 * len(sm))), max(0, len(sm) - 1)))
    best = float(sm[warm])
    stale = 0
    for i in range(warm + 1, len(sm)):
        cur = float(sm[i])
        if cur > (best + 0.01):
            best = cur
            stale = 0
        else:
            stale += 1
        if stale >= 35:
            return int(steps[i - 34])
    return None


def _summarize(log_rows: List[Dict[str, str]], switch_step: int, total_steps: int, target_kl_c: float) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "rows_total": int(len(log_rows)),
        "step_last": None,
        "reward_last": None,
        "reward_plateau_step": None,
        "reward_pre_slope_per1m": None,
        "reward_post_slope_per1m": None,
        "reward_tail_std": None,
        "drift_score": None,
        "replan_nonconv_score": None,
        "entropy_osc_score": None,
        "replan_ratio_tail20": None,
        "trigger_given_can_tail20": None,
        "entropy_d_tail20": None,
        "update_early_stop_tail20": None,
    }
    if not log_rows:
        return out

    step = np.asarray([_to_float(r.get("step")) for r in log_rows], dtype=np.float64)
    rew = np.asarray([_to_float(r.get("avg_reward_per_step")) for r in log_rows], dtype=np.float64)
    rr = np.asarray([_to_float(r.get("replan_ratio")) for r in log_rows], dtype=np.float64)
    tgc = np.asarray([_to_float(r.get("trigger_given_can")) for r in log_rows], dtype=np.float64)
    entd = np.asarray([_to_float(r.get("entropy_d")) for r in log_rows], dtype=np.float64)
    muh = np.asarray([_to_float(r.get("mu_h_mean")) for r in log_rows], dtype=np.float64)
    mur = np.asarray([_to_float(r.get("mu_r_mean")) for r in log_rows], dtype=np.float64)
    stdr = np.asarray([_to_float(r.get("std_r_mean")) for r in log_rows], dtype=np.float64)
    klc = np.asarray([_to_float(r.get("approx_kl_c")) for r in log_rows], dtype=np.float64)

    m = np.isfinite(step) & np.isfinite(rew)
    step_s = step[m]
    rew_s = rew[m]
    if step_s.size <= 0:
        return out

    pre = (step_s < float(switch_step))
    post = (step_s >= float(switch_step))
    pre_slope = float(_linear_slope(step_s[pre], rew_s[pre]) * 1_000_000.0) if np.sum(pre) >= 3 else None
    post_slope = float(_linear_slope(step_s[post], rew_s[post]) * 1_000_000.0) if np.sum(post) >= 3 else None
    pstep = _detect_plateau_step(step_s, rew_s)

    tail_n = min(len(log_rows), 120)
    rr_t = rr[-tail_n:]
    tgc_t = tgc[-tail_n:]
    ent_t = entd[-tail_n:]
    st_t = step[-tail_n:]

    mrr = np.isfinite(rr_t) & np.isfinite(st_t)
    mtg = np.isfinite(tgc_t)
    ment = np.isfinite(ent_t) & np.isfinite(st_t)

    rr_std = float(np.std(rr_t[mrr])) if np.sum(mrr) > 0 else 0.0
    tgc_std = float(np.std(tgc_t[mtg])) if np.sum(mtg) > 0 else 0.0
    rr_slope = float(_linear_slope(st_t[mrr], rr_t[mrr]) * 1_000_000.0) if np.sum(mrr) >= 3 else 0.0
    replan_nonconv = float(rr_std + (0.8 * tgc_std) + (0.2 * abs(rr_slope)))

    ent_std = float(np.std(ent_t[ment])) if np.sum(ment) > 0 else 0.0
    ent_slope = float(_linear_slope(st_t[ment], ent_t[ment]) * 1_000_000.0) if np.sum(ment) >= 3 else 0.0
    ent_sgr = _sign_change_rate(_moving_average(ent_t[ment], 5)) if np.sum(ment) >= 6 else 0.0
    ent_osc = float(ent_std + (0.40 * ent_sgr) + (0.15 * abs(ent_slope)))

    m1 = np.isfinite(muh)
    m2 = np.isfinite(mur)
    m3 = np.isfinite(stdr)
    m4 = np.isfinite(klc)
    h_range_n = float((np.max(muh[m1]) - np.min(muh[m1])) / 4.5) if np.sum(m1) > 1 else 0.0
    r_range_n = float((np.max(mur[m2]) - np.min(mur[m2])) / 3.4) if np.sum(m2) > 1 else 0.0
    stdr_cv = float(np.std(stdr[m3]) / max(1e-6, np.mean(stdr[m3]))) if np.sum(m3) > 1 else 0.0
    klc_norm = float(np.mean(np.abs(klc[m4])) / max(1e-6, float(target_kl_c))) if np.sum(m4) > 0 else 0.0
    drift = float((0.30 * h_range_n) + (0.35 * r_range_n) + (0.20 * stdr_cv) + (0.15 * klc_norm))

    tail20 = log_rows[-20:]
    out.update(
        {
            "rows_total": int(len(log_rows)),
            "step_last": _to_int(log_rows[-1].get("step")),
            "reward_last": _to_float(log_rows[-1].get("avg_reward_per_step")),
            "reward_plateau_step": int(pstep) if pstep is not None else None,
            "reward_pre_slope_per1m": pre_slope,
            "reward_post_slope_per1m": post_slope,
            "reward_tail_std": float(np.std(rew_s[-tail_n:])) if rew_s.size > 2 else None,
            "drift_score": drift,
            "replan_nonconv_score": replan_nonconv,
            "entropy_osc_score": ent_osc,
            "replan_ratio_tail20": _safe_mean(_to_float(r.get("replan_ratio")) for r in tail20),
            "trigger_given_can_tail20": _safe_mean(_to_float(r.get("trigger_given_can")) for r in tail20),
            "entropy_d_tail20": _safe_mean(_to_float(r.get("entropy_d")) for r in tail20),
            "update_early_stop_tail20": _safe_mean(_to_float(r.get("update_early_stop")) for r in tail20),
        }
    )
    return out


def _phase_rows(log_rows: List[Dict[str, str]], start_step: int, end_step: int) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    lo = float(start_step)
    hi = float(end_step)
    for r in log_rows:
        s = _to_float(r.get("step"))
        if s is None:
            continue
        if (s >= lo) and (s <= hi):
            out.append(r)
    return out


def _build_phase_audit_row(
    exp_id: int,
    exp_name: str,
    phase_id: int,
    start_step: int,
    end_step: int,
    cfg: dict,
    phase_rows: List[Dict[str, str]],
) -> Dict[str, str]:
    train = cfg.get("train", {})
    upd_vals = [_to_float(r.get("update_epochs_ran")) for r in phase_rows]
    upd_vals = [v for v in upd_vals if v is not None]
    row = {
        "exp_id": str(exp_id),
        "exp_name": exp_name,
        "phase_id": str(phase_id),
        "phase_start_step": str(int(start_step)),
        "phase_end_step": str(int(end_step)),
        "phase_rows": str(len(phase_rows)),
        "phase_step_first": str(_to_int(phase_rows[0].get("step")) if phase_rows else ""),
        "phase_step_last": str(_to_int(phase_rows[-1].get("step")) if phase_rows else ""),
        "lr_current": str(train.get("lr", "")),
        "ppo_epochs_current": str(train.get("ppo_epochs", "")),
        "clip_ratio_current": str(train.get("clip_ratio", "")),
        "target_kl_d_current": str(train.get("target_kl_d", train.get("target_kl", ""))),
        "target_kl_c_current": str(train.get("target_kl_c", train.get("target_kl", ""))),
        "update_epochs_ran": _fmt(float(upd_vals[-1]), 6) if upd_vals else "",
        "update_epochs_ran_mean": _fmt(float(np.mean(np.asarray(upd_vals, dtype=np.float64))), 6) if upd_vals else "",
    }
    return row


def _objective_score(records: List[Dict[str, str]]) -> List[Dict[str, str]]:
    if not records:
        return []

    def arr(key: str) -> np.ndarray:
        out = []
        for r in records:
            v = _to_float(r.get(key))
            out.append(float(v) if v is not None else np.nan)
        return np.asarray(out, dtype=np.float64)

    post_slope = arr("reward_post_slope_per1m")
    tail_std = arr("reward_tail_std")
    drift = arr("drift_score")
    replan = arr("replan_nonconv_score")
    entosc = arr("entropy_osc_score")

    def norm_good(x: np.ndarray, larger_better: bool) -> np.ndarray:
        y = x.copy()
        m = np.isfinite(y)
        if np.sum(m) <= 1:
            z = np.zeros_like(y)
            z[~m] = 0.0
            return z
        lo = float(np.nanmin(y[m]))
        hi = float(np.nanmax(y[m]))
        if hi <= lo + 1e-12:
            z = np.zeros_like(y)
            z[~m] = 0.0
            return z
        z = (y - lo) / (hi - lo)
        if not larger_better:
            z = 1.0 - z
        z[~m] = 0.0
        return z

    s_post = norm_good(post_slope, True)
    s_std = norm_good(tail_std, False)
    s_drift = norm_good(drift, False)
    s_replan = norm_good(replan, False)
    s_ent = norm_good(entosc, False)

    score = (0.35 * s_post) + (0.15 * s_std) + (0.20 * s_drift) + (0.15 * s_replan) + (0.15 * s_ent)

    out = []
    for i, r in enumerate(records):
        rr = dict(r)
        rr["objective_score"] = _fmt(float(score[i]), 6)
        rr["objective_score_note"] = "higher_is_better_for_slow_stable_post_plateau_convergence"
        out.append(rr)
    out.sort(key=lambda x: float(_to_float(x.get("objective_score")) or -1e9), reverse=True)
    return out


def _build_experiments() -> List[ExpSpec]:
    # Switch steps selected around observed plateau window (~4.0M-4.8M).
    return [
        ExpSpec(
            exp_id=1,
            name="exp1_kl_tighten_4p4m",
            switch_step=4_400_000,
            phase2_train_overrides={
                "lr": 3.5e-5,
                "continuous_mu_lr": 3.0e-5,
                "continuous_logstd_lr": 2.5e-5,
                "ppo_epochs": 3,
                "clip_ratio": 0.15,
                "target_kl_d": 0.025,
                "target_kl_c": 0.050,
                "entropy_adapt_enabled": False,
                "anti_collapse_enabled": False,
                "entropy_coef_d": 0.008,
                "entropy_coef_c": 0.0008,
                "entropy_coef_d_fixed": 0.008,
                "entropy_coef_c_fixed": 0.0008,
            },
            reward_agg_fix=False,
        ),
        ExpSpec(
            exp_id=2,
            name="exp2_strong_conservative_4p8m",
            switch_step=4_800_000,
            phase2_train_overrides={
                "lr": 2.5e-5,
                "continuous_mu_lr": 2.0e-5,
                "continuous_logstd_lr": 1.8e-5,
                "ppo_epochs": 2,
                "clip_ratio": 0.12,
                "target_kl_d": 0.020,
                "target_kl_c": 0.040,
                "entropy_adapt_enabled": False,
                "anti_collapse_enabled": False,
                "entropy_coef_d": 0.006,
                "entropy_coef_c": 0.0006,
                "entropy_coef_d_fixed": 0.006,
                "entropy_coef_c_fixed": 0.0006,
            },
            reward_agg_fix=False,
        ),
        ExpSpec(
            exp_id=3,
            name="exp3_adaptive_entropy_3p9m",
            switch_step=3_900_000,
            phase2_train_overrides={
                "lr": 4.5e-5,
                "continuous_mu_lr": 4.0e-5,
                "continuous_logstd_lr": 3.5e-5,
                "ppo_epochs": 3,
                "clip_ratio": 0.18,
                "target_kl_d": 0.030,
                "target_kl_c": 0.055,
                "entropy_adapt_enabled": True,
                "anti_collapse_enabled": True,
                "entropy_coef_d": 0.009,
                "entropy_coef_c": 0.0009,
                "entropy_coef_d_min": 0.004,
                "entropy_coef_d_max": 0.015,
                "entropy_coef_c_min": 0.0002,
                "entropy_coef_c_max": 0.0035,
                "entropy_adapt_step_up": 0.0005,
                "entropy_adapt_step_down": 0.0005,
                "entropy_adapt_step_up_c": 0.00025,
                "entropy_adapt_step_down_c": 0.00025,
                "anti_collapse_patience_updates": 4,
                "anti_collapse_can_replan_min": 0.86,
                "anti_collapse_sampled_rr_min": 0.15,
                "anti_collapse_trigger_given_can_min": 0.15,
                "anti_collapse_entropy_d_boost": 0.013,
                "anti_collapse_entropy_c_boost": 0.0025,
                "anti_collapse_entropy_d_step": 0.0006,
                "anti_collapse_entropy_c_step": 0.0003,
            },
            reward_agg_fix=False,
        ),
        ExpSpec(
            exp_id=4,
            name="exp4_rewardagg_conservative_4p4m",
            switch_step=4_400_000,
            phase2_train_overrides={
                "lr": 3.0e-5,
                "continuous_mu_lr": 2.5e-5,
                "continuous_logstd_lr": 2.2e-5,
                "ppo_epochs": 2,
                "clip_ratio": 0.14,
                "target_kl_d": 0.022,
                "target_kl_c": 0.045,
                "entropy_adapt_enabled": False,
                "anti_collapse_enabled": False,
                "entropy_coef_d": 0.007,
                "entropy_coef_c": 0.0007,
                "entropy_coef_d_fixed": 0.007,
                "entropy_coef_c_fixed": 0.0007,
            },
            reward_agg_fix=True,
        ),
    ]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run 4 independent 10M experiments with w2=10 and post-plateau conservative switch.")
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--base-config", type=str, default="")
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--steps-per-exp", type=int, default=10_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--gpu-amp", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()

    base_cfg_path = _select_base_cfg(args.base_config)
    base_cfg = _load_cfg(base_cfg_path)
    total_steps = int(args.steps_per_exp)
    if total_steps <= 0:
        raise ValueError("--steps-per-exp must be > 0")

    exps = _build_experiments()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if str(args.output_root).strip():
        out_root = Path(args.output_root).resolve()
    else:
        out_root = (ROOT / "experiments" / f"w2_10_4x10m_conservative_{ts}").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    plan_rows: List[Dict[str, str]] = []
    for e in exps:
        plan_rows.append(
            {
                "exp_id": str(e.exp_id),
                "exp_name": e.name,
                "switch_step": str(e.switch_step),
                "steps_total": str(total_steps),
                "w2": "10.0",
                "reward_agg_fix": str(int(bool(e.reward_agg_fix))),
                "phase2_overrides": str(e.phase2_train_overrides),
            }
        )
    _write_csv(out_root / "plan.csv", plan_rows)

    print(f"output_root={out_root}")
    print(f"base_config={base_cfg_path}")
    print(f"steps_per_exp={total_steps}")
    print(f"total_new_steps={total_steps * len(exps)}")
    print("experiments=" + ",".join([f"{e.name}@{e.switch_step}" for e in exps]))

    if bool(args.dry_run):
        print("dry_run=1")
        return 0

    summary_rows: List[Dict[str, str]] = []
    phase_audit_all_rows: List[Dict[str, str]] = []

    for e in exps:
        switch_eff = int(e.switch_step)
        if total_steps <= switch_eff:
            switch_eff = int(max(1_000, total_steps // 2))

        e_root = out_root / e.name
        runtime = e_root / "runtime_copy"
        logs_dir = e_root / "logs"
        e_root.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)

        _copy_runtime_tree(runtime)
        if e.reward_agg_fix:
            _patch_reward_aggregation(runtime / "env" / "shared_env.py")

        # Phase-1: from scratch to switch step.
        cfg1 = _load_cfg(base_cfg_path)
        _apply_common_base(
            cfg=cfg1,
            total_steps=int(switch_eff),
            save_interval=int(args.save_interval),
            num_envs=(int(args.num_envs) if int(args.num_envs) > 0 else None),
            torch_num_threads=(int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None),
            gpu_amp=bool(args.gpu_amp),
        )
        cfg1.setdefault("train", {})
        cfg1["train"]["resume_from_checkpoint"] = False
        cfg1["train"]["resume_max_step"] = 0
        _save_cfg(runtime / "config.yaml", cfg1)

        p1_log = logs_dir / "phase1.stdout.log"
        print(f"[exp {e.exp_id}/4] phase1 start {e.name} -> {switch_eff}")
        p1_exit = _run_train(runtime, str(args.python_exec), p1_log, int(args.gpu_id))
        if p1_exit != 0:
            print(f"[exp {e.exp_id}/4] phase1 failed exit={p1_exit}")
            return int(p1_exit)

        ckpt_step = _last_checkpoint_step(runtime / "checkpoints")
        if ckpt_step is None:
            raise RuntimeError(f"phase1 produced no checkpoint for {e.name}")

        # Phase-2: resume from switch and run to full 10M with conservative overrides.
        cfg2 = _load_cfg(base_cfg_path)
        _apply_common_base(
            cfg=cfg2,
            total_steps=int(total_steps),
            save_interval=int(args.save_interval),
            num_envs=(int(args.num_envs) if int(args.num_envs) > 0 else None),
            torch_num_threads=(int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None),
            gpu_amp=bool(args.gpu_amp),
        )
        cfg2.setdefault("train", {})
        cfg2["train"]["resume_from_checkpoint"] = True
        cfg2["train"]["resume_max_step"] = int(min(int(switch_eff), int(ckpt_step)))
        _apply_train_overrides(cfg2, e.phase2_train_overrides)
        _save_cfg(runtime / "config.yaml", cfg2)

        p2_log = logs_dir / "phase2.stdout.log"
        print(f"[exp {e.exp_id}/4] phase2 start {e.name} -> {total_steps}")
        p2_exit = _run_train(runtime, str(args.python_exec), p2_log, int(args.gpu_id))
        if p2_exit != 0:
            print(f"[exp {e.exp_id}/4] phase2 failed exit={p2_exit}")
            return int(p2_exit)

        train_log = runtime / "logs" / "train_log.csv"
        rows = _read_rows(train_log)
        target_kl_c = float(cfg2.get("train", {}).get("target_kl_c", cfg2.get("train", {}).get("target_kl", 0.08)))
        stats = _summarize(rows, switch_step=int(switch_eff), total_steps=int(total_steps), target_kl_c=target_kl_c)

        # Unified phase audit requested by user.
        phase1_rows = _phase_rows(rows, start_step=0, end_step=max(0, int(switch_eff - 1)))
        phase2_rows = _phase_rows(rows, start_step=int(switch_eff), end_step=int(total_steps))
        phase1_audit = _build_phase_audit_row(
            exp_id=e.exp_id,
            exp_name=e.name,
            phase_id=1,
            start_step=0,
            end_step=max(0, int(switch_eff - 1)),
            cfg=cfg1,
            phase_rows=phase1_rows,
        )
        phase2_audit = _build_phase_audit_row(
            exp_id=e.exp_id,
            exp_name=e.name,
            phase_id=2,
            start_step=int(switch_eff),
            end_step=int(total_steps),
            cfg=cfg2,
            phase_rows=phase2_rows,
        )
        phase_audit_rows = [phase1_audit, phase2_audit]
        _write_csv(e_root / "phase_audit.csv", phase_audit_rows)
        phase_audit_all_rows.extend(phase_audit_rows)

        rec: Dict[str, str] = {
            "exp_id": str(e.exp_id),
            "exp_name": e.name,
            "switch_step": str(switch_eff),
            "steps_total": str(total_steps),
            "reward_agg_fix": str(int(bool(e.reward_agg_fix))),
            "phase1_exit": str(p1_exit),
            "phase2_exit": str(p2_exit),
            "runtime_dir": str(runtime),
            "phase1_log": str(p1_log),
            "phase2_log": str(p2_log),
            "train_log": str(train_log),
            "w1": str(cfg2.get("reward", {}).get("w1", "")),
            "w2": str(cfg2.get("reward", {}).get("w2", "")),
            "phase2_lr": str(cfg2.get("train", {}).get("lr", "")),
            "phase2_cont_mu_lr": str(cfg2.get("train", {}).get("continuous_mu_lr", "")),
            "phase2_cont_logstd_lr": str(cfg2.get("train", {}).get("continuous_logstd_lr", "")),
            "phase2_ppo_epochs": str(cfg2.get("train", {}).get("ppo_epochs", "")),
            "phase2_clip_ratio": str(cfg2.get("train", {}).get("clip_ratio", "")),
            "phase2_target_kl_d": str(cfg2.get("train", {}).get("target_kl_d", "")),
            "phase2_target_kl_c": str(cfg2.get("train", {}).get("target_kl_c", "")),
            "phase2_entropy_adapt_enabled": str(int(bool(cfg2.get("train", {}).get("entropy_adapt_enabled", False)))),
            "phase2_anti_collapse_enabled": str(int(bool(cfg2.get("train", {}).get("anti_collapse_enabled", False)))),
            "phase1_update_epochs_ran_last": phase1_audit.get("update_epochs_ran", ""),
            "phase2_update_epochs_ran_last": phase2_audit.get("update_epochs_ran", ""),
            "phase1_update_epochs_ran_mean": phase1_audit.get("update_epochs_ran_mean", ""),
            "phase2_update_epochs_ran_mean": phase2_audit.get("update_epochs_ran_mean", ""),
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

        summary_rows.append(rec)
        _write_csv(e_root / "summary.csv", [rec])
        print(
            f"[exp {e.exp_id}/4] done {e.name} | "
            f"post_slope={rec.get('reward_post_slope_per1m','')} | "
            f"tail_std={rec.get('reward_tail_std','')} | "
            f"drift={rec.get('drift_score','')} | "
            f"replan_nonconv={rec.get('replan_nonconv_score','')} | "
            f"ent_osc={rec.get('entropy_osc_score','')}"
        )

    _write_csv(out_root / "summary.csv", summary_rows)
    _write_csv(out_root / "phase_audit.csv", phase_audit_all_rows)
    ranking = _objective_score(summary_rows)
    _write_csv(out_root / "ranking.csv", ranking)

    print(f"plan_csv={out_root / 'plan.csv'}")
    print(f"summary_csv={out_root / 'summary.csv'}")
    print(f"phase_audit_csv={out_root / 'phase_audit.csv'}")
    print(f"ranking_csv={out_root / 'ranking.csv'}")
    if ranking:
        print(f"best_exp={ranking[0].get('exp_name')}")
        print(f"best_score={ranking[0].get('objective_score')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
