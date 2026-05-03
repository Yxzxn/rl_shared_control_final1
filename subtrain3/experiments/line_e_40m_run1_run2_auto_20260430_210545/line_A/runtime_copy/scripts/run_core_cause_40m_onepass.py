#!/usr/bin/env python3
"""
One-pass 40M root-cause diagnosis for:
1) early reward plateau,
2) post-plateau policy drift,
3) non-convergent replanning ratio.

Why this script exists:
- user has already run many gate/KL ablations;
- this script focuses on other core hypotheses in one budget-constrained run.

Budget design (default total=40M):
- shared trunk + 4 branches (baseline + 3 hypothesis branches)
- total_env_steps = trunk_steps + sum(branch_steps_i) <= 40M

Branches:
- b0_baseline: continuation with no intervention
- b1_reward_agg_fix: patch decision reward aggregation to use inner-step averages
- b2_batch_toggle: toggle batch_size between 2048 and 4096 (mini_batch_size fixed 1024)
- b3_diverse_map: online diverse-map pool with route-diversity filter

Output:
- plan.csv
- branch_summary.csv
- root_cause_ranking.csv
- root_cause_report.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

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

H_LINE_CFG_CANDIDATES = [
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131355" / "version_h_from_f_w2_1" / "runtime_copy" / "config.yaml",
    ROOT / "experiments" / "line_h_from_f_w2_1_20260424_131315" / "version_h_from_f_w2_1" / "runtime_copy" / "config.yaml",
    ROOT / "config.yaml",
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
        if math.isnan(v) or math.isinf(v):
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


def _copy_dir_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        return
    for item in src.iterdir():
        if item.is_dir():
            shutil.copytree(item, dst / item.name)
        else:
            shutil.copy2(item, dst / item.name)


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
    for p in H_LINE_CFG_CANDIDATES:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError("No available base config candidate.")


def _build_budget(total_steps: int, trunk_steps: int, branch_count: int) -> Tuple[int, List[int]]:
    if total_steps <= 0:
        raise ValueError("total_steps must be > 0")
    if total_steps > 40_000_000:
        raise ValueError("total_steps must be <= 40M for this script")
    if branch_count <= 0:
        raise ValueError("branch_count must be > 0")
    if trunk_steps <= 0:
        # default: 20% trunk
        trunk_steps = int(total_steps * 0.20)
    if trunk_steps <= 0 or trunk_steps >= total_steps:
        raise ValueError("invalid trunk_steps for the given total_steps")
    rem = int(total_steps - trunk_steps)
    base = rem // branch_count
    tail = rem - (base * branch_count)
    bsteps = [int(base + (1 if i < tail else 0)) for i in range(branch_count)]
    if trunk_steps + sum(bsteps) != total_steps:
        raise RuntimeError("budget split mismatch")
    return int(trunk_steps), bsteps


def _prepare_common_cfg(
    cfg: dict,
    total_steps: int,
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
    train["resume_from_checkpoint"] = False
    train["resume_max_step"] = 0
    train["log_csv_path"] = "logs/train_log.csv"
    train["checkpoint_dir"] = "checkpoints"
    train["save_interval"] = int(save_interval)

    if num_envs is not None:
        train["num_envs"] = int(num_envs)
        train["auto_num_envs"] = False
    if torch_num_threads is not None:
        train["torch_num_threads"] = int(torch_num_threads)

    # Keep AMP behavior explicit for reproducibility.
    train["use_amp"] = bool(gpu_amp)
    train["amp_dtype"] = str(train.get("amp_dtype", "float16"))

    env["use_disk_map_bank"] = bool(env.get("use_disk_map_bank", True))
    if str(env.get("disk_map_bank_dir", "")).strip() == "":
        env["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _prepare_trunk_cfg(
    cfg: dict,
    trunk_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    gpu_amp: bool,
) -> None:
    _prepare_common_cfg(
        cfg=cfg,
        total_steps=int(trunk_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        gpu_amp=gpu_amp,
    )


def _prepare_branch_cfg(
    cfg: dict,
    trunk_steps: int,
    branch_steps: int,
    save_interval: int,
    num_envs: Optional[int],
    torch_num_threads: Optional[int],
    gpu_amp: bool,
) -> None:
    _prepare_common_cfg(
        cfg=cfg,
        total_steps=int(trunk_steps + branch_steps),
        save_interval=int(save_interval),
        num_envs=num_envs,
        torch_num_threads=torch_num_threads,
        gpu_amp=gpu_amp,
    )
    cfg.setdefault("train", {})
    cfg["train"]["resume_from_checkpoint"] = True
    cfg["train"]["resume_max_step"] = int(trunk_steps)


def _patch_reward_aggregation(shared_env_path: Path) -> None:
    text = shared_env_path.read_text(encoding="utf-8")
    marker = "# [RC40M] aggregated inner-step decision reward patch"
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
        "        # [RC40M] aggregated inner-step decision reward patch\n"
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


def _apply_branch_mode(cfg: dict, mode: str, batch_toggle_target: int, diverse_map_pool_size: int, diverse_reload_episodes: int, diverse_obstacle_min: int, diverse_obstacle_max: int) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train = cfg["train"]
    env = cfg["env"]

    if mode == "baseline":
        return

    if mode == "batch_toggle":
        train["batch_size"] = int(batch_toggle_target)
        # Keep mini-batch fixed as requested by previous analyses.
        train["mini_batch_size"] = 1024
        return

    if mode == "diverse_map":
        env["use_disk_map_bank"] = False
        env["map_pool_size"] = int(max(1, diverse_map_pool_size))
        env["map_pool_in_memory_total"] = int(max(1, diverse_map_pool_size))
        env["map_pool_reload_episodes"] = int(max(1, diverse_reload_episodes))
        env["map_pool_require_diverse_routes"] = True
        env["obstacle_count_min"] = int(min(diverse_obstacle_min, diverse_obstacle_max))
        env["obstacle_count_max"] = int(max(diverse_obstacle_min, diverse_obstacle_max))
        env["obstacle_count"] = int(round(0.5 * (float(env["obstacle_count_min"]) + float(env["obstacle_count_max"]))))
        return

    if mode == "reward_agg_fix":
        # Patched at runtime file level.
        return

    raise ValueError(f"unknown branch mode: {mode}")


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
    if w <= 1 or x.size < 3:
        return x.copy()
    if x.size < w:
        w = max(1, int(x.size))
    kernel = np.ones((w,), dtype=np.float64) / float(w)
    out = np.convolve(x, kernel, mode="same")
    return out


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
    slope = float(np.dot(x0, y0) / den)
    return slope


def _detect_plateau_step(steps: np.ndarray, rewards: np.ndarray, smooth_window: int, warmup_frac: float, patience_rows: int, eps_reward: float) -> Optional[int]:
    if steps.size <= 0 or rewards.size != steps.size:
        return None
    sm = _moving_average(rewards, int(max(1, smooth_window)))
    n = int(sm.size)
    warm_start = int(min(max(0, round(float(warmup_frac) * n)), max(0, n - 1)))
    patience = int(max(3, patience_rows))
    best = float(sm[warm_start])
    stale = 0
    for i in range(warm_start + 1, n):
        cur = float(sm[i])
        if cur > (best + float(eps_reward)):
            best = cur
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            return int(steps[i - patience + 1])
    return None


def _tail_values(rows: List[Dict[str, str]], key: str, n_tail: int) -> np.ndarray:
    if not rows:
        return np.zeros((0,), dtype=np.float64)
    seg = rows[-min(len(rows), max(1, int(n_tail))) :]
    vals = []
    for r in seg:
        v = _to_float(r.get(key))
        if v is None or not np.isfinite(v):
            continue
        vals.append(float(v))
    return np.asarray(vals, dtype=np.float64)


def _summarize_branch(rows_all: List[Dict[str, str]], trunk_steps: int, target_kl_c: float) -> Dict[str, Optional[float]]:
    rows = [r for r in rows_all if (_to_float(r.get("step")) or -1.0) >= float(trunk_steps)]
    out: Dict[str, Optional[float]] = {
        "rows_total": int(len(rows)),
        "step_first": None,
        "step_last": None,
        "reward_last": None,
        "replan_ratio_last": None,
        "can_replan_ratio_last": None,
        "trigger_given_can_last": None,
        "mu_h_mean_last": None,
        "mu_r_mean_last": None,
        "std_h_mean_last": None,
        "std_r_mean_last": None,
        "entropy_d_last": None,
        "entropy_c_last": None,
        "approx_kl_c_last": None,
        "update_early_stop_last": None,
        "plateau_step": None,
        "plateau_rel": None,
        "drift_score": None,
        "replan_nonconv_score": None,
    }
    if not rows:
        return out

    last = rows[-1]
    step_vals = np.asarray([_to_float(r.get("step")) for r in rows], dtype=np.float64)
    rew_vals = np.asarray([_to_float(r.get("avg_reward_per_step")) for r in rows], dtype=np.float64)
    mu_h_vals = np.asarray([_to_float(r.get("mu_h_mean")) for r in rows], dtype=np.float64)
    mu_r_vals = np.asarray([_to_float(r.get("mu_r_mean")) for r in rows], dtype=np.float64)
    std_r_vals = np.asarray([_to_float(r.get("std_r_mean")) for r in rows], dtype=np.float64)
    klc_vals = np.asarray([_to_float(r.get("approx_kl_c")) for r in rows], dtype=np.float64)
    rr_vals = np.asarray([_to_float(r.get("replan_ratio")) for r in rows], dtype=np.float64)
    tgc_vals = np.asarray([_to_float(r.get("trigger_given_can")) for r in rows], dtype=np.float64)

    # sanitize NaN rows
    mask = np.isfinite(step_vals) & np.isfinite(rew_vals)
    step_s = step_vals[mask]
    rew_s = rew_vals[mask]
    if step_s.size <= 0:
        return out

    pstep = _detect_plateau_step(
        steps=step_s,
        rewards=rew_s,
        smooth_window=9,
        warmup_frac=0.20,
        patience_rows=35,
        eps_reward=0.01,
    )
    if pstep is not None:
        rel = float((float(pstep) - float(trunk_steps)) / max(1.0, float(step_s[-1] - float(trunk_steps))))
        rel = float(np.clip(rel, 0.0, 1.0))
    else:
        rel = None

    # policy drift score after plateau (or last 40% when no plateau)
    if pstep is not None:
        mpost = np.asarray([(_to_float(r.get("step")) or -1.0) >= float(pstep) for r in rows], dtype=bool)
    else:
        cut = int(max(0, math.floor(len(rows) * 0.60)))
        mpost = np.zeros((len(rows),), dtype=bool)
        mpost[cut:] = True
    mu_h_post = mu_h_vals[mpost]
    mu_r_post = mu_r_vals[mpost]
    std_r_post = std_r_vals[mpost]
    klc_post = klc_vals[mpost]
    mu_h_post = mu_h_post[np.isfinite(mu_h_post)]
    mu_r_post = mu_r_post[np.isfinite(mu_r_post)]
    std_r_post = std_r_post[np.isfinite(std_r_post)]
    klc_post = klc_post[np.isfinite(klc_post)]
    h_range_n = float((np.max(mu_h_post) - np.min(mu_h_post)) / 4.5) if mu_h_post.size > 1 else 0.0
    r_range_n = float((np.max(mu_r_post) - np.min(mu_r_post)) / 3.4) if mu_r_post.size > 1 else 0.0
    r_cv = float(np.std(std_r_post) / max(1e-6, np.mean(std_r_post))) if std_r_post.size > 1 else 0.0
    klc_norm = float(np.mean(np.abs(klc_post)) / max(1e-6, float(target_kl_c))) if klc_post.size > 0 else 0.0
    drift_score = float((0.35 * h_range_n) + (0.35 * r_range_n) + (0.15 * r_cv) + (0.15 * klc_norm))

    # replanning non-convergence score (tail variability + slope drift)
    tail_n = min(len(rows), 80)
    tail_rows = rows[-tail_n:]
    tail_step = np.asarray([_to_float(r.get("step")) for r in tail_rows], dtype=np.float64)
    tail_rr = np.asarray([_to_float(r.get("replan_ratio")) for r in tail_rows], dtype=np.float64)
    tail_tgc = np.asarray([_to_float(r.get("trigger_given_can")) for r in tail_rows], dtype=np.float64)
    mrr = np.isfinite(tail_step) & np.isfinite(tail_rr)
    mtg = np.isfinite(tail_step) & np.isfinite(tail_tgc)
    rr_std = float(np.std(tail_rr[mrr])) if np.any(mrr) else 0.0
    tgc_std = float(np.std(tail_tgc[mtg])) if np.any(mtg) else 0.0
    rr_slope = float(_linear_slope(tail_step[mrr], tail_rr[mrr])) if np.sum(mrr) >= 3 else 0.0
    # normalize slope to per 1M steps
    rr_slope_m = float(rr_slope * 1_000_000.0)
    replan_nonconv_score = float(rr_std + (0.8 * tgc_std) + (0.2 * abs(rr_slope_m)))

    out.update(
        {
            "rows_total": int(len(rows)),
            "step_first": _to_int(rows[0].get("step")),
            "step_last": _to_int(last.get("step")),
            "reward_last": _to_float(last.get("avg_reward_per_step")),
            "replan_ratio_last": _to_float(last.get("replan_ratio")),
            "can_replan_ratio_last": _to_float(last.get("can_replan_ratio")),
            "trigger_given_can_last": _to_float(last.get("trigger_given_can")),
            "mu_h_mean_last": _to_float(last.get("mu_h_mean")),
            "mu_r_mean_last": _to_float(last.get("mu_r_mean")),
            "std_h_mean_last": _to_float(last.get("std_h_mean")),
            "std_r_mean_last": _to_float(last.get("std_r_mean")),
            "entropy_d_last": _to_float(last.get("entropy_d")),
            "entropy_c_last": _to_float(last.get("entropy_c")),
            "approx_kl_c_last": _to_float(last.get("approx_kl_c")),
            "update_early_stop_last": _to_float(last.get("update_early_stop")),
            "plateau_step": (int(pstep) if pstep is not None else None),
            "plateau_rel": rel,
            "drift_score": drift_score,
            "replan_nonconv_score": replan_nonconv_score,
            "replan_ratio_tail20": _safe_mean(_to_float(r.get("replan_ratio")) for r in rows[-20:]),
            "trigger_given_can_tail20": _safe_mean(_to_float(r.get("trigger_given_can")) for r in rows[-20:]),
            "invalid_trigger_rate_tail20": _safe_mean(_to_float(r.get("invalid_trigger_rate")) for r in rows[-20:]),
            "mu_r_mean_tail20": _safe_mean(_to_float(r.get("mu_r_mean")) for r in rows[-20:]),
            "std_r_mean_tail20": _safe_mean(_to_float(r.get("std_r_mean")) for r in rows[-20:]),
            "approx_kl_c_tail20": _safe_mean(_to_float(r.get("approx_kl_c")) for r in rows[-20:]),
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
    base = by_name.get("b0_baseline", None)
    if base is None:
        raise RuntimeError("baseline branch summary missing")

    base_plateau = _to_float(base.get("plateau_step"))
    base_drift = _to_float(base.get("drift_score"))
    base_replan = _to_float(base.get("replan_nonconv_score"))

    ranking_rows: List[Dict[str, str]] = []
    hypotheses = [
        ("b1_reward_agg_fix", "decision_reward_aggregation_bias"),
        ("b2_batch_toggle", "batch_scale_update_noise"),
        ("b3_diverse_map", "map_topology_homogeneity"),
    ]
    for bname, cause in hypotheses:
        br = by_name.get(bname, {})
        p = _to_float(br.get("plateau_step"))
        d = _to_float(br.get("drift_score"))
        r = _to_float(br.get("replan_nonconv_score"))

        d_plateau = (p - base_plateau) if (p is not None and base_plateau is not None) else None
        d_drift = (base_drift - d) if (d is not None and base_drift is not None) else None
        d_replan = (base_replan - r) if (r is not None and base_replan is not None) else None

        gain_plateau = _norm_gain(d_plateau, max(1.0, abs(base_plateau or 1.0)))
        gain_drift = _norm_gain(d_drift, max(1e-6, abs(base_drift or 1.0)))
        gain_replan = _norm_gain(d_replan, max(1e-6, abs(base_replan or 1.0)))
        score = float((0.40 * gain_plateau) + (0.30 * gain_drift) + (0.30 * gain_replan))

        ranking_rows.append(
            {
                "branch_name": bname,
                "hypothesized_cause": cause,
                "delta_plateau_step_vs_base": _fmt(d_plateau, 3),
                "delta_drift_score_vs_base": _fmt(d_drift, 6),
                "delta_replan_nonconv_vs_base": _fmt(d_replan, 6),
                "gain_plateau_norm": _fmt(gain_plateau, 6),
                "gain_drift_norm": _fmt(gain_drift, 6),
                "gain_replan_norm": _fmt(gain_replan, 6),
                "support_score": _fmt(score, 6),
            }
        )

    ranking_rows.sort(key=lambda x: float(_to_float(x.get("support_score")) or -1e9), reverse=True)
    top = ranking_rows[0] if ranking_rows else {}
    report = {
        "baseline": {
            "plateau_step": base_plateau,
            "drift_score": base_drift,
            "replan_nonconv_score": base_replan,
        },
        "top_supported_cause": top.get("hypothesized_cause"),
        "top_branch": top.get("branch_name"),
        "top_support_score": _to_float(top.get("support_score")),
        "note": (
            "support_score>0 means this intervention reduced early-plateau/drift/replan-nonconv relative to baseline; "
            "if all support_score<=0, current 40M evidence is inconclusive for these three hypotheses."
        ),
        "ranking": ranking_rows,
    }
    return ranking_rows, report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="One-pass 40M core-cause diagnosis (non gate/KL factors)."
    )
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--base-config", type=str, default="")
    p.add_argument("--total-steps", type=int, default=40_000_000)
    p.add_argument("--trunk-steps", type=int, default=8_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=24)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--gpu-amp", action="store_true")

    p.add_argument("--diverse-map-pool-size", type=int, default=800)
    p.add_argument("--diverse-reload-episodes", type=int, default=8)
    p.add_argument("--diverse-obstacle-min", type=int, default=8)
    p.add_argument("--diverse-obstacle-max", type=int, default=16)

    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    base_cfg_path = _select_base_cfg(args.base_config)
    base_cfg = _load_cfg(base_cfg_path)

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if str(args.output_root).strip():
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"core_cause_40m_onepass_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    branch_defs = [
        ("b0_baseline", "baseline"),
        ("b1_reward_agg_fix", "reward_agg_fix"),
        ("b2_batch_toggle", "batch_toggle"),
        ("b3_diverse_map", "diverse_map"),
    ]
    trunk_steps, bsteps = _build_budget(
        total_steps=int(args.total_steps),
        trunk_steps=int(args.trunk_steps),
        branch_count=len(branch_defs),
    )
    branches: List[BranchSpec] = []
    for i, ((name, mode), steps_i) in enumerate(zip(branch_defs, bsteps), start=1):
        branches.append(BranchSpec(branch_id=i, name=name, mode=mode, steps=int(steps_i)))

    base_batch = int(base_cfg.get("train", {}).get("batch_size", 2048))
    batch_toggle_target = 4096 if base_batch < 4096 else 2048
    target_kl_c = float(base_cfg.get("train", {}).get("target_kl_c", base_cfg.get("train", {}).get("target_kl", 0.08)))

    plan_rows: List[Dict[str, str]] = []
    plan_rows.append(
        {
            "kind": "trunk",
            "name": "shared_trunk",
            "mode": "shared",
            "steps": str(trunk_steps),
        }
    )
    for b in branches:
        plan_rows.append(
            {
                "kind": "branch",
                "name": b.name,
                "mode": b.mode,
                "steps": str(b.steps),
            }
        )
    _write_csv(output_root / "plan.csv", plan_rows)

    print(f"output_root={output_root}")
    print(f"base_config={base_cfg_path}")
    print(f"budget_total={int(args.total_steps)}")
    print(f"budget_used={trunk_steps + sum(b.steps for b in branches)}")
    print(f"trunk_steps={trunk_steps}")
    print(
        "branches="
        + ",".join([f"{b.name}:{b.mode}:{b.steps}" for b in branches])
    )
    print(f"base_batch_size={base_batch} batch_toggle_target={batch_toggle_target}")
    print(
        "h_batch_settings_from_base="
        f"batch_size={base_cfg.get('train', {}).get('batch_size', '')} "
        f"ppo_epochs={base_cfg.get('train', {}).get('ppo_epochs', '')} "
        f"mini_batch_size={base_cfg.get('train', {}).get('mini_batch_size', '')}"
    )

    if bool(args.dry_run):
        print("dry_run=1")
        return 0

    # 1) run trunk
    trunk_root = output_root / "trunk"
    trunk_runtime = trunk_root / "runtime_copy"
    trunk_logs = trunk_root / "logs"
    trunk_root.mkdir(parents=True, exist_ok=True)
    trunk_logs.mkdir(parents=True, exist_ok=True)
    _copy_runtime_tree(trunk_runtime)
    trunk_cfg = _load_cfg(base_cfg_path)
    _prepare_trunk_cfg(
        cfg=trunk_cfg,
        trunk_steps=trunk_steps,
        save_interval=int(args.save_interval),
        num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
        torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
        gpu_amp=bool(args.gpu_amp),
    )
    _save_cfg(trunk_runtime / "config.yaml", trunk_cfg)
    trunk_stdout = trunk_logs / "train.stdout.log"
    trunk_exit = _run_train(
        runtime_dir=trunk_runtime,
        python_exec=str(args.python_exec),
        stdout_path=trunk_stdout,
        gpu_id=int(args.gpu_id),
    )
    trunk_log_path = trunk_runtime / "logs" / "train_log.csv"
    trunk_rows = _read_rows(trunk_log_path)
    trunk_last = trunk_rows[-1] if trunk_rows else {}
    trunk_summary = {
        "exit_code": str(trunk_exit),
        "rows": str(len(trunk_rows)),
        "step_last": _fmt(_to_float(trunk_last.get("step")), 0),
        "reward_last": _fmt(_to_float(trunk_last.get("avg_reward_per_step")), 8),
        "replan_ratio_last": _fmt(_to_float(trunk_last.get("replan_ratio")), 8),
        "can_replan_ratio_last": _fmt(_to_float(trunk_last.get("can_replan_ratio")), 8),
    }
    _write_csv(output_root / "trunk_summary.csv", [trunk_summary])
    if trunk_exit != 0:
        print(f"trunk_failed_exit={trunk_exit}")
        return int(trunk_exit)

    # 2) run branches from shared trunk checkpoint
    branch_rows_out: List[Dict[str, str]] = []
    trunk_ckpt_dir = trunk_runtime / "checkpoints"
    for b in branches:
        b_root = output_root / "branches" / b.name
        b_runtime = b_root / "runtime_copy"
        b_logs = b_root / "logs"
        b_root.mkdir(parents=True, exist_ok=True)
        b_logs.mkdir(parents=True, exist_ok=True)

        _copy_runtime_tree(b_runtime)
        _copy_dir_contents(trunk_ckpt_dir, b_runtime / "checkpoints")

        b_cfg = _load_cfg(base_cfg_path)
        _prepare_branch_cfg(
            cfg=b_cfg,
            trunk_steps=trunk_steps,
            branch_steps=b.steps,
            save_interval=int(args.save_interval),
            num_envs=int(args.num_envs) if int(args.num_envs) > 0 else None,
            torch_num_threads=int(args.torch_num_threads) if int(args.torch_num_threads) > 0 else None,
            gpu_amp=bool(args.gpu_amp),
        )
        _apply_branch_mode(
            cfg=b_cfg,
            mode=b.mode,
            batch_toggle_target=int(batch_toggle_target),
            diverse_map_pool_size=int(args.diverse_map_pool_size),
            diverse_reload_episodes=int(args.diverse_reload_episodes),
            diverse_obstacle_min=int(args.diverse_obstacle_min),
            diverse_obstacle_max=int(args.diverse_obstacle_max),
        )
        _save_cfg(b_runtime / "config.yaml", b_cfg)

        if b.mode == "reward_agg_fix":
            _patch_reward_aggregation(b_runtime / "env" / "shared_env.py")

        b_stdout = b_logs / "train.stdout.log"
        print(f"[branch {b.branch_id}/4] start {b.name} mode={b.mode} steps={b.steps}")
        b_exit = _run_train(
            runtime_dir=b_runtime,
            python_exec=str(args.python_exec),
            stdout_path=b_stdout,
            gpu_id=int(args.gpu_id),
        )
        b_train_log = b_runtime / "logs" / "train_log.csv"
        b_rows = _read_rows(b_train_log)
        stats = _summarize_branch(
            rows_all=b_rows,
            trunk_steps=trunk_steps,
            target_kl_c=target_kl_c,
        )
        rec: Dict[str, str] = {
            "branch_id": str(b.branch_id),
            "branch_name": b.name,
            "branch_mode": b.mode,
            "steps_branch": str(b.steps),
            "steps_total_target": str(trunk_steps + b.steps),
            "exit_code": str(b_exit),
            "batch_size": str(b_cfg.get("train", {}).get("batch_size", "")),
            "ppo_epochs": str(b_cfg.get("train", {}).get("ppo_epochs", "")),
            "mini_batch_size": str(b_cfg.get("train", {}).get("mini_batch_size", "")),
            "num_envs": str(b_cfg.get("train", {}).get("num_envs", "")),
            "torch_num_threads": str(b_cfg.get("train", {}).get("torch_num_threads", "")),
            "use_disk_map_bank": str(int(bool(b_cfg.get("env", {}).get("use_disk_map_bank", False)))),
            "map_pool_require_diverse_routes": str(int(bool(b_cfg.get("env", {}).get("map_pool_require_diverse_routes", False)))),
            "runtime_dir": str(b_runtime),
            "stdout_log": str(b_stdout),
            "train_log": str(b_train_log),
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
        branch_rows_out.append(rec)
        _write_csv(b_root / "summary.csv", [rec])
        print(
            f"[branch {b.branch_id}/4] done {b.name} exit={b_exit} "
            f"plateau_step={rec.get('plateau_step','')} drift={rec.get('drift_score','')} "
            f"replan_nonconv={rec.get('replan_nonconv_score','')}"
        )

    _write_csv(output_root / "branch_summary.csv", branch_rows_out)

    ranking_rows, report = _build_root_cause_report(branch_rows_out)
    _write_csv(output_root / "root_cause_ranking.csv", ranking_rows)
    with open(output_root / "root_cause_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"plan_csv={output_root / 'plan.csv'}")
    print(f"branch_summary_csv={output_root / 'branch_summary.csv'}")
    print(f"root_cause_ranking_csv={output_root / 'root_cause_ranking.csv'}")
    print(f"root_cause_report_json={output_root / 'root_cause_report.json'}")
    print(f"top_supported_cause={report.get('top_supported_cause')}")
    print(f"top_branch={report.get('top_branch')}")
    print(f"top_support_score={report.get('top_support_score')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

