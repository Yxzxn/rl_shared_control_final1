#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _safe_float(x, d=np.nan):
    try:
        return float(x)
    except Exception:
        return float(d)


def _read_csv(path: Path) -> List[dict]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: List[dict], fields: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage2 task C: D-line discrete collapse rootcause")
    p.add_argument("--d-runtime-dir", default="")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _auto_find_d_runtime() -> Path | None:
    logs = sorted(glob.glob("subtrain3/experiments/**/line_d/runtime_copy/logs/train_log*.csv", recursive=True))
    if not logs:
        return None
    # prefer non-smoke with most rows
    best = None
    best_rows = -1
    for lp in logs:
        if "smoke" in lp.lower():
            continue
        try:
            with open(lp, "r", encoding="utf-8") as f:
                rows = sum(1 for _ in f) - 1
        except Exception:
            rows = -1
        if rows > best_rows:
            best_rows = rows
            best = Path(lp).resolve().parents[1]
    if best is not None:
        return best
    return Path(logs[-1]).resolve().parents[1]


def _pick_log(log_dir: Path) -> Path | None:
    cands = sorted(log_dir.glob("train_log*.csv"))
    if not cands:
        return None
    non_smoke = [p for p in cands if "smoke" not in p.name.lower()]
    pool = non_smoke if non_smoke else cands
    best = None
    best_rows = -1
    for p in pool:
        with open(p, "r", encoding="utf-8") as f:
            rows = sum(1 for _ in f) - 1
        if rows > best_rows:
            best_rows = rows
            best = p
    return best


def _plot(rows: List[dict], xkey: str, ykeys: List[str], out: Path, title: str):
    xs = np.asarray([_safe_float(r.get(xkey, np.nan)) for r in rows], dtype=np.float64)
    plt.figure(figsize=(10, 4.5))
    for y in ykeys:
        ys = np.asarray([_safe_float(r.get(y, np.nan)) for r in rows], dtype=np.float64)
        plt.plot(xs, ys, linewidth=1.3, label=y)
    plt.xlabel(xkey)
    plt.title(title)
    plt.grid(alpha=0.25)
    plt.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> int:
    args = _parse()
    out_dir = Path(args.output_dir).resolve()

    d_runtime = Path(args.d_runtime_dir).resolve() if args.d_runtime_dir else _auto_find_d_runtime()
    if d_runtime is None:
        out_dir.mkdir(parents=True, exist_ok=False)
        msg = "未找到 D 线输入：没有发现 line_d/runtime_copy/logs/train_log*.csv"
        (out_dir / "dline_rootcause_summary.txt").write_text(msg, encoding="utf-8")
        print(json.dumps({"ok": False, "reason": msg, "output_dir": str(out_dir)}, ensure_ascii=False, indent=2))
        return 0

    log_path = _pick_log(d_runtime / "logs")
    if log_path is None:
        out_dir.mkdir(parents=True, exist_ok=False)
        msg = f"未找到 D 线日志: {d_runtime}/logs"
        (out_dir / "dline_rootcause_summary.txt").write_text(msg, encoding="utf-8")
        print(json.dumps({"ok": False, "reason": msg, "output_dir": str(out_dir)}, ensure_ascii=False, indent=2))
        return 0

    if args.dry_run:
        print(json.dumps({
            "d_runtime_dir": str(d_runtime),
            "log_path": str(log_path),
            "output_dir": str(out_dir),
            "outputs": [
                str(out_dir / "dline_training_drift.csv"),
                str(out_dir / "fig_dline_replan_entropy_kl.png"),
                str(out_dir / "fig_dline_logit_gap.png"),
                str(out_dir / "fig_dline_precision_recall_f1.png"),
                str(out_dir / "dline_rootcause_summary.txt"),
            ],
        }, ensure_ascii=False, indent=2))
        return 0

    out_dir.mkdir(parents=True, exist_ok=False)
    rows = _read_csv(log_path)

    out_rows: List[dict] = []
    for r in rows:
        step = _safe_float(r.get("step", np.nan))
        mean_prob = _safe_float(r.get("prob_replan_mean", np.nan))
        std_prob = _safe_float(r.get("prob_replan_std", np.nan))
        sat = np.nan
        if np.isfinite(mean_prob) and np.isfinite(std_prob):
            sat = float((mean_prob < 0.1) or (mean_prob > 0.9))
        out_rows.append({
            "step": step,
            "replan_ratio": _safe_float(r.get("replan_ratio", np.nan)),
            "mean_prob_replan": mean_prob,
            "entropy_d": _safe_float(r.get("entropy_d", np.nan)),
            "approx_kl_d": _safe_float(r.get("approx_kl_d", np.nan)),
            "clipfrac_d": _safe_float(r.get("clipfrac_d", np.nan)),
            "loss_actor_d": _safe_float(r.get("loss_actor_d", np.nan)),
            "prob_replan_std": std_prob,
            "saturation_rate": sat,
            "logit_gap_mean": _safe_float(r.get("logit_gap_mean", np.nan)),
            "logit_gap_std": _safe_float(r.get("logit_gap_std", np.nan)),
            "advantage_on_trigger_samples_mean": _safe_float(r.get("adv_mean_a1", np.nan)),
            "advantage_on_no_trigger_samples_mean": _safe_float(r.get("adv_mean_a0", np.nan)),
            "trigger_precision": _safe_float(r.get("oracle_precision", np.nan)),
            "trigger_recall": _safe_float(r.get("oracle_recall", np.nan)),
            "trigger_f1": _safe_float(r.get("oracle_f1", np.nan)),
            "next_decision_replan_rate_after_trigger": _safe_float(r.get("next_decision_replan_rate_after_trigger", np.nan)),
        })

    fields = list(out_rows[0].keys()) if out_rows else [
        "step", "replan_ratio", "mean_prob_replan", "entropy_d", "approx_kl_d", "clipfrac_d", "loss_actor_d",
        "prob_replan_std", "saturation_rate", "logit_gap_mean", "logit_gap_std",
        "advantage_on_trigger_samples_mean", "advantage_on_no_trigger_samples_mean",
        "trigger_precision", "trigger_recall", "trigger_f1", "next_decision_replan_rate_after_trigger",
    ]
    _write_csv(out_dir / "dline_training_drift.csv", out_rows, fields)

    if out_rows:
        _plot(out_rows, "step", ["replan_ratio", "entropy_d", "approx_kl_d"], out_dir / "fig_dline_replan_entropy_kl.png", "D-line replan/entropy/KL")
        _plot(out_rows, "step", ["logit_gap_mean", "logit_gap_std"], out_dir / "fig_dline_logit_gap.png", "D-line logit gap")
        _plot(out_rows, "step", ["trigger_precision", "trigger_recall", "trigger_f1"], out_dir / "fig_dline_precision_recall_f1.png", "D-line precision/recall/f1")

    # textual diagnosis
    last = out_rows[-1] if out_rows else {}
    rr = _safe_float(last.get("replan_ratio", np.nan))
    ent = _safe_float(last.get("entropy_d", np.nan))
    lg = _safe_float(last.get("logit_gap_mean", np.nan))

    style = "未知"
    if np.isfinite(rr):
        if rr > 0.75:
            style = "全部塌成几乎一直触发"
        elif rr < 0.05:
            style = "全部塌成几乎不触发"
        elif np.isfinite(ent) and ent < 0.08:
            style = "低熵高置信漂移"
        elif np.isfinite(ent) and ent > 0.4:
            style = "高熵噪声失控"

    notes = [
        f"D runtime: {d_runtime}",
        f"Log: {log_path}",
        f"rows: {len(out_rows)}",
        f"崩坏类型判定: {style}",
        "说明：若 logit_gap/precision/recall 缺失，表示该历史日志未记录对应字段（非本次只读诊断导致）。",
        f"末尾 step={last.get('step', 'NA')}, replan_ratio={rr}, entropy_d={ent}, logit_gap_mean={lg}",
    ]
    (out_dir / "dline_rootcause_summary.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "d_runtime_dir": str(d_runtime),
        "log_path": str(log_path),
        "rows": len(out_rows),
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
