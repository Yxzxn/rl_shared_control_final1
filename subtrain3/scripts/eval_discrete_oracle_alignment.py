#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _safe_float(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return float(d)


def _safe_int(x, d=0):
    try:
        return int(float(x))
    except Exception:
        return int(d)


def _roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(np.int32)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(s)) + 1
    pos_ranks = np.sum(ranks[y == 1])
    auc = (pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def _pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(np.int32)
    pos = int(np.sum(y == 1))
    if pos == 0:
        return float("nan")
    order = np.argsort(-s)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(pos, 1)
    r = np.concatenate(([0.0], recall))
    p = np.concatenate(([1.0], precision))
    return float(np.sum((r[1:] - r[:-1]) * p[1:]))


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = _confusion(y_true, y_pred)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    fpr = fp / max(fp + tn, 1)
    fnr = fn / max(fn + tp, 1)
    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "trigger_precision": float(precision),
        "trigger_recall": float(recall),
        "trigger_f1": float(f1),
        "false_positive_rate": float(fpr),
        "false_negative_rate": float(fnr),
        "pr_auc": _pr_auc(y_true, score),
        "roc_auc": _roc_auc(y_true, score),
    }


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage2 task A: discrete-oracle alignment (read-only)")
    p.add_argument("--stage1-dir", required=True)
    p.add_argument("--oracle-trace", required=True)
    p.add_argument("--eps-list", nargs="+", type=float, default=[0.00, 0.04, 0.08, 0.10, 0.12])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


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


def _plot_line(rows: List[dict], xkey: str, ykeys: List[str], out: Path, title: str):
    ckpts = sorted(set(_safe_int(r[xkey]) for r in rows))
    plt.figure(figsize=(10, 4.5))
    for y in ykeys:
        ys = []
        for c in ckpts:
            vals = [_safe_float(r[y]) for r in rows if _safe_int(r[xkey]) == c]
            ys.append(float(np.mean(vals)) if vals else np.nan)
        plt.plot(ckpts, ys, marker="o", label=y)
    plt.grid(alpha=0.25)
    plt.title(title)
    plt.xlabel(xkey)
    plt.legend()
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=180, bbox_inches="tight")
    plt.close()


def main() -> int:
    args = _parse()
    stage1_dir = Path(args.stage1_dir).resolve()
    out_dir = Path(args.output_dir).resolve()

    per_decision_path = stage1_dir / "checkpoint_sweep" / "per_decision.csv"
    summary_path = stage1_dir / "checkpoint_sweep" / "summary.csv"
    oracle_trace_path = Path(args.oracle_trace).resolve()

    if args.dry_run:
        print(json.dumps({
            "stage1_dir": str(stage1_dir),
            "oracle_trace": str(oracle_trace_path),
            "output_dir": str(out_dir),
            "inputs": [str(per_decision_path), str(summary_path), str(oracle_trace_path)],
            "eps_list": [float(x) for x in args.eps_list],
            "outputs": [
                str(out_dir / "per_decision_with_oracle_label.csv"),
                str(out_dir / "per_checkpoint_oracle_alignment.csv"),
                str(out_dir / "fig_discrete_pr_f1_vs_checkpoint.png"),
                str(out_dir / "fig_discrete_precision_recall_by_eps.png"),
                str(out_dir / "fig_discrete_replan_ratio_entropy.png"),
                str(out_dir / "fig_discrete_saturation_ambiguous.png"),
            ],
        }, ensure_ascii=False, indent=2))
        return 0

    per_rows = _read_csv(per_decision_path)
    sum_rows = _read_csv(summary_path)
    trace_rows = _read_csv(oracle_trace_path)

    oracle_by_key: Dict[Tuple[int, int], float] = {}
    for r in trace_rows:
        mid = _safe_int(r.get("global_idx", r.get("map_id", -1)), -1)
        did = _safe_int(r.get("decision_idx", r.get("decision_id", -1)), -1)
        imp = _safe_float(r.get("oracle_improve", r.get("med_improve", 0.0)), 0.0)
        if mid >= 0 and did >= 0:
            oracle_by_key[(mid, did)] = imp

    det_rows = [r for r in per_rows if r.get("policy_mode", "") == "deterministic"]
    labeled_rows: List[dict] = []
    for r in det_rows:
        mid = _safe_int(r.get("map_id", -1), -1)
        did = _safe_int(r.get("decision_idx", -1), -1)
        imp = oracle_by_key.get((mid, did), 0.0)
        rr = dict(r)
        rr["oracle_improve"] = float(imp)
        for eps in args.eps_list:
            key = f"oracle_label_eps_{eps:.2f}".replace(".", "p")
            rr[key] = int(imp > float(eps))
        labeled_rows.append(rr)

    # add temporal metrics helper columns
    by_ckpt_map: Dict[Tuple[int, int], List[dict]] = {}
    for r in labeled_rows:
        ck = _safe_int(r["checkpoint_actual_step"])  # aligned with stage1
        mid = _safe_int(r["map_id"])
        by_ckpt_map.setdefault((ck, mid), []).append(r)

    for _, seq in by_ckpt_map.items():
        seq.sort(key=lambda x: _safe_int(x["decision_idx"]))
        prev_a = None
        prev_trig = None
        for rr in seq:
            a = int(_safe_int(rr.get("deterministic_action_d", 0)) == 1 and _safe_int(rr.get("can_replan", 0)) == 1)
            rr["pred_trigger"] = a
            rr["switch_flag"] = int(prev_a is not None and a != prev_a)
            rr["next_decision_replan_after_trigger"] = -1
            if prev_trig == 1:
                rr["next_decision_replan_after_trigger"] = int(a)
            prev_a = a
            prev_trig = a

    summary_out: List[dict] = []
    ckpts = sorted(set(_safe_int(r["checkpoint_actual_step"]) for r in labeled_rows))
    for ck in ckpts:
        rows_ck = [r for r in labeled_rows if _safe_int(r["checkpoint_actual_step"]) == ck]
        probs = np.asarray([_safe_float(r.get("prob_replan", 0.0)) for r in rows_ck], dtype=np.float64)
        entropy = np.asarray([_safe_float(r.get("entropy_d", 0.0)) for r in rows_ck], dtype=np.float64)
        pred = np.asarray([_safe_int(r.get("pred_trigger", 0)) for r in rows_ck], dtype=np.int32)
        can = np.asarray([_safe_int(r.get("can_replan", 0)) for r in rows_ck], dtype=np.int32)

        base = {
            "checkpoint_actual_step": ck,
            "deterministic_replan_ratio": float(np.mean(pred)) if len(pred) else np.nan,
            "mean_prob_replan": float(np.mean(probs)) if len(probs) else np.nan,
            "entropy_d_mean": float(np.mean(entropy)) if len(entropy) else np.nan,
            "saturation_rate": float(np.mean((probs < 0.1) | (probs > 0.9))) if len(probs) else np.nan,
            "ambiguous_rate": float(np.mean((probs > 0.4) & (probs < 0.6))) if len(probs) else np.nan,
            "trigger_given_can_replan": float(np.sum(pred) / max(np.sum(can), 1e-9)),
            "next_decision_replan_rate_after_trigger": float(np.mean([_safe_float(r["next_decision_replan_after_trigger"]) for r in rows_ck if _safe_int(r["next_decision_replan_after_trigger"], -1) >= 0])) if rows_ck else np.nan,
            "switch_rate": float(np.mean([_safe_float(r["switch_flag"]) for r in rows_ck])) if rows_ck else np.nan,
        }

        for eps in args.eps_list:
            lbl_key = f"oracle_label_eps_{eps:.2f}".replace(".", "p")
            y = np.asarray([_safe_int(r.get(lbl_key, 0)) for r in rows_ck], dtype=np.int32)
            m = _metrics(y, pred, probs)
            row = dict(base)
            row["eps"] = float(eps)
            row.update(m)
            summary_out.append(row)

    # write per-decision
    fields = sorted({k for r in labeled_rows for k in r.keys()} | {"pred_trigger", "switch_flag", "next_decision_replan_after_trigger"})
    _write_csv(out_dir / "per_decision_with_oracle_label.csv", labeled_rows, fields)

    sum_fields = [
        "checkpoint_actual_step", "eps",
        "deterministic_replan_ratio", "mean_prob_replan", "entropy_d_mean",
        "saturation_rate", "ambiguous_rate",
        "trigger_precision", "trigger_recall", "trigger_f1",
        "false_positive_rate", "false_negative_rate", "pr_auc", "roc_auc",
        "trigger_given_can_replan", "next_decision_replan_rate_after_trigger", "switch_rate",
        "tp", "tn", "fp", "fn",
    ]
    _write_csv(out_dir / "per_checkpoint_oracle_alignment.csv", summary_out, sum_fields)

    # plots
    _plot_line(summary_out, "checkpoint_actual_step", ["trigger_precision", "trigger_recall", "trigger_f1"], out_dir / "fig_discrete_pr_f1_vs_checkpoint.png", "PR/F1 vs checkpoint")

    eps_target = 0.08
    rows_e = [r for r in summary_out if abs(_safe_float(r["eps"]) - eps_target) < 1e-9]
    _plot_line(rows_e, "checkpoint_actual_step", ["deterministic_replan_ratio", "entropy_d_mean"], out_dir / "fig_discrete_replan_ratio_entropy.png", f"replan_ratio & entropy @ eps={eps_target}")
    _plot_line(rows_e, "checkpoint_actual_step", ["saturation_rate", "ambiguous_rate"], out_dir / "fig_discrete_saturation_ambiguous.png", f"saturation & ambiguous @ eps={eps_target}")

    # precision/recall by eps (avg across ckpt)
    eps_vals = sorted(set(_safe_float(r["eps"]) for r in summary_out))
    p = [float(np.mean([_safe_float(r["trigger_precision"]) for r in summary_out if abs(_safe_float(r["eps"]) - e) < 1e-9])) for e in eps_vals]
    r = [float(np.mean([_safe_float(r["trigger_recall"]) for r in summary_out if abs(_safe_float(r["eps"]) - e) < 1e-9])) for e in eps_vals]
    plt.figure(figsize=(8, 4.5))
    plt.plot(eps_vals, p, marker="o", label="precision")
    plt.plot(eps_vals, r, marker="o", label="recall")
    plt.grid(alpha=0.25)
    plt.xlabel("eps")
    plt.ylabel("value")
    plt.title("precision/recall by oracle eps")
    plt.legend()
    plt.savefig(out_dir / "fig_discrete_precision_recall_by_eps.png", dpi=180, bbox_inches="tight")
    plt.close()

    # notes
    notes = []
    for e in eps_vals:
        rows = [x for x in summary_out if abs(_safe_float(x["eps"]) - e) < 1e-9]
        rr = float(np.mean([_safe_float(x["deterministic_replan_ratio"]) for x in rows])) if rows else float("nan")
        rec = float(np.mean([_safe_float(x["trigger_recall"]) for x in rows])) if rows else float("nan")
        fpr = float(np.mean([_safe_float(x["false_positive_rate"]) for x in rows])) if rows else float("nan")
        ent = float(np.mean([_safe_float(x["entropy_d_mean"]) for x in rows])) if rows else float("nan")
        notes.append(f"eps={e:.2f}: replan_ratio={rr:.4f}, recall={rec:.4f}, fpr={fpr:.4f}, entropy={ent:.4f}")
    (out_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "rows_in": len(det_rows),
        "rows_out": len(labeled_rows),
        "summary_rows": len(summary_out),
        "output_dir": str(out_dir),
        "summary_csv": str(out_dir / "per_checkpoint_oracle_alignment.csv"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
