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


COL_ALIAS_ORDER: Dict[str, List[str]] = {
    "oracle_improve": ["oracle_improve", "med_improve"],
    "oracle_h": ["oracle_h", "chosen_h"],
    "oracle_r": ["oracle_r", "chosen_r"],
    "oracle_angle_deg": ["oracle_angle_deg", "chosen_angle_deg"],
    "map_id": ["map_id", "global_idx"],
    "decision_id": ["decision_id", "decision_idx"],
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Oracle improve threshold scan (read-only).")
    p.add_argument("--oracle-trace", required=True)
    p.add_argument("--eps-list", nargs="+", type=float, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _csv_header(path: Path) -> List[str]:
    with path.open("r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.reader(f)
        return next(r, [])


def _quick_count(path: Path, max_rows: int = 200000) -> int:
    n = 0
    with path.open("r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.DictReader(f)
        for _ in r:
            n += 1
            if n >= max_rows:
                break
    return n


def _resolve_col_mapping(header: List[str]) -> Tuple[Dict[str, str], List[str]]:
    resolved: Dict[str, str] = {}
    missing: List[str] = []
    header_set = set(header)
    for canonical, aliases in COL_ALIAS_ORDER.items():
        pick = next((name for name in aliases if name in header_set), None)
        if pick is None:
            missing.append(canonical)
        else:
            resolved[canonical] = pick
    return resolved, missing


def _dry_run(args: argparse.Namespace) -> int:
    oracle_trace = Path(args.oracle_trace).resolve()
    output_dir = Path(args.output_dir).resolve()

    header = _csv_header(oracle_trace)
    col_map, missing = _resolve_col_mapping(header)
    # Hard fail rule: improve column must exist via oracle_improve or med_improve.
    if "oracle_improve" not in col_map:
        print("[dry-run] scan_oracle_improve_threshold")
        print(json.dumps(
            {
                "oracle_trace": str(oracle_trace),
                "error": "Missing required improve column: neither oracle_improve nor med_improve exists.",
                "header_columns": header,
            },
            ensure_ascii=False,
            indent=2,
        ))
        return 2
    row_probe = _quick_count(oracle_trace, max_rows=10000)

    will_read = [str(oracle_trace)]
    will_write = [
        str(output_dir / "oracle_threshold_summary.csv"),
        str(output_dir / "positive_rate_vs_eps.png"),
        str(output_dir / "oracle_angle_vs_eps.png"),
        str(output_dir / "oracle_h_r_vs_eps.png"),
        str(output_dir / "mean_improve_vs_eps.png"),
        str(output_dir / "summary_notes.txt"),
    ]

    print("[dry-run] scan_oracle_improve_threshold")
    print(json.dumps(
        {
            "oracle_trace": str(oracle_trace),
            "eps_list": [float(x) for x in args.eps_list],
            "output_dir": str(output_dir),
            "column_mapping": col_map,
            "header_columns": header,
            "missing_alias_columns": missing,
            "row_probe_first_10000": int(row_probe),
            "will_read": will_read,
            "will_write": will_write,
            "note": "dry-run does not execute threshold scanning",
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _run(args: argparse.Namespace) -> int:
    oracle_trace = Path(args.oracle_trace).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    header = _csv_header(oracle_trace)
    col_map, _ = _resolve_col_mapping(header)
    if "oracle_improve" not in col_map:
        raise RuntimeError(
            f"Missing required improve column: neither oracle_improve nor med_improve exists. header={header}"
        )

    rows = []
    with oracle_trace.open("r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                improve = float(str(row.get(col_map["oracle_improve"], "")).strip())
            except Exception:
                continue
            map_id_raw = str(row.get(col_map.get("map_id", "map_id"), "")).strip()
            dec_raw = str(row.get(col_map.get("decision_id", "decision_id"), "")).strip()
            hs = str(row.get(col_map.get("oracle_h", "oracle_h"), "")).strip()
            rs = str(row.get(col_map.get("oracle_r", "oracle_r"), "")).strip()
            angs = str(row.get(col_map.get("oracle_angle_deg", "oracle_angle_deg"), "")).strip()

            h = float(hs) if hs != "" else math.nan
            rr = float(rs) if rs != "" else math.nan
            ang = float(angs) if angs != "" else math.nan
            map_id = int(float(map_id_raw)) if map_id_raw != "" else -1
            decision_id = int(float(dec_raw)) if dec_raw != "" else -1
            rows.append({
                "oracle_improve": improve,
                "oracle_h": h,
                "oracle_r": rr,
                "oracle_angle_deg": ang,
                "map_id": map_id,
                "decision_id": decision_id,
            })

    if not rows:
        raise RuntimeError("No valid rows parsed from oracle trace")

    eps_list = [float(x) for x in args.eps_list]
    summary = []

    for eps in eps_list:
        pos = [r for r in rows if float(r["oracle_improve"]) > eps]
        neg = [r for r in rows if float(r["oracle_improve"]) <= eps]
        pos_count = len(pos)
        neg_count = len(neg)
        total = max(len(rows), 1)
        positive_rate = float(pos_count / total)

        improve_all = [float(r["oracle_improve"]) for r in rows]
        improve_pos = [float(r["oracle_improve"]) for r in pos]

        def _vals(k: str) -> List[float]:
            return [float(r[k]) for r in pos if not math.isnan(float(r[k]))]

        h_pos = _vals("oracle_h")
        r_pos = _vals("oracle_r")
        a_pos = _vals("oracle_angle_deg")

        # per-map positive rate
        per_map = {}
        for r in rows:
            mid = int(r["map_id"])
            if mid not in per_map:
                per_map[mid] = [0, 0]
            per_map[mid][1] += 1
            if float(r["oracle_improve"]) > eps:
                per_map[mid][0] += 1
        per_map_rates = [v[0] / max(v[1], 1) for v in per_map.values() if v[1] > 0]

        summary.append({
            "eps": eps,
            "positive_rate": positive_rate,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "mean_oracle_improve_all": float(np.mean(improve_all)) if improve_all else 0.0,
            "mean_oracle_improve_positive": float(np.mean(improve_pos)) if improve_pos else 0.0,
            "oracle_h_mean_positive": float(np.mean(h_pos)) if h_pos else 0.0,
            "oracle_r_mean_positive": float(np.mean(r_pos)) if r_pos else 0.0,
            "oracle_angle_mean_positive": float(np.mean(a_pos)) if a_pos else 0.0,
            "oracle_h_std_positive": float(np.std(h_pos)) if len(h_pos) > 1 else 0.0,
            "oracle_r_std_positive": float(np.std(r_pos)) if len(r_pos) > 1 else 0.0,
            "per_map_positive_rate_mean": float(np.mean(per_map_rates)) if per_map_rates else 0.0,
            "per_map_positive_rate_std": float(np.std(per_map_rates)) if len(per_map_rates) > 1 else 0.0,
        })

    # write csv
    out_csv = output_dir / "oracle_threshold_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for r in summary:
            w.writerow(r)

    xs = [r["eps"] for r in summary]
    ys_rate = [r["positive_rate"] for r in summary]
    ys_ang = [r["oracle_angle_mean_positive"] for r in summary]
    ys_h = [r["oracle_h_mean_positive"] for r in summary]
    ys_r = [r["oracle_r_mean_positive"] for r in summary]
    ys_impr = [r["mean_oracle_improve_positive"] for r in summary]

    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys_rate, marker="o")
    plt.xlabel("eps")
    plt.ylabel("positive_rate")
    plt.grid(alpha=0.25)
    plt.savefig(output_dir / "positive_rate_vs_eps.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys_ang, marker="o")
    plt.xlabel("eps")
    plt.ylabel("oracle_angle_mean_positive")
    plt.grid(alpha=0.25)
    plt.savefig(output_dir / "oracle_angle_vs_eps.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys_h, marker="o", label="h")
    plt.plot(xs, ys_r, marker="o", label="r")
    plt.xlabel("eps")
    plt.ylabel("oracle_h/r_mean_positive")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.savefig(output_dir / "oracle_h_r_vs_eps.png", dpi=180, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys_impr, marker="o")
    plt.xlabel("eps")
    plt.ylabel("mean_oracle_improve_positive")
    plt.grid(alpha=0.25)
    plt.savefig(output_dir / "mean_improve_vs_eps.png", dpi=180, bbox_inches="tight")
    plt.close()

    target = 0.275
    best = min(summary, key=lambda r: abs(float(r["positive_rate"]) - target))
    notes = [
        "Recommended eps should keep positive_rate around 0.25~0.30.",
        f"Closest in current scan: eps={best['eps']:.4f}, positive_rate={best['positive_rate']:.4f}.",
    ]
    (output_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "oracle_trace": str(oracle_trace),
        "output_dir": str(output_dir),
        "column_mapping": col_map,
        "rows": len(rows),
        "best_eps_near_0.275": {"eps": best["eps"], "positive_rate": best["positive_rate"]},
        "summary_csv": str(out_csv),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = _parse_args()
    if args.dry_run:
        return _dry_run(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
