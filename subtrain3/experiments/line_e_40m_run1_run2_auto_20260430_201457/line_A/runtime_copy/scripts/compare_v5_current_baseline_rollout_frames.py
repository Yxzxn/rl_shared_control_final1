#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def _read_csv_by_seed(path: Path) -> Dict[int, Dict[str, str]]:
    out: Dict[int, Dict[str, str]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[int(row["seed"])] = row
    return out


def _seed_dirs(path: Path) -> List[int]:
    seeds: List[int] = []
    for p in sorted(path.glob("map_seed_*")):
        if not p.is_dir():
            continue
        try:
            seeds.append(int(p.name.split("_")[-1]))
        except Exception:
            pass
    return seeds


def _fmt(v: float, nd: int = 3) -> str:
    return f"{v:.{nd}f}"


def _make_one(
    seed: int,
    out_png: Path,
    cur_base_img: Path,
    cur_roll_img: Path,
    v5_base_img: Path,
    v5_roll_img: Path,
    cur_base_row: Dict[str, str],
    cur_roll_row: Dict[str, str],
    v5_base_row: Dict[str, str],
    v5_roll_row: Dict[str, str],
):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=110)
    pairs = [
        ("Current Baseline", cur_base_img, cur_base_row, "baseline"),
        ("Current Rollout", cur_roll_img, cur_roll_row, "rollout"),
        ("V5 Baseline", v5_base_img, v5_base_row, "baseline"),
        ("V5 Rollout", v5_roll_img, v5_roll_row, "rollout"),
    ]

    for ax, (name, p, row, mode) in zip(axes.flatten(), pairs):
        img = plt.imread(str(p))
        ax.imshow(img)
        ax.axis("off")
        if mode == "baseline":
            emed = float(row["mean_emed_paper"])
            medf = float(row["mean_med_frame"])
            trig = float(row.get("replan_success_rate", 0.0))
            ax.set_title(
                f"{name}\n"
                f"eMED={_fmt(emed)} | MED_frame={_fmt(medf)} | replan_success={_fmt(trig)}",
                fontsize=10,
            )
        else:
            med = float(row["mean_med"])
            trig = float(row["trigger_rate"])
            rew = float(row["mean_reward"])
            ax.set_title(
                f"{name}\n"
                f"mean_MED={_fmt(med)} | trigger={_fmt(trig)} | reward={_fmt(rew)}",
                fontsize=10,
            )

    c_gap = float(cur_base_row["mean_emed_paper"]) - float(cur_roll_row["mean_med"])
    v_gap = float(v5_base_row["mean_emed_paper"]) - float(v5_roll_row["mean_med"])
    c_tr = float(cur_roll_row["trigger_rate"])
    v_tr = float(v5_roll_row["trigger_rate"])
    fig.suptitle(
        f"Seed {seed} | Current gap={_fmt(c_gap)} trigger={_fmt(c_tr)} | "
        f"V5 gap={_fmt(v_gap)} trigger={_fmt(v_tr)}",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(
        description="Create same-frame comparison plots: current vs v5, baseline vs rollout."
    )
    ap.add_argument(
        "--current-root",
        type=str,
        default="/home/fin/rl_shared_control_final1/subtrain3/diagnostics/fincompare_v5_profile_compare_20260427_run2/current",
    )
    ap.add_argument(
        "--v5-root",
        type=str,
        default="/home/fin/rl_shared_control_final1/subtrain3/diagnostics/fincompare_v5_profile_compare_20260427_run4/v5_exact",
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default="/home/fin/rl_shared_control_final1/subtrain3/diagnostics/compare_current_vs_v5_sameframe",
    )
    ap.add_argument(
        "--max-seeds",
        type=int,
        default=10,
        help="How many seeds to render (from intersection set).",
    )
    args = ap.parse_args()

    current_root = Path(args.current_root).resolve()
    v5_root = Path(args.v5_root).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cur_base = current_root / "baseline"
    cur_roll = current_root / "rollout"
    v5_base = v5_root / "baseline"
    v5_roll = v5_root / "rollout"

    cur_base_rows = _read_csv_by_seed(cur_base / "summary.csv")
    cur_roll_rows = _read_csv_by_seed(cur_roll / "summary.csv")
    v5_base_rows = _read_csv_by_seed(v5_base / "summary.csv")
    v5_roll_rows = _read_csv_by_seed(v5_roll / "summary.csv")

    seeds = sorted(
        set(_seed_dirs(cur_base))
        & set(_seed_dirs(cur_roll))
        & set(_seed_dirs(v5_base))
        & set(_seed_dirs(v5_roll))
        & set(cur_base_rows.keys())
        & set(cur_roll_rows.keys())
        & set(v5_base_rows.keys())
        & set(v5_roll_rows.keys())
    )
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]

    metric_rows = []
    for s in seeds:
        out_png = out_dir / f"seed_{s}_sameframe.png"
        _make_one(
            seed=s,
            out_png=out_png,
            cur_base_img=cur_base / f"map_seed_{s}" / "report.png",
            cur_roll_img=cur_roll / f"map_seed_{s}" / "report.png",
            v5_base_img=v5_base / f"map_seed_{s}" / "report.png",
            v5_roll_img=v5_roll / f"map_seed_{s}" / "report.png",
            cur_base_row=cur_base_rows[s],
            cur_roll_row=cur_roll_rows[s],
            v5_base_row=v5_base_rows[s],
            v5_roll_row=v5_roll_rows[s],
        )
        c_gap = float(cur_base_rows[s]["mean_emed_paper"]) - float(cur_roll_rows[s]["mean_med"])
        v_gap = float(v5_base_rows[s]["mean_emed_paper"]) - float(v5_roll_rows[s]["mean_med"])
        c_tr = float(cur_roll_rows[s]["trigger_rate"])
        v_tr = float(v5_roll_rows[s]["trigger_rate"])
        metric_rows.append(
            {
                "seed": s,
                "current_baseline_emed": float(cur_base_rows[s]["mean_emed_paper"]),
                "current_rollout_mean_med": float(cur_roll_rows[s]["mean_med"]),
                "current_rollout_trigger_rate": c_tr,
                "current_gap_baseline_minus_rollout_med": c_gap,
                "v5_baseline_emed": float(v5_base_rows[s]["mean_emed_paper"]),
                "v5_rollout_mean_med": float(v5_roll_rows[s]["mean_med"]),
                "v5_rollout_trigger_rate": v_tr,
                "v5_gap_baseline_minus_rollout_med": v_gap,
                "delta_gap_v5_minus_current": v_gap - c_gap,
                "delta_trigger_v5_minus_current": v_tr - c_tr,
                "plot": str(out_png),
            }
        )

    out_csv = out_dir / "sameframe_metrics.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)

    # Overall mean row
    def m(k: str) -> float:
        arr = np.asarray([r[k] for r in metric_rows], dtype=np.float32)
        return float(np.mean(arr)) if len(arr) else float("nan")

    out_overall = out_dir / "sameframe_overall.csv"
    with open(out_overall, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "n_seeds",
                "current_gap_mean",
                "v5_gap_mean",
                "delta_gap_v5_minus_current_mean",
                "current_trigger_mean",
                "v5_trigger_mean",
                "delta_trigger_v5_minus_current_mean",
            ]
        )
        w.writerow(
            [
                len(metric_rows),
                m("current_gap_baseline_minus_rollout_med"),
                m("v5_gap_baseline_minus_rollout_med"),
                m("delta_gap_v5_minus_current"),
                m("current_rollout_trigger_rate"),
                m("v5_rollout_trigger_rate"),
                m("delta_trigger_v5_minus_current"),
            ]
        )

    print("output_dir:", out_dir)
    print("per_seed_metrics:", out_csv)
    print("overall:", out_overall)
    print("generated_plots:", len(metric_rows))


if __name__ == "__main__":
    main()

