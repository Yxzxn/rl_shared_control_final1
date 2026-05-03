#!/usr/bin/env python3
import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def _read_rows(path: Path) -> Dict[int, Dict[str, str]]:
    out: Dict[int, Dict[str, str]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["seed"])] = r
    return out


def _seed_dirs(root: Path) -> List[int]:
    seeds: List[int] = []
    for p in sorted(root.glob("map_seed_*")):
        if p.is_dir():
            try:
                seeds.append(int(p.name.split("_")[-1]))
            except Exception:
                pass
    return seeds


def _fmt(v: float, n: int = 3) -> str:
    return f"{v:.{n}f}"


def main():
    ap = argparse.ArgumentParser(description="Render baseline vs rollout same-frame comparison plots.")
    ap.add_argument("--baseline-dir", type=str, required=True, help="baseline output dir with summary.csv and map_seed_x/report.png")
    ap.add_argument("--rollout-dir", type=str, required=True, help="rollout output dir with summary.csv and map_seed_x/report.png")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--max-seeds", type=int, default=10)
    args = ap.parse_args()

    bdir = Path(args.baseline_dir).resolve()
    rdir = Path(args.rollout_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    brows = _read_rows(bdir / "summary.csv")
    rrows = _read_rows(rdir / "summary.csv")
    seeds = sorted(set(_seed_dirs(bdir)) & set(_seed_dirs(rdir)) & set(brows.keys()) & set(rrows.keys()))
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]
    if not seeds:
        raise RuntimeError("No common seeds found between baseline and rollout outputs.")

    rows = []
    for s in seeds:
        bp = bdir / f"map_seed_{s}" / "report.png"
        rp = rdir / f"map_seed_{s}" / "report.png"
        if not bp.exists() or not rp.exists():
            continue

        br = brows[s]
        rr = rrows[s]

        fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=120)
        axes[0].imshow(plt.imread(str(bp)))
        axes[0].axis("off")
        axes[0].set_title(
            "Baseline (持续触发, 无意图域)\n"
            f"eMED={_fmt(float(br['mean_emed_paper']))} | "
            f"MED_frame={_fmt(float(br['mean_med_frame']))}",
            fontsize=10,
        )

        axes[1].imshow(plt.imread(str(rp)))
        axes[1].axis("off")
        axes[1].set_title(
            "Rollout (模型策略)\n"
            f"mean_MED={_fmt(float(rr['mean_med']))} | "
            f"trigger={_fmt(float(rr['trigger_rate']))} | "
            f"reward={_fmt(float(rr['mean_reward']))}",
            fontsize=10,
        )

        gap = float(br["mean_emed_paper"]) - float(rr["mean_med"])
        fig.suptitle(f"Seed {s} | gap = baseline_eMED - rollout_mean_MED = {_fmt(gap)}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_png = out_dir / f"seed_{s}_baseline_rollout_sameframe.png"
        fig.savefig(out_png)
        plt.close(fig)

        rows.append(
            {
                "seed": int(s),
                "baseline_eMED": float(br["mean_emed_paper"]),
                "baseline_MED_frame": float(br["mean_med_frame"]),
                "rollout_mean_MED": float(rr["mean_med"]),
                "rollout_trigger_rate": float(rr["trigger_rate"]),
                "rollout_mean_reward": float(rr["mean_reward"]),
                "gap_baseline_minus_rollout_med": gap,
                "plot": str(out_png),
            }
        )

    if not rows:
        raise RuntimeError("No plots generated. Check report.png files.")

    out_csv = out_dir / "sameframe_metrics.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    arr_b = np.asarray([r["baseline_eMED"] for r in rows], dtype=np.float32)
    arr_m = np.asarray([r["rollout_mean_MED"] for r in rows], dtype=np.float32)
    arr_t = np.asarray([r["rollout_trigger_rate"] for r in rows], dtype=np.float32)
    arr_g = np.asarray([r["gap_baseline_minus_rollout_med"] for r in rows], dtype=np.float32)

    out_overall = out_dir / "sameframe_overall.csv"
    with open(out_overall, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "n_seeds",
                "baseline_eMED_mean",
                "baseline_eMED_std",
                "rollout_mean_MED_mean",
                "rollout_mean_MED_std",
                "rollout_trigger_rate_mean",
                "rollout_trigger_rate_std",
                "gap_mean",
                "gap_std",
            ]
        )
        w.writerow(
            [
                len(rows),
                float(np.mean(arr_b)),
                float(np.std(arr_b, ddof=1)) if len(arr_b) > 1 else 0.0,
                float(np.mean(arr_m)),
                float(np.std(arr_m, ddof=1)) if len(arr_m) > 1 else 0.0,
                float(np.mean(arr_t)),
                float(np.std(arr_t, ddof=1)) if len(arr_t) > 1 else 0.0,
                float(np.mean(arr_g)),
                float(np.std(arr_g, ddof=1)) if len(arr_g) > 1 else 0.0,
            ]
        )

    print("output_dir:", out_dir)
    print("per_seed:", out_csv)
    print("overall:", out_overall)
    print("generated_plots:", len(rows))


if __name__ == "__main__":
    main()

