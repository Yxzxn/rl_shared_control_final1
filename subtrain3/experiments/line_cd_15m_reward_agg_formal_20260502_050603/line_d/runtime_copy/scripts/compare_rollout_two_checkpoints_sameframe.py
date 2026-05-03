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
    ap = argparse.ArgumentParser(description="Create side-by-side rollout comparison for two checkpoints.")
    ap.add_argument("--left-rollout", type=str, required=True, help="Rollout dir A (contains summary.csv + map_seed_x/report.png)")
    ap.add_argument("--right-rollout", type=str, required=True, help="Rollout dir B (contains summary.csv + map_seed_x/report.png)")
    ap.add_argument("--left-name", type=str, default="ckpt_A")
    ap.add_argument("--right-name", type=str, default="ckpt_B")
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--max-seeds", type=int, default=10)
    args = ap.parse_args()

    left_root = Path(args.left_rollout).resolve()
    right_root = Path(args.right_rollout).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    lrows = _read_rows(left_root / "summary.csv")
    rrows = _read_rows(right_root / "summary.csv")
    seeds = sorted(set(_seed_dirs(left_root)) & set(_seed_dirs(right_root)) & set(lrows.keys()) & set(rrows.keys()))
    if args.max_seeds > 0:
        seeds = seeds[: args.max_seeds]

    metrics = []
    for s in seeds:
        l = lrows[s]
        r = rrows[s]
        limg = left_root / f"map_seed_{s}" / "report.png"
        rimg = right_root / f"map_seed_{s}" / "report.png"
        out_png = out_dir / f"seed_{s}_rollout_compare.png"

        fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=110)
        for ax, imgp, name, row in [
            (axes[0], limg, args.left_name, l),
            (axes[1], rimg, args.right_name, r),
        ]:
            ax.imshow(plt.imread(str(imgp)))
            ax.axis("off")
            ax.set_title(
                f"{name}\nmean_MED={_fmt(float(row['mean_med']))} | "
                f"trigger={_fmt(float(row['trigger_rate']))} | "
                f"reward={_fmt(float(row['mean_reward']))}",
                fontsize=10,
            )
        d_med = float(r["mean_med"]) - float(l["mean_med"])
        d_tr = float(r["trigger_rate"]) - float(l["trigger_rate"])
        fig.suptitle(
            f"Seed {s} | Δmean_MED({args.right_name}-{args.left_name})={_fmt(d_med)} | "
            f"Δtrigger={_fmt(d_tr)}",
            fontsize=12,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_png)
        plt.close(fig)

        metrics.append(
            {
                "seed": s,
                "left_mean_med": float(l["mean_med"]),
                "left_trigger_rate": float(l["trigger_rate"]),
                "left_mean_reward": float(l["mean_reward"]),
                "right_mean_med": float(r["mean_med"]),
                "right_trigger_rate": float(r["trigger_rate"]),
                "right_mean_reward": float(r["mean_reward"]),
                "delta_mean_med_right_minus_left": d_med,
                "delta_trigger_right_minus_left": d_tr,
                "plot": str(out_png),
            }
        )

    out_csv = out_dir / "rollout_sameframe_metrics.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0].keys()))
        w.writeheader()
        w.writerows(metrics)

    arr_med = np.asarray([m["delta_mean_med_right_minus_left"] for m in metrics], dtype=np.float32)
    arr_tr = np.asarray([m["delta_trigger_right_minus_left"] for m in metrics], dtype=np.float32)
    overall = out_dir / "rollout_sameframe_overall.csv"
    with open(overall, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "n_seeds",
                "left_mean_med_mean",
                "right_mean_med_mean",
                "delta_mean_med_mean",
                "left_trigger_mean",
                "right_trigger_mean",
                "delta_trigger_mean",
            ]
        )
        w.writerow(
            [
                len(metrics),
                float(np.mean([m["left_mean_med"] for m in metrics])),
                float(np.mean([m["right_mean_med"] for m in metrics])),
                float(np.mean(arr_med)),
                float(np.mean([m["left_trigger_rate"] for m in metrics])),
                float(np.mean([m["right_trigger_rate"] for m in metrics])),
                float(np.mean(arr_tr)),
            ]
        )

    print("output_dir:", out_dir)
    print("per_seed_metrics:", out_csv)
    print("overall:", overall)
    print("generated_plots:", len(metrics))


if __name__ == "__main__":
    main()

