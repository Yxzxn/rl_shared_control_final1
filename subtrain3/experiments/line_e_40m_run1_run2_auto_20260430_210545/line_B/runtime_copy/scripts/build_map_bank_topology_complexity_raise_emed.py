#!/usr/bin/env python3
"""
Topology-only map-bank sweep to raise baseline eMED into ~1.3-1.4.

Important constraints:
- Do NOT modify main training pipeline code.
- Do NOT tune trajectory fitting style knobs.
- Only tune map topology/layout generation knobs.
- No post-filtering by eMED.
"""

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd, cwd):
    print("[cmd]", " ".join(str(x) for x in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _read_overall(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def _score(mu: float, sd: float, target_mu: float, target_sd: float) -> float:
    # Mean alignment is primary objective; std alignment is secondary.
    return abs(mu - target_mu) + 0.45 * abs(sd - target_sd)


def parse_args():
    p = argparse.ArgumentParser(
        description="Create topology-only map bank candidates and evaluate baseline eMED (no filtering)."
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "diagnostics" / f"topology_complexity_raise_emed_{_ts()}"),
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--probe-total-maps", type=int, default=128)
    p.add_argument("--probe-shard-size", type=int, default=8)
    p.add_argument("--target-mean", type=float, default=1.35)
    p.add_argument("--target-std", type=float, default=0.30)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426, 20260427, 20260428],
    )
    p.add_argument("--max-attempts-per-map", type=int, default=300)
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Topology-only candidates (trajectory style remains locked by builder script).
    candidates = [
        {
            "name": "topo_raise_tight_corridor_16obs",
            "params": {
                "obstacle-target": 16,
                "anchor-count": 5,
                "anchor-t-min": 0.18,
                "anchor-t-max": 0.84,
                "corridor-w-min": 0.70,
                "corridor-w-max": 1.00,
                "anchor-tang-jitter": 0.30,
                "anchor-norm-jitter": 0.18,
                "pair-r-min": 0.36,
                "pair-r-max": 0.58,
                "bg-r-min": 0.30,
                "bg-r-max": 0.52,
                "pair-min-clear": 0.09,
                "corridor-clear-half-width": 0.58,
                "start-goal-keepout": 0.84,
            },
        },
        {
            "name": "topo_raise_dense_18obs",
            "params": {
                "obstacle-target": 18,
                "anchor-count": 6,
                "anchor-t-min": 0.16,
                "anchor-t-max": 0.86,
                "corridor-w-min": 0.74,
                "corridor-w-max": 1.08,
                "anchor-tang-jitter": 0.36,
                "anchor-norm-jitter": 0.22,
                "pair-r-min": 0.36,
                "pair-r-max": 0.60,
                "bg-r-min": 0.32,
                "bg-r-max": 0.54,
                "pair-min-clear": 0.10,
                "corridor-clear-half-width": 0.56,
                "start-goal-keepout": 0.86,
            },
        },
        {
            "name": "topo_raise_narrow_slots_18obs",
            "params": {
                "obstacle-target": 18,
                "anchor-count": 5,
                "anchor-t-min": 0.20,
                "anchor-t-max": 0.82,
                "corridor-w-min": 0.66,
                "corridor-w-max": 0.94,
                "anchor-tang-jitter": 0.26,
                "anchor-norm-jitter": 0.16,
                "pair-r-min": 0.38,
                "pair-r-max": 0.62,
                "bg-r-min": 0.32,
                "bg-r-max": 0.52,
                "pair-min-clear": 0.08,
                "corridor-clear-half-width": 0.62,
                "start-goal-keepout": 0.86,
            },
        },
        {
            "name": "topo_raise_mixed_branches_17obs",
            "params": {
                "obstacle-target": 17,
                "anchor-count": 6,
                "anchor-t-min": 0.17,
                "anchor-t-max": 0.85,
                "corridor-w-min": 0.78,
                "corridor-w-max": 1.12,
                "anchor-tang-jitter": 0.40,
                "anchor-norm-jitter": 0.24,
                "pair-r-min": 0.34,
                "pair-r-max": 0.56,
                "bg-r-min": 0.30,
                "bg-r-max": 0.52,
                "pair-min-clear": 0.10,
                "corridor-clear-half-width": 0.57,
                "start-goal-keepout": 0.84,
            },
        },
    ]

    # keep probe budget <= 800 maps
    if int(args.probe_total_maps) * len(candidates) > 800:
        raise ValueError("validation budget exceeded (>800 maps)")

    rows = []
    for i, cand in enumerate(candidates, start=1):
        run_dir = out_root / f"cand_{i:02d}_{cand['name']}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON,
            str(ROOT / "scripts" / "build_map_bank_parametric_no_filter.py"),
            "--config",
            str(Path(args.config).resolve()),
            "--output-dir",
            str(run_dir),
            "--total-maps",
            str(int(args.probe_total_maps)),
            "--shard-size",
            str(int(args.probe_shard_size)),
            "--workers",
            str(int(args.workers)),
            "--seed",
            str(2026042700 + i * 111),
            "--max-attempts-per-map",
            str(int(args.max_attempts_per_map)),
            "--run-baseline-eval",
            "--eval-seeds",
            *[str(int(s)) for s in args.seeds],
        ]
        for k, v in cand["params"].items():
            cmd.extend([f"--{k}", str(v)])
        _run(cmd, ROOT)

        ov = _read_overall(run_dir / "baseline_eval" / "overall_stats.csv")
        mu = float(ov["avg_emed_paper_over_seeds"])
        sd = float(ov["std_emed_paper_over_seeds"])
        lr_mu = float(ov["avg_human_len_ratio_vs_shortest"])
        lr_sd = float(ov["std_human_len_ratio_vs_shortest"])
        sc = _score(mu, sd, float(args.target_mean), float(args.target_std))
        rows.append(
            {
                "candidate": cand["name"],
                "avg_emed_paper_over_seeds": mu,
                "std_emed_paper_over_seeds": sd,
                "avg_human_len_ratio_vs_shortest": lr_mu,
                "std_human_len_ratio_vs_shortest": lr_sd,
                "score": sc,
                "run_dir": str(run_dir),
                "params": json.dumps(cand["params"], ensure_ascii=False),
            }
        )
        print(
            f"[result] {cand['name']}: eMED={mu:.6f} ± {sd:.6f}, "
            f"len_ratio={lr_mu:.3f}±{lr_sd:.3f}, score={sc:.6f}"
        )

    rows.sort(key=lambda r: float(r["score"]))
    best = rows[0]

    out_csv = out_root / "candidate_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    manifest = {
        "goal": "topology-only raise baseline_eMED_paper to 1.3~1.4 (no fitting-style tuning, no filtering)",
        "probe_total_maps": int(args.probe_total_maps),
        "probe_shard_size": int(args.probe_shard_size),
        "workers": int(args.workers),
        "seeds": [int(s) for s in args.seeds],
        "max_attempts_per_map": int(args.max_attempts_per_map),
        "best": best,
        "summary_csv": str(out_csv),
    }
    (out_root / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Done ===")
    print(f"summary_csv={out_csv}")
    print(
        f"best={best['candidate']} | "
        f"eMED={float(best['avg_emed_paper_over_seeds']):.6f} ± "
        f"{float(best['std_emed_paper_over_seeds']):.6f}"
    )


if __name__ == "__main__":
    main()
