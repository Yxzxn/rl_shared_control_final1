#!/usr/bin/env python3
"""
Topology-complexity raising by trajectory topology only.

Hard constraint:
- Keep obstacle generation strategy unchanged (inherit base config as-is).
- Only tune trajectory-topology related knobs in human trajectory generation.
- No post-filter by eMED.
"""

import argparse
import copy
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd, cwd):
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _read_overall(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def _score(mu: float, sd: float, target_mu: float, target_sd: float) -> float:
    return abs(mu - target_mu) + 0.55 * abs(sd - target_sd)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build map banks by trajectory-topology tuning only (no obstacle strategy change)."
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "diagnostics" / f"topology_by_traj_sampling_only_{_ts()}"),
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
    return p.parse_args()


def _write_cfg(base_cfg: Path, out_cfg: Path, topo_overrides: dict):
    with base_cfg.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    env = cfg["env"]

    # Keep obstacle generation strategy untouched: do NOT modify any obstacle knobs.
    # Force paper-style trajectory pipeline, and only tune topology-side sampling knobs.
    env["human_traj_mode"] = "paper"
    env["human_paper_exact_mode"] = True

    for k, v in topo_overrides.items():
        env[k] = v

    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    with out_cfg.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=False, sort_keys=False)


def main():
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    base_cfg = Path(args.config).resolve()

    # Only topology knobs (no obstacle generator params, no smoothing/fitting params).
    candidates = [
        {
            "name": "paper_default_cap165_diverse_off",
            "topo": {
                "map_pool_require_diverse_routes": False,
                "human_paper_path_len_ratio_cap": 1.65,
            },
        },
        {
            "name": "paper_cap190_diverse_on",
            "topo": {
                "map_pool_require_diverse_routes": True,
                "human_paper_path_len_ratio_cap": 1.90,
            },
        },
        {
            "name": "paper_cap269_diverse_on",
            "topo": {
                "map_pool_require_diverse_routes": True,
                "human_paper_path_len_ratio_cap": 2.69,
            },
        },
        {
            "name": "paper_cap270_diverse_on",
            "topo": {
                "map_pool_require_diverse_routes": True,
                "human_paper_path_len_ratio_cap": 2.70,
            },
        },
        {
            "name": "paper_cap280_diverse_on",
            "topo": {
                "map_pool_require_diverse_routes": True,
                "human_paper_path_len_ratio_cap": 2.80,
            },
        },
    ]

    if int(args.probe_total_maps) * len(candidates) > 800:
        raise ValueError("validation budget exceeded (>800 maps)")

    rows = []
    for i, cand in enumerate(candidates, start=1):
        run_dir = out_root / f"cand_{i:02d}_{cand['name']}"
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_i = run_dir / "config_topology_only.yaml"
        _write_cfg(base_cfg, cfg_i, cand["topo"])

        # Build map bank using main build pipeline (no obstacle strategy override).
        cmd_build = [
            PYTHON,
            str(ROOT / "scripts" / "build_map_bank.py"),
            "--config",
            str(cfg_i),
            "--output-dir",
            str(run_dir / "map_bank"),
            "--total-maps",
            str(int(args.probe_total_maps)),
            "--shard-size",
            str(int(args.probe_shard_size)),
            "--workers",
            str(int(args.workers)),
            "--seed",
            str(2026042700 + i * 101),
        ]
        _run(cmd_build, ROOT)

        # Baseline eval.
        eval_dir = run_dir / "baseline_eval"
        cmd_eval = [
            PYTHON,
            str(ROOT / "scripts" / "continual_trigger_baseline_med.py"),
            "--config",
            str(cfg_i),
            "--output-dir",
            str(eval_dir),
            "--use-disk-map-bank",
            "--disk-map-bank-dir",
            str(run_dir / "map_bank"),
            "--no-intention-planner",
            "gvd_v5",
            "--no-report",
            "--follow-human-traj-motion",
            "--seeds",
            *[str(int(s)) for s in args.seeds],
        ]
        _run(cmd_eval, ROOT)

        ov = _read_overall(eval_dir / "overall_stats.csv")
        mu = float(ov["avg_emed_paper_over_seeds"])
        sd = float(ov["std_emed_paper_over_seeds"])
        lr_mu = float(ov["avg_human_len_ratio_vs_shortest"])
        lr_sd = float(ov["std_human_len_ratio_vs_shortest"])
        sc = _score(mu, sd, float(args.target_mean), float(args.target_std))

        row = {
            "candidate": cand["name"],
            "avg_emed_paper_over_seeds": mu,
            "std_emed_paper_over_seeds": sd,
            "avg_human_len_ratio_vs_shortest": lr_mu,
            "std_human_len_ratio_vs_shortest": lr_sd,
            "score": sc,
            "run_dir": str(run_dir),
            "topology_overrides": json.dumps(cand["topo"], ensure_ascii=False),
            "config_used": str(cfg_i),
            "map_bank_dir": str(run_dir / "map_bank"),
        }
        rows.append(row)
        print(
            f"[result] {cand['name']}: eMED={mu:.6f} ± {sd:.6f}, "
            f"len_ratio={lr_mu:.3f}±{lr_sd:.3f}, score={sc:.6f}",
            flush=True,
        )

    rows.sort(key=lambda r: float(r["score"]))
    best = rows[0]

    out_csv = out_root / "candidate_summary.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    manifest = {
        "goal": "raise baseline eMED by trajectory topology complexity only, without obstacle strategy change",
        "probe_total_maps": int(args.probe_total_maps),
        "probe_shard_size": int(args.probe_shard_size),
        "workers": int(args.workers),
        "seeds": [int(s) for s in args.seeds],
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
