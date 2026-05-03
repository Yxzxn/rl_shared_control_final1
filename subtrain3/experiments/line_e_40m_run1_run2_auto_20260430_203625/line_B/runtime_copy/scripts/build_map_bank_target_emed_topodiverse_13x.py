#!/usr/bin/env python3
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


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_yaml(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def _run(cmd: list[str], cwd: Path) -> None:
    print("[cmd]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _read_overall(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return next(csv.DictReader(f))


def _score(mu: float, sd: float, target_mu: float, target_sd: float) -> float:
    return abs(mu - target_mu) + 0.45 * abs(sd - target_sd)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Topology-diverse map-bank probe targeting baseline_eMED_paper ~= 1.3~1.4 ±0.3. "
            "Standalone script; does not touch training pipeline code."
        )
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "diagnostics" / f"map_bank_topodiverse_target13x_{_ts()}"),
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--probe-total-maps", type=int, default=256)
    p.add_argument("--probe-shard-size", type=int, default=8)
    p.add_argument(
        "--probe-seeds",
        type=int,
        nargs="+",
        default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426, 20260427, 20260428],
    )
    p.add_argument("--target-mean", type=float, default=1.35)
    p.add_argument("--target-std", type=float, default=0.30)
    p.add_argument("--no-intention-planner", type=str, default="gvd_v5", choices=["gvd_v5", "astar"])
    p.add_argument("--follow-human-traj-motion", action="store_true", default=True)
    p.add_argument("--seed-base", type=int, default=2026042701)
    p.add_argument(
        "--candidate-set",
        type=str,
        default="base",
        choices=["base", "refine_hit_13x", "single_hit_13x", "seed_sweep_hit_13x"],
        help="base: 3-candidate first pass; refine_hit_13x: 2-candidate second pass; single_hit_13x: one direct hit candidate; seed_sweep_hit_13x: same params with multiple bank seeds.",
    )
    p.add_argument("--single-obstacle-min", type=int, default=16)
    p.add_argument("--single-obstacle-max", type=int, default=16)
    p.add_argument("--single-nn-cv", type=float, default=0.204)
    p.add_argument("--single-grid-cv", type=float, default=0.592)
    p.add_argument("--single-clark", type=float, default=1.212)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if str(args.candidate_set) == "base":
        candidate_count_for_budget = 3
    elif str(args.candidate_set) == "refine_hit_13x":
        candidate_count_for_budget = 2
    elif str(args.candidate_set) == "seed_sweep_hit_13x":
        candidate_count_for_budget = 4
    else:
        candidate_count_for_budget = 1
    if int(args.probe_total_maps) * candidate_count_for_budget > 800:
        raise ValueError(
            f"Validation map budget exceeded: {candidate_count_for_budget} * {args.probe_total_maps} > 800. "
            "Lower --probe-total-maps to keep short validation <= 800 maps."
        )

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # Around known anchor (fix16_diverse_routes ~1.44±0.36 at 1600 maps):
    # use small, topology-preserving tweaks only.
    if str(args.candidate_set) == "seed_sweep_hit_13x":
        seed_offsets = [0, 101, 211, 307]
        candidates = []
        for i, soff in enumerate(seed_offsets):
            candidates.append(
                {
                    "name": f"fix16_seed_sweep_{i+1}",
                    "seed_offset": int(soff),
                    "env_overrides": {
                        "obstacle_count": 16,
                        "obstacle_count_min": 16,
                        "obstacle_count_max": 16,
                        "obstacle_nn_cv_target": 0.205,
                        "obstacle_grid_cv_target": 0.58,
                        "obstacle_clark_target": 1.21,
                        "map_pool_require_diverse_routes": True,
                    },
                }
            )
    elif str(args.candidate_set) == "single_hit_13x":
        candidates = [
            {
                "name": "fix16_single_hit_m13",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": int(args.single_obstacle_min),
                    "obstacle_count_max": int(args.single_obstacle_max),
                    "obstacle_nn_cv_target": float(args.single_nn_cv),
                    "obstacle_grid_cv_target": float(args.single_grid_cv),
                    "obstacle_clark_target": float(args.single_clark),
                    "map_pool_require_diverse_routes": True,
                },
            }
        ]
    elif str(args.candidate_set) == "refine_hit_13x":
        candidates = [
            {
                "name": "fix16_refine_m13_a",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.202,
                    "obstacle_grid_cv_target": 0.585,
                    "obstacle_clark_target": 1.22,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "fix16_refine_m13_b",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 17,
                    "obstacle_nn_cv_target": 0.206,
                    "obstacle_grid_cv_target": 0.60,
                    "obstacle_clark_target": 1.20,
                    "map_pool_require_diverse_routes": True,
                },
            },
        ]
    else:
        candidates = [
            {
                "name": "fix16_anchor_diverse",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.20,
                    "obstacle_grid_cv_target": 0.56,
                    "obstacle_clark_target": 1.24,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "fix16_tune_soft",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.205,
                    "obstacle_grid_cv_target": 0.58,
                    "obstacle_clark_target": 1.21,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "mix15_16_tune_diverse",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.205,
                    "obstacle_grid_cv_target": 0.57,
                    "obstacle_clark_target": 1.22,
                    "map_pool_require_diverse_routes": True,
                },
            },
        ]

    rows = []
    for i, cand in enumerate(candidates, start=1):
        run_dir = out_root / f"cand_{i:02d}_{cand['name']}"
        bank_dir = run_dir / "map_bank"
        eval_dir = run_dir / "baseline_eval"
        cfg_path = run_dir / "config_mapbank.yaml"

        cfg = copy.deepcopy(base_cfg)
        cfg.setdefault("train", {})
        cfg.setdefault("env", {})

        cfg["train"]["rebuild_map_bank_before_train"] = False
        cfg["train"]["map_bank_workers"] = int(args.workers)
        cfg["train"]["map_bank_total_maps"] = int(args.probe_total_maps)
        cfg["train"]["map_bank_shard_size"] = int(args.probe_shard_size)
        cfg["train"]["map_bank_seed"] = "auto"
        cfg["env"].update(cand["env_overrides"])
        cfg["env"]["use_disk_map_bank"] = True
        cfg["env"]["disk_map_bank_dir"] = str(bank_dir)

        _write_yaml(cfg_path, cfg)

        _run(
            [
                sys.executable,
                "scripts/build_map_bank.py",
                "--config",
                str(cfg_path),
                "--output-dir",
                str(bank_dir),
                "--total-maps",
                str(int(args.probe_total_maps)),
                "--shard-size",
                str(int(args.probe_shard_size)),
                "--workers",
                str(int(args.workers)),
                "--seed",
                str(int(args.seed_base) + int(cand.get("seed_offset", i * 137))),
            ],
            cwd=ROOT,
        )

        eval_cmd = [
            sys.executable,
            "scripts/continual_trigger_baseline_med.py",
            "--config",
            str(cfg_path),
            "--output-dir",
            str(eval_dir),
            "--use-disk-map-bank",
            "--disk-map-bank-dir",
            str(bank_dir),
            "--no-intention-planner",
            str(args.no_intention_planner),
            "--no-report",
            "--seeds",
            *[str(s) for s in args.probe_seeds],
        ]
        if bool(args.follow_human_traj_motion):
            eval_cmd.append("--follow-human-traj-motion")

        _run(eval_cmd, cwd=ROOT)

        ov = _read_overall(eval_dir / "overall_stats.csv")
        mu = float(ov["avg_emed_paper_over_seeds"])
        sd = float(ov["std_emed_paper_over_seeds"])
        sc = _score(mu, sd, float(args.target_mean), float(args.target_std))
        rows.append(
            {
                "candidate": cand["name"],
                "avg_emed_paper_over_seeds": mu,
                "std_emed_paper_over_seeds": sd,
                "score": sc,
                "bank_dir": str(bank_dir),
                "config": str(cfg_path),
            }
        )
        print(f"[result] {cand['name']}: {mu:.6f} ± {sd:.6f} | score={sc:.6f}")

    rows.sort(key=lambda r: float(r["score"]))
    best = rows[0]

    summary_csv = out_root / "candidate_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    manifest = {
        "goal": "baseline_eMED_paper around 1.3~1.4 with std around 0.3",
        "probe_total_maps": int(args.probe_total_maps),
        "probe_shard_size": int(args.probe_shard_size),
        "workers": int(args.workers),
        "seeds": [int(x) for x in args.probe_seeds],
        "planner": str(args.no_intention_planner),
        "follow_human_traj_motion": int(bool(args.follow_human_traj_motion)),
        "best": best,
        "summary_csv": str(summary_csv),
    }
    (out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Done ===")
    print(f"summary_csv={summary_csv}")
    print(
        f"best={best['candidate']} | eMED={best['avg_emed_paper_over_seeds']:.6f} ± "
        f"{best['std_emed_paper_over_seeds']:.6f}"
    )


if __name__ == "__main__":
    main()
