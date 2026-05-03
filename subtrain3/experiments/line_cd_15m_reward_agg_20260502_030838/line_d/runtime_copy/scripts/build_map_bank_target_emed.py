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


def _read_overall_stats(csv_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    return row


def _score(mean_v: float, std_v: float, target_mean: float, target_std: float) -> float:
    # Mean alignment is primary; std alignment secondary.
    return abs(mean_v - target_mean) + 0.45 * abs(std_v - target_std)


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    print("[cmd]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build map-bank candidates (no map-level filtering), evaluate baseline_eMED_paper, "
            "and optionally build a final 20k bank with the best candidate."
        )
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "diagnostics" / f"map_bank_target_emed_13x_{_ts()}"),
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--probe-total-maps", type=int, default=1600)
    p.add_argument("--probe-shard-size", type=int, default=100)
    p.add_argument(
        "--probe-seeds",
        type=int,
        nargs="+",
        default=[
            20260421,
            20260422,
            20260423,
            20260424,
            20260425,
            20260426,
            20260427,
            20260428,
            20260429,
            20260430,
        ],
    )
    p.add_argument("--probe-map-bank-seed", type=str, default="auto")
    p.add_argument("--target-mean", type=float, default=1.35)
    p.add_argument("--target-std", type=float, default=0.30)
    p.add_argument("--final-total-maps", type=int, default=20000)
    p.add_argument("--final-shard-size", type=int, default=250)
    p.add_argument("--final-output-dir", type=str, default="")
    p.add_argument("--skip-final-build", action="store_true")
    p.add_argument("--max-candidates", type=int, default=0, help="0 means run all candidates.")
    p.add_argument(
        "--candidate-profile",
        type=str,
        default="default",
        choices=["default", "refine_round2", "fix16_micro_128", "fix16_harder_128"],
        # Additional profile names may be added for targeted short sweeps.
        help="Candidate set profile. refine_round2 runs two tuned candidates near target eMED range.",
    )
    p.add_argument(
        "--eval-no-intention-planner",
        type=str,
        default="gvd_v5",
        choices=["gvd_v5", "astar"],
    )
    p.add_argument("--eval-follow-human-traj-motion", action="store_true", default=True)
    p.add_argument("--no-eval-follow-human-traj-motion", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    # Candidate generation distributions (paper-style, no map filtering):
    # Keep the same generator; only shift obstacle distribution / uniformity.
    profile = str(args.candidate_profile).strip().lower()
    if profile == "fix16_harder_128":
        candidates = [
            {
                "name": "fix16_harder_a",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.24,
                    "obstacle_grid_cv_target": 0.66,
                    "obstacle_clark_target": 1.12,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "fix16_harder_b",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.28,
                    "obstacle_grid_cv_target": 0.72,
                    "obstacle_clark_target": 1.05,
                    "map_pool_require_diverse_routes": True,
                },
            },
        ]
    elif profile == "fix16_micro_128":
        # Micro-tuning around fix16_diverse_routes baseline:
        # base: nn=0.20, grid=0.56, clark=1.24, min=max=16, diverse=True
        candidates = [
            {
                "name": "fix16_micro_a_balanced",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.195,
                    "obstacle_grid_cv_target": 0.55,
                    "obstacle_clark_target": 1.25,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "fix16_micro_b_looser",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.205,
                    "obstacle_grid_cv_target": 0.57,
                    "obstacle_clark_target": 1.23,
                    "map_pool_require_diverse_routes": True,
                },
            },
            {
                "name": "mix15_16_micro_c",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.20,
                    "obstacle_grid_cv_target": 0.56,
                    "obstacle_clark_target": 1.24,
                    "map_pool_require_diverse_routes": True,
                },
            },
        ]
    elif profile == "refine_round2":
        # Refine around last best (1.444±0.361), aiming lower mean/std while
        # preserving map-distribution diversity without map-level filtering.
        candidates = [
            {
                "name": "mix15_16_tuned_nd",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.205,
                    "obstacle_grid_cv_target": 0.56,
                    "obstacle_clark_target": 1.23,
                    "map_pool_require_diverse_routes": False,
                },
            },
            {
                "name": "fix16_tuned_nd",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 16,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.215,
                    "obstacle_grid_cv_target": 0.60,
                    "obstacle_clark_target": 1.20,
                    "map_pool_require_diverse_routes": False,
                },
            },
        ]
    else:
        candidates = [
            {
                "name": "mix15_16_balanced",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.18,
                    "obstacle_grid_cv_target": 0.50,
                    "obstacle_clark_target": 1.30,
                    "map_pool_require_diverse_routes": False,
                },
            },
            {
                "name": "fix16_diverse_routes",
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
                "name": "fix15_compact",
                "env_overrides": {
                    "obstacle_count": 15,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 15,
                    "obstacle_nn_cv_target": 0.19,
                    "obstacle_grid_cv_target": 0.52,
                    "obstacle_clark_target": 1.27,
                    "map_pool_require_diverse_routes": False,
                },
            },
            {
                "name": "mix15_16_loose_uniform",
                "env_overrides": {
                    "obstacle_count": 16,
                    "obstacle_count_min": 15,
                    "obstacle_count_max": 16,
                    "obstacle_nn_cv_target": 0.23,
                    "obstacle_grid_cv_target": 0.62,
                    "obstacle_clark_target": 1.18,
                    "map_pool_require_diverse_routes": False,
                },
            },
        ]
    if int(args.max_candidates) > 0:
        candidates = candidates[: int(args.max_candidates)]

    follow_human = bool(args.eval_follow_human_traj_motion) and (
        not bool(args.no_eval_follow_human_traj_motion)
    )

    rows = []
    for idx, c in enumerate(candidates):
        run_dir = out_root / f"cand_{idx + 1:02d}_{c['name']}"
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
        cfg["train"]["map_bank_seed"] = args.probe_map_bank_seed
        cfg["env"].update(c["env_overrides"])
        cfg["env"]["use_disk_map_bank"] = True
        cfg["env"]["disk_map_bank_dir"] = str(bank_dir)

        _write_yaml(cfg_path, cfg)

        print(f"\n=== Candidate {c['name']} ===")
        _run_cmd(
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
                str(2026042600 + idx * 101),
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
            str(args.eval_no_intention_planner),
            "--no-report",
            "--seeds",
            *[str(s) for s in args.probe_seeds],
        ]
        if follow_human:
            eval_cmd.append("--follow-human-traj-motion")

        _run_cmd(eval_cmd, cwd=ROOT)

        overall = _read_overall_stats(eval_dir / "overall_stats.csv")
        mean_v = float(overall["avg_emed_paper_over_seeds"])
        std_v = float(overall["std_emed_paper_over_seeds"])
        sc = _score(mean_v, std_v, float(args.target_mean), float(args.target_std))
        row = {
            "candidate": c["name"],
            "avg_emed_paper_over_seeds": mean_v,
            "std_emed_paper_over_seeds": std_v,
            "score": sc,
            "seed_count": int(overall.get("seed_count", len(args.probe_seeds))),
            "bank_dir": str(bank_dir),
            "config": str(cfg_path),
        }
        rows.append(row)
        print(
            f"[result] {c['name']}: eMED={mean_v:.6f} ± {std_v:.6f} | score={sc:.6f}"
        )

    rows.sort(key=lambda x: float(x["score"]))
    best = rows[0]

    summary_csv = out_root / "candidate_summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    manifest = {
        "target_mean": float(args.target_mean),
        "target_std": float(args.target_std),
        "workers": int(args.workers),
        "probe_total_maps": int(args.probe_total_maps),
        "probe_shard_size": int(args.probe_shard_size),
        "probe_seeds": [int(x) for x in args.probe_seeds],
        "eval_no_intention_planner": str(args.eval_no_intention_planner),
        "eval_follow_human_traj_motion": int(bool(follow_human)),
        "best_candidate": best,
        "summary_csv": str(summary_csv),
    }

    final_bank_dir = ""
    final_cfg_path = ""
    if not bool(args.skip_final_build):
        if str(args.final_output_dir).strip():
            final_bank_dir = str(Path(args.final_output_dir).resolve())
        else:
            final_bank_dir = str((out_root / "final_map_bank_20k").resolve())
        final_cfg_path = str((out_root / "final_config_mapbank.yaml").resolve())
        cfg = yaml.safe_load(Path(best["config"]).read_text(encoding="utf-8"))
        cfg["train"]["map_bank_total_maps"] = int(args.final_total_maps)
        cfg["train"]["map_bank_shard_size"] = int(args.final_shard_size)
        cfg["train"]["map_bank_workers"] = int(args.workers)
        cfg["env"]["disk_map_bank_dir"] = str(final_bank_dir)
        _write_yaml(Path(final_cfg_path), cfg)
        _run_cmd(
            [
                sys.executable,
                "scripts/build_map_bank.py",
                "--config",
                final_cfg_path,
                "--output-dir",
                final_bank_dir,
                "--total-maps",
                str(int(args.final_total_maps)),
                "--shard-size",
                str(int(args.final_shard_size)),
                "--workers",
                str(int(args.workers)),
                "--seed",
                str(2026042699),
            ],
            cwd=ROOT,
        )

    manifest["final_bank_dir"] = final_bank_dir
    manifest["final_cfg"] = final_cfg_path
    manifest_path = out_root / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== Done ===")
    print(f"summary_csv={summary_csv}")
    print(f"manifest={manifest_path}")
    print(
        "best="
        f"{best['candidate']} | eMED={best['avg_emed_paper_over_seeds']:.6f} ± "
        f"{best['std_emed_paper_over_seeds']:.6f}"
    )
    if final_bank_dir:
        print(f"final_map_bank={final_bank_dir}")


if __name__ == "__main__":
    main()
