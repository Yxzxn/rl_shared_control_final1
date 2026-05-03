#!/usr/bin/env python3
"""
Calibrate topology-only human-trajectory parameters to target baseline eMED around 1.30~1.35
without changing obstacle generation mechanism.

Key constraints:
- Keep obstacle generation strategy unchanged (reuse build_map_bank.py + SharedEnv._build_map_pool).
- Only tune:
  - env.map_pool_require_diverse_routes
  - env.human_paper_path_len_ratio_cap
  - optional env.max_episode_steps (reasonable bound)
- No post-filtering by eMED.

Workflow:
1) short probe on several caps (<=800 maps total)
2) linear reverse-calibration for cap target
3) final probe + per-map distribution checks
4) optional full-shard eval (seed-based) for compatibility with existing reports
"""

import argparse
import copy
import csv
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from planner.replanning import replan_path
from planner.astar import astar_grid
from scripts.continual_trigger_baseline_med import _paper_med_local, _polyline_length


@dataclass
class EvalResult:
    mean: float
    std: float
    p05: float
    p50: float
    p95: float
    min_v: float
    max_v: float
    frac_lt_1p0: float
    frac_gt_1p6: float
    timeout_ratio: float
    goal_ratio: float
    mean_human_len: float
    p95_human_len: float
    mean_len_ratio: float
    p95_len_ratio: float
    n_maps: int


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd: List[str], cwd: Path):
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _write_yaml(path: Path, cfg: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=False, sort_keys=False)


def _load_shard(path: Path):
    z = np.load(path, allow_pickle=False)
    maps = z["maps"]
    inf = z["inflated_maps"]
    cat = z["human_traj_concat"]
    off = z["human_traj_offsets"]
    ln = z["human_traj_lengths"]
    out = []
    for i in range(maps.shape[0]):
        s = int(off[i])
        l = int(ln[i])
        tr = cat[s:s + l]
        out.append({
            "map": maps[i].astype(np.uint8, copy=False),
            "inflated_map": inf[i].astype(np.uint8, copy=False),
            "human_traj": tr.astype(np.float32, copy=False),
        })
    return out


def _load_bank_all_maps(bank_dir: Path):
    shards = sorted(bank_dir.glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards under {bank_dir}")
    out = []
    for sp in shards:
        out.extend(_load_shard(sp))
    return out


def _eval_one_map(env: SharedEnv, sample: Dict, h=2.5, r=1.8, no_intention_planner="gvd_v5") -> Dict:
    env.map_pool = [sample]
    env.reset()

    decision_interval = max(1, int(round(float(env.config["T_decision"]) / max(float(env.config["delta_t"]), 1e-6))))
    max_frames = int(env.max_episode_steps)

    meds_decision = []
    done = False
    frame = 0

    while (not done) and (frame < max_frames):
        paper_med_before = _paper_med_local(
            np.asarray(getattr(env, "robot_path", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32),
            int(getattr(env, "H_r", 100)),
        )
        meds_decision.append(float(paper_med_before))

        # continual trigger baseline (always replan) without intention domain
        new_plan = replan_path(
            env.inflated_map,
            env.robot_pos.copy(),
            env.goal_pos.copy(),
            None,
            env.res,
            sample_count=int(getattr(env, "replan_sample_count", 24)),
            max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
            astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
            no_intention_planner=str(no_intention_planner),
        )
        if new_plan is not None and len(new_plan) > 1:
            sm = env._smooth_robot_path(new_plan, env.robot_pos.copy(), env.goal_pos.copy())
            env.robot_path = np.asarray(sm, dtype=np.float32)
        else:
            a_path = astar_grid(
                env.inflated_map,
                env.robot_pos.copy(),
                env.goal_pos.copy(),
                env.res,
                inflate_obstacles=False,
                max_iter=max(int(getattr(env, "replan_astar_max_iter", 3000)), int(0.25 * float(env.grid_size * env.grid_size))),
            )
            if a_path is not None and len(a_path) > 1:
                sm = env._smooth_robot_path(a_path, env.robot_pos.copy(), env.goal_pos.copy())
                env.robot_path = np.asarray(sm, dtype=np.float32)

        for _ in range(decision_interval):
            if frame >= max_frames:
                break
            _, _, _, done, _info = env.step(0, h, r)
            frame += 1
            if done:
                break

    emed = float(np.mean(meds_decision)) if meds_decision else 0.0
    goal = bool(np.linalg.norm(env.robot_pos - env.goal_pos) < 0.5)
    timeout = bool((frame >= max_frames) and (not goal))

    shortest = astar_grid(
        sample["inflated_map"],
        env.start_pos_template.copy(),
        env.goal_pos_template.copy(),
        env.res,
        inflate_obstacles=False,
        max_iter=max(3000, int(getattr(env, "replan_astar_max_iter", 3000))),
    )
    shortest_len = _polyline_length(np.asarray(shortest, dtype=np.float32)) if (shortest is not None and len(shortest) > 1) else float("nan")
    human_len = _polyline_length(sample["human_traj"])
    len_ratio = float(human_len / max(shortest_len, 1e-6)) if np.isfinite(shortest_len) else float("nan")

    return {
        "emed": emed,
        "goal": int(goal),
        "timeout": int(timeout),
        "frames": int(frame),
        "human_len": float(human_len),
        "len_ratio": float(len_ratio),
    }


def _eval_bank_per_map(config_path: Path, bank_dir: Path, limit_maps: int = -1) -> Tuple[EvalResult, List[Dict]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["follow_human_traj_motion"] = True

    env = SharedEnv(cfg)

    samples = _load_bank_all_maps(bank_dir)
    if limit_maps > 0:
        samples = samples[: int(limit_maps)]

    rows = []
    for i, sample in enumerate(samples, start=1):
        m = _eval_one_map(env, sample)
        m["map_idx"] = int(i - 1)
        rows.append(m)
        if i % 32 == 0:
            print(f"[eval] {i}/{len(samples)} maps", flush=True)

    em = np.asarray([r["emed"] for r in rows], dtype=np.float64)
    hl = np.asarray([r["human_len"] for r in rows], dtype=np.float64)
    lr = np.asarray([r["len_ratio"] for r in rows if np.isfinite(r["len_ratio"])], dtype=np.float64)
    timeout = np.asarray([r["timeout"] for r in rows], dtype=np.float64)
    goal = np.asarray([r["goal"] for r in rows], dtype=np.float64)

    res = EvalResult(
        mean=float(np.mean(em)),
        std=float(np.std(em)),
        p05=float(np.percentile(em, 5)),
        p50=float(np.percentile(em, 50)),
        p95=float(np.percentile(em, 95)),
        min_v=float(np.min(em)),
        max_v=float(np.max(em)),
        frac_lt_1p0=float(np.mean(em < 1.0)),
        frac_gt_1p6=float(np.mean(em > 1.6)),
        timeout_ratio=float(np.mean(timeout > 0.5)),
        goal_ratio=float(np.mean(goal > 0.5)),
        mean_human_len=float(np.mean(hl)),
        p95_human_len=float(np.percentile(hl, 95)),
        mean_len_ratio=float(np.mean(lr)) if len(lr) > 0 else float("nan"),
        p95_len_ratio=float(np.percentile(lr, 95)) if len(lr) > 0 else float("nan"),
        n_maps=int(len(rows)),
    )
    return res, rows


def _to_row(name: str, cap: float, max_steps: int, r: EvalResult) -> Dict:
    return {
        "name": name,
        "cap": float(cap),
        "max_episode_steps": int(max_steps),
        "n_maps": int(r.n_maps),
        "mean_emed": float(r.mean),
        "std_emed": float(r.std),
        "p05_emed": float(r.p05),
        "p50_emed": float(r.p50),
        "p95_emed": float(r.p95),
        "min_emed": float(r.min_v),
        "max_emed": float(r.max_v),
        "frac_lt_1.0": float(r.frac_lt_1p0),
        "frac_gt_1.6": float(r.frac_gt_1p6),
        "timeout_ratio": float(r.timeout_ratio),
        "goal_ratio": float(r.goal_ratio),
        "mean_human_len": float(r.mean_human_len),
        "p95_human_len": float(r.p95_human_len),
        "mean_len_ratio": float(r.mean_len_ratio),
        "p95_len_ratio": float(r.p95_len_ratio),
    }


def main():
    ap = argparse.ArgumentParser(description="Topology-only reverse calibration for baseline eMED 1.30~1.35.")
    ap.add_argument("--base-config", type=str, default=str(ROOT / "config.yaml"))
    ap.add_argument("--output-root", type=str, default=str(ROOT / "diagnostics" / f"topology_calibrated_133_{_ts()}"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--probe-maps", type=int, default=128)
    ap.add_argument("--probe-shard-size", type=int, default=8)
    ap.add_argument("--final-maps", type=int, default=256)
    ap.add_argument("--final-shard-size", type=int, default=8)
    ap.add_argument("--probe-caps", type=str, default="2.10,2.35,2.60")
    ap.add_argument("--target-mean", type=float, default=1.325)
    ap.add_argument("--target-low", type=float, default=1.30)
    ap.add_argument("--target-high", type=float, default=1.35)
    ap.add_argument("--eval-full-shards", action="store_true", default=False)
    ap.add_argument("--skip-full-shards", action="store_true", default=False)
    ap.add_argument("--force-via-level", type=int, default=-1)
    ap.add_argument("--sigma-scale", type=float, default=-1.0)
    ap.add_argument("--fair-iters", type=int, default=-1)
    ap.add_argument("--fair-alpha", type=float, default=-1.0)
    ap.add_argument("--max-episode-step-min", type=int, default=430)
    ap.add_argument("--max-episode-step-max", type=int, default=620)
    args = ap.parse_args()

    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    with open(args.base_config, "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    base_cfg = copy.deepcopy(base_cfg)
    base_cfg.setdefault("env", {})

    # Fixed constraints for this task
    base_cfg["env"]["human_traj_mode"] = "paper"
    base_cfg["env"]["map_pool_require_diverse_routes"] = True
    if "human_paper_force_via_level" in base_cfg["env"]:
        base_cfg["env"]["human_paper_force_via_level"] = int(base_cfg["env"]["human_paper_force_via_level"])
    if int(args.force_via_level) >= 1:
        base_cfg["env"]["human_paper_force_via_level"] = int(max(1, min(5, int(args.force_via_level))))
    if float(args.sigma_scale) > 0:
        base_cfg["env"]["human_paper_sigma_scale"] = float(args.sigma_scale)
    if int(args.fair_iters) > 0:
        base_cfg["env"]["human_paper_fair_iters"] = int(args.fair_iters)
    if float(args.fair_alpha) > 0:
        base_cfg["env"]["human_paper_fair_alpha"] = float(args.fair_alpha)

    probe_caps = [float(x.strip()) for x in args.probe_caps.split(",") if x.strip()]
    if len(probe_caps) < 2:
        raise ValueError("need at least 2 probe caps")
    if int(args.probe_maps) * len(probe_caps) > 800:
        raise ValueError("validation budget exceeded: probe_maps * len(caps) > 800")

    summary_rows = []

    # Step 1: cap probe
    for i, cap in enumerate(probe_caps, start=1):
        run_dir = out_root / f"probe_{i:02d}_cap_{cap:.3f}"
        bank_dir = run_dir / "map_bank"
        cfg = copy.deepcopy(base_cfg)
        cfg["env"]["human_paper_path_len_ratio_cap"] = float(cap)
        cfg_path = run_dir / "config.yaml"
        _write_yaml(cfg_path, cfg)

        cmd_build = [
            PYTHON,
            str(ROOT / "scripts" / "build_map_bank.py"),
            "--config", str(cfg_path),
            "--output-dir", str(bank_dir),
            "--total-maps", str(int(args.probe_maps)),
            "--shard-size", str(int(args.probe_shard_size)),
            "--workers", str(int(args.workers)),
            "--seed", str(2026042900 + i * 103),
        ]
        _run(cmd_build, ROOT)

        ev, rows = _eval_bank_per_map(cfg_path, bank_dir)
        r = _to_row(f"probe_cap_{cap:.3f}", cap, int(cfg["env"].get("max_episode_steps", 0) or 0), ev)
        summary_rows.append(r)

        with open(run_dir / "per_map_metrics.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[probe] cap={cap:.3f} mean={ev.mean:.4f} std={ev.std:.4f} p95={ev.p95:.4f} timeout={ev.timeout_ratio:.3f}", flush=True)

    # Step 2: reverse-calibration (linear fit)
    caps = np.asarray([r["cap"] for r in summary_rows], dtype=np.float64)
    means = np.asarray([r["mean_emed"] for r in summary_rows], dtype=np.float64)
    a, b = np.polyfit(caps, means, 1)
    if abs(float(a)) < 1e-6:
        cap_star = float(caps[np.argmin(np.abs(means - float(args.target_mean)))])
    else:
        cap_star = float((float(args.target_mean) - float(b)) / float(a))
    cap_star = float(np.clip(cap_star, float(np.min(caps)), float(np.max(caps))))

    # Step 3: final build with calibrated cap
    final_dir = out_root / "final_calibrated"
    final_bank = final_dir / "map_bank"
    cfg_final = copy.deepcopy(base_cfg)
    cfg_final["env"]["human_paper_path_len_ratio_cap"] = float(cap_star)

    # conservative linkage: initial max_episode_steps from geometry
    # use default if already present, else derived from map/sg distance logic in env
    cfg_path_tmp = final_dir / "config_tmp.yaml"
    _write_yaml(cfg_path_tmp, cfg_final)

    cmd_build_final = [
        PYTHON,
        str(ROOT / "scripts" / "build_map_bank.py"),
        "--config", str(cfg_path_tmp),
        "--output-dir", str(final_bank),
        "--total-maps", str(int(args.final_maps)),
        "--shard-size", str(int(args.final_shard_size)),
        "--workers", str(int(args.workers)),
        "--seed", "2026042999",
    ]
    _run(cmd_build_final, ROOT)

    # Evaluate once to infer reasonable max_episode_steps
    ev0, rows0 = _eval_bank_per_map(cfg_path_tmp, final_bank)
    step_from_len = int(math.ceil(float(ev0.p95_human_len) / max(float(cfg_final["env"].get("control_step_m", 0.05)), 1e-6) * 1.08))
    step_rec = int(np.clip(step_from_len, int(args.max_episode_step_min), int(args.max_episode_step_max)))
    cfg_final["env"]["max_episode_steps"] = int(step_rec)

    cfg_final_path = final_dir / "config_final.yaml"
    _write_yaml(cfg_final_path, cfg_final)

    # re-eval with linked max_episode_steps (same maps, consistent truncation)
    ev1, rows1 = _eval_bank_per_map(cfg_final_path, final_bank)

    # If mean outside target band, do one correction pass on cap (not random hit)
    cap_adj = float(cap_star)
    if (ev1.mean < float(args.target_low) or ev1.mean > float(args.target_high)) and abs(float(a)) > 1e-6:
        cap_adj = float(cap_star + (float(args.target_mean) - float(ev1.mean)) / float(a))
        cap_adj = float(np.clip(cap_adj, max(1.65, float(np.min(caps)) - 0.25), float(np.max(caps)) + 0.25))

        cfg_final2 = copy.deepcopy(cfg_final)
        cfg_final2["env"]["human_paper_path_len_ratio_cap"] = float(cap_adj)
        cfg_final2_path = final_dir / "config_final_adjusted.yaml"
        _write_yaml(cfg_final2_path, cfg_final2)

        final_bank2 = final_dir / "map_bank_adjusted"
        cmd_build_final2 = [
            PYTHON,
            str(ROOT / "scripts" / "build_map_bank.py"),
            "--config", str(cfg_final2_path),
            "--output-dir", str(final_bank2),
            "--total-maps", str(int(args.final_maps)),
            "--shard-size", str(int(args.final_shard_size)),
            "--workers", str(int(args.workers)),
            "--seed", "2026043001",
        ]
        _run(cmd_build_final2, ROOT)

        ev2, rows2 = _eval_bank_per_map(cfg_final2_path, final_bank2)
        if abs(ev2.mean - float(args.target_mean)) <= abs(ev1.mean - float(args.target_mean)):
            ev1, rows1 = ev2, rows2
            cfg_final = cfg_final2
            cfg_final_path = cfg_final2_path
            final_bank = final_bank2

    # write outputs
    with open(final_dir / "per_map_metrics_final.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows1[0].keys()))
        w.writeheader()
        w.writerows(rows1)

    summary_rows.append(_to_row("final_calibrated", float(cfg_final["env"]["human_paper_path_len_ratio_cap"]), int(cfg_final["env"].get("max_episode_steps", 0)), ev1))

    # Optional full-shard compatibility eval (seed-based), reusing existing script
    full_eval = None
    do_full_shards = bool(args.eval_full_shards) and (not bool(args.skip_full_shards))
    if do_full_shards:
        full_eval_dir = final_dir / "baseline_eval_full_shards"
        cmd_eval = [
            PYTHON,
            str(ROOT / "scripts" / "continual_trigger_baseline_med.py"),
            "--config", str(cfg_final_path),
            "--output-dir", str(full_eval_dir),
            "--use-disk-map-bank",
            "--disk-map-bank-dir", str(final_bank),
            "--no-intention-planner", "gvd_v5",
            "--no-report",
            "--follow-human-traj-motion",
            "--seeds",
        ] + [str(x) for x in range(20271001, 20271257)]  # 256 seeds
        _run(cmd_eval, ROOT)

        with open(full_eval_dir / "overall_stats.csv", "r", encoding="utf-8", newline="") as f:
            row = next(csv.DictReader(f))
        full_eval = {
            "seed_count": 256,
            "avg_emed_paper_over_seeds": float(row["avg_emed_paper_over_seeds"]),
            "std_emed_paper_over_seeds": float(row["std_emed_paper_over_seeds"]),
            "avg_human_len_ratio_vs_shortest": float(row["avg_human_len_ratio_vs_shortest"]),
            "std_human_len_ratio_vs_shortest": float(row["std_human_len_ratio_vs_shortest"]),
            "overall_csv": str(full_eval_dir / "overall_stats.csv"),
        }

    summary_csv = out_root / "calibration_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    final_report = {
        "goal": {
            "target_mean_band": [float(args.target_low), float(args.target_high)],
            "target_center": float(args.target_mean),
            "single_map_prefer_range": [1.0, 1.6],
        },
        "constraints": {
            "obstacle_generation_unchanged": True,
            "topology_knobs_only": [
                "map_pool_require_diverse_routes",
                "human_paper_path_len_ratio_cap",
                "max_episode_steps",
            ],
            "no_post_filtering": True,
        },
        "probe_caps": [float(x) for x in probe_caps],
        "linear_fit": {"slope": float(a), "intercept": float(b), "cap_star": float(cap_star)},
        "final_params": {
            "map_pool_require_diverse_routes": bool(cfg_final["env"].get("map_pool_require_diverse_routes", True)),
            "human_paper_path_len_ratio_cap": float(cfg_final["env"].get("human_paper_path_len_ratio_cap", 1.65)),
            "max_episode_steps": int(cfg_final["env"].get("max_episode_steps", 0)),
            "control_step_m": float(cfg_final["env"].get("control_step_m", 0.05)),
        },
        "final_per_map_eval": summary_rows[-1],
        "full_shard_eval": full_eval,
        "files": {
            "summary_csv": str(summary_csv),
            "final_config": str(cfg_final_path),
            "final_map_bank": str(final_bank),
            "final_per_map_csv": str(final_dir / "per_map_metrics_final.csv"),
        },
    }

    with open(out_root / "final_report.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"final cap={cfg_final['env'].get('human_paper_path_len_ratio_cap')} max_episode_steps={cfg_final['env'].get('max_episode_steps')}")
    print(
        f"final per-map eMED: mean={ev1.mean:.4f} std={ev1.std:.4f} "
        f"p05/p95={ev1.p05:.4f}/{ev1.p95:.4f} <1.0={ev1.frac_lt_1p0:.3f} >1.6={ev1.frac_gt_1p6:.3f}"
    )
    if full_eval is not None:
        print(
            f"full-shard(seed256) eMED: {full_eval['avg_emed_paper_over_seeds']:.4f} ± {full_eval['std_emed_paper_over_seeds']:.4f}"
        )


if __name__ == "__main__":
    main()
