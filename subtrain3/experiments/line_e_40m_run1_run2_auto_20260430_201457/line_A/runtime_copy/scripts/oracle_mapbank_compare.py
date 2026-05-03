#!/usr/bin/env python3
import argparse
import copy
import csv
import hashlib
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from planner.replanning import replan_path


def _set_seed(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))


def _sha1_bytes(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    return hashlib.sha1(a.tobytes()).hexdigest()


def _paper_med_local(robot_path: np.ndarray, human_path: np.ndarray, robot_pos: np.ndarray, horizon: int) -> float:
    rp = np.asarray(robot_path, dtype=np.float32)
    hp = np.asarray(human_path, dtype=np.float32)
    pos = np.asarray(robot_pos, dtype=np.float32)
    if len(rp) == 0 or len(hp) == 0 or int(horizon) <= 0:
        return 0.0
    k_r = int(np.argmin(np.linalg.norm(rp - pos[None, :], axis=1)))
    k_h = int(np.argmin(np.linalg.norm(hp - pos[None, :], axis=1)))
    idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + int(horizon)), 0, len(rp) - 1)
    idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + int(horizon)), 0, len(hp) - 1)
    pr = rp[idx_r]
    ph = hp[idx_h]
    d = np.linalg.norm(pr - ph, axis=1)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    return float(np.mean(d))


def _make_cfg(base_cfg: dict, map_bank_dir: str) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("env", {})
    env = cfg["env"]
    env["map_pool_size"] = 0
    env["use_disk_map_bank"] = True
    env["disk_map_bank_dir"] = str(map_bank_dir)
    env["follow_human_traj_motion"] = True
    # Oracle/baseline eval should not be gated by intervention state.
    env["human_involvement_gate_enabled"] = False
    return cfg


def _plan_once(env: SharedEnv, planner_name: str) -> Optional[np.ndarray]:
    new_plan = replan_path(
        env.inflated_map,
        env.robot_pos.copy(),
        env.goal_pos.copy(),
        None,
        env.res,
        sample_count=int(getattr(env, "replan_sample_count", 24)),
        max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
        astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
        no_intention_planner=str(planner_name),
    )
    if new_plan is None or len(new_plan) <= 1:
        return None
    sm = env._smooth_robot_path(new_plan, env.robot_pos.copy(), env.goal_pos.copy())
    if sm is None or len(sm) <= 1:
        return None
    return np.asarray(sm, dtype=np.float32)


def _run_once(
    seed: int,
    cfg: dict,
    mode: str,
    baseline_planner: str,
    planner_candidates: List[str],
    max_frames: Optional[int],
    h: float,
    r: float,
) -> Dict[str, object]:
    _set_seed(seed)
    env = SharedEnv(cfg)
    env.reset()

    map_sha = _sha1_bytes(np.asarray(env.map, dtype=np.uint8))
    human_sha = _sha1_bytes(np.asarray(env.human_traj, dtype=np.float32))

    decision_interval = max(
        1,
        int(
            round(
                float(env.config.get("T_decision", 0.5))
                / max(float(env.config.get("delta_t", 0.1)), 1e-6)
            )
        ),
    )

    meds_decision = []
    done = False
    frame = 0
    decision = 0

    pick_counts = {"keep": 0}
    for p in planner_candidates:
        pick_counts[str(p)] = 0
    pick_counts["none"] = 0

    while (not done) and (max_frames is None or frame < int(max_frames)):
        # Paper-style decision eMED: evaluate at decision boundary (before executing current decision action)
        pre = _paper_med_local(
            np.asarray(getattr(env, "robot_path", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
            np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32),
            int(getattr(env, "H_r", 100)),
        )
        meds_decision.append(float(pre))

        if mode == "baseline":
            chosen = "none"
            best_path = _plan_once(env, baseline_planner)
            if best_path is not None and len(best_path) > 1:
                env.robot_path = best_path
                chosen = str(baseline_planner)
            elif str(baseline_planner) != "astar":
                # same fallback idea as baseline script
                fb = _plan_once(env, "astar")
                if fb is not None and len(fb) > 1:
                    env.robot_path = fb
                    chosen = "astar"
            pick_counts[chosen] = int(pick_counts.get(chosen, 0) + 1)

        elif mode == "oracle":
            # Keep current path is a valid candidate.
            best_score = float(pre)
            best_path = None
            chosen = "keep"

            for p in planner_candidates:
                cand = _plan_once(env, str(p))
                if cand is None or len(cand) <= 1:
                    continue
                score = _paper_med_local(
                    cand,
                    np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32),
                    np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32),
                    int(getattr(env, "H_r", 100)),
                )
                if float(score) < float(best_score):
                    best_score = float(score)
                    best_path = cand
                    chosen = str(p)

            if best_path is not None and len(best_path) > 1:
                env.robot_path = best_path
            pick_counts[chosen] = int(pick_counts.get(chosen, 0) + 1)
        else:
            raise ValueError(f"unknown mode: {mode}")

        for _ in range(decision_interval):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _info = env.step(0, float(h), float(r), return_state=False, compute_full_info=False)
            frame += 1
            if done:
                break

        decision += 1

    arr = np.asarray(meds_decision, dtype=np.float32)
    mean = float(np.mean(arr)) if len(arr) > 0 else 0.0
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    out = {
        "seed": int(seed),
        "mode": str(mode),
        "frames": int(frame),
        "decisions": int(decision),
        "mean_emed_paper": float(mean),
        "std_emed_paper": float(std),
        "map_sha1": str(map_sha),
        "human_sha1": str(human_sha),
    }
    for k, v in pick_counts.items():
        out[f"pick_{k}"] = int(v)
    return out


def _agg(rows: List[Dict[str, object]], key: str) -> Tuple[float, float]:
    vals = np.asarray([float(r[key]) for r in rows], dtype=np.float32)
    mu = float(np.mean(vals)) if len(vals) > 0 else 0.0
    sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mu, sd


def _evaluate_bank(
    base_cfg: dict,
    bank_name: str,
    bank_dir: str,
    seeds: List[int],
    baseline_planner: str,
    planner_candidates: List[str],
    max_frames: Optional[int],
    h: float,
    r: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    cfg = _make_cfg(base_cfg, bank_dir)

    baseline_rows = []
    oracle_rows = []
    map_match = []
    human_match = []

    for s in seeds:
        b = _run_once(
            seed=int(s),
            cfg=cfg,
            mode="baseline",
            baseline_planner=baseline_planner,
            planner_candidates=planner_candidates,
            max_frames=max_frames,
            h=h,
            r=r,
        )
        o = _run_once(
            seed=int(s),
            cfg=cfg,
            mode="oracle",
            baseline_planner=baseline_planner,
            planner_candidates=planner_candidates,
            max_frames=max_frames,
            h=h,
            r=r,
        )
        baseline_rows.append(b)
        oracle_rows.append(o)
        map_match.append(int(str(b["map_sha1"]) == str(o["map_sha1"])))
        human_match.append(int(str(b["human_sha1"]) == str(o["human_sha1"])))

    b_mu, b_sd = _agg(baseline_rows, "mean_emed_paper")
    o_mu, o_sd = _agg(oracle_rows, "mean_emed_paper")

    # decision-level planner pick rates in oracle mode
    total_decisions = float(sum(int(r.get("decisions", 0)) for r in oracle_rows))
    pick_rates = {}
    pick_keys = sorted([k for k in oracle_rows[0].keys() if str(k).startswith("pick_")]) if oracle_rows else []
    for pk in pick_keys:
        cnt = float(sum(int(r.get(pk, 0)) for r in oracle_rows))
        pick_rates[pk.replace("pick_", "oracle_pick_rate_")] = float(cnt / max(1.0, total_decisions))

    summary = {
        "bank_name": str(bank_name),
        "bank_dir": str(bank_dir),
        "n_seeds": int(len(seeds)),
        "map_hash_match_rate_baseline_vs_oracle": float(np.mean(np.asarray(map_match, dtype=np.float32))) if len(map_match) > 0 else 0.0,
        "human_hash_match_rate_baseline_vs_oracle": float(np.mean(np.asarray(human_match, dtype=np.float32))) if len(human_match) > 0 else 0.0,
        "baseline_mean_emed_paper": float(b_mu),
        "baseline_std_emed_paper": float(b_sd),
        "oracle_mean_emed_paper": float(o_mu),
        "oracle_std_emed_paper": float(o_sd),
        "oracle_gap_baseline_minus_oracle": float(b_mu - o_mu),
        "oracle_gain_pct": float((b_mu - o_mu) / max(1e-6, b_mu)),
        "baseline_planner": str(baseline_planner),
        "oracle_candidates": "|".join([str(x) for x in planner_candidates]),
    }
    summary.update(pick_rates)

    merged = []
    for b, o in zip(baseline_rows, oracle_rows):
        row = {
            "bank_name": str(bank_name),
            "seed": int(b["seed"]),
            "map_sha1_baseline": str(b["map_sha1"]),
            "map_sha1_oracle": str(o["map_sha1"]),
            "same_map": int(str(b["map_sha1"]) == str(o["map_sha1"])),
            "human_sha1_baseline": str(b["human_sha1"]),
            "human_sha1_oracle": str(o["human_sha1"]),
            "same_human": int(str(b["human_sha1"]) == str(o["human_sha1"])),
            "baseline_mean_emed_paper": float(b["mean_emed_paper"]),
            "oracle_mean_emed_paper": float(o["mean_emed_paper"]),
            "gap": float(float(b["mean_emed_paper"]) - float(o["mean_emed_paper"])),
            "baseline_decisions": int(b["decisions"]),
            "oracle_decisions": int(o["decisions"]),
        }
        for k in [kk for kk in o.keys() if str(kk).startswith("pick_")]:
            row[f"oracle_{k}"] = int(o[k])
        merged.append(row)

    return merged, summary


def parse_args():
    p = argparse.ArgumentParser(description="Oracle planner eval: compare map pools under same baseline/oracle protocol.")
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--map-bank-current", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    p.add_argument("--map-bank-current-name", type=str, default="current_pool")
    p.add_argument(
        "--map-bank-new",
        type=str,
        default=str(
            ROOT
            / "diagnostics"
            / "topology_by_traj_sampling_only_20260427_223752"
            / "final_cap269_diverse_on_128"
            / "map_bank"
        ),
    )
    p.add_argument("--map-bank-new-name", type=str, default="topology_cap269_pool")
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20260421, 20260422, 20260423, 20260424, 20260425, 20260426, 20260427, 20260428],
    )
    p.add_argument("--baseline-planner", type=str, default="gvd_v5", choices=["gvd_v5", "astar"])
    p.add_argument("--oracle-candidates", type=str, nargs="+", default=["gvd_v5", "astar"])
    p.add_argument("--h", type=float, default=2.5)
    p.add_argument("--r", type=float, default=1.8)
    p.add_argument("--max-frames", type=int, default=None)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"oracle_mapbank_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    all_seed_rows = []
    summaries = []

    for bank_name, bank_dir in [
        (str(args.map_bank_current_name), str(Path(args.map_bank_current).resolve())),
        (str(args.map_bank_new_name), str(Path(args.map_bank_new).resolve())),
    ]:
        seed_rows, summary = _evaluate_bank(
            base_cfg=base_cfg,
            bank_name=bank_name,
            bank_dir=bank_dir,
            seeds=[int(s) for s in args.seeds],
            baseline_planner=str(args.baseline_planner),
            planner_candidates=[str(x) for x in args.oracle_candidates],
            max_frames=args.max_frames,
            h=float(args.h),
            r=float(args.r),
        )
        all_seed_rows.extend(seed_rows)
        summaries.append(summary)
        print(
            f"[bank={bank_name}] baseline={summary['baseline_mean_emed_paper']:.6f}±{summary['baseline_std_emed_paper']:.6f} | "
            f"oracle={summary['oracle_mean_emed_paper']:.6f}±{summary['oracle_std_emed_paper']:.6f} | "
            f"gap={summary['oracle_gap_baseline_minus_oracle']:.6f}"
        )

    # save per-seed details
    seed_csv = out_dir / "oracle_seed_details.csv"
    if len(all_seed_rows) > 0:
        fields = sorted(all_seed_rows[0].keys())
        with open(seed_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_seed_rows)

    # save summary
    sum_csv = out_dir / "oracle_summary.csv"
    if len(summaries) > 0:
        fields = sorted(summaries[0].keys())
        with open(sum_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summaries)

    print("\n=== Oracle compare done ===")
    print("output_dir:", out_dir)
    print("summary_csv:", sum_csv)
    print("seed_csv:", seed_csv)


if __name__ == "__main__":
    main()
