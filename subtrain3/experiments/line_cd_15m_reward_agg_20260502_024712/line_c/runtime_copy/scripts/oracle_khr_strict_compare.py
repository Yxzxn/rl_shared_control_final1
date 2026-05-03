#!/usr/bin/env python3
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from planner.intention_domain import get_intention_domain
from planner.replanning import replan_path


@dataclass
class MapSample:
    global_idx: int
    map_arr: np.ndarray
    inflated_arr: np.ndarray
    human_traj: np.ndarray
    map_sha1: str
    human_sha1: str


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


def _bootstrap_ci(vals: Sequence[float], n_boot: int = 1000, seed: int = 20260427) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float32)
    if len(arr) == 0:
        return 0.0, 0.0
    if len(arr) == 1:
        v = float(arr[0])
        return v, v
    rng = np.random.default_rng(int(seed))
    n = int(len(arr))
    means = np.zeros((int(n_boot),), dtype=np.float32)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(arr[idx]))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _small_sample_instability(vals: Sequence[float], sample_n: int = 8, runs: int = 2000, seed: int = 20260427) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float32)
    if len(arr) == 0:
        return {
            "small_sample_n": int(sample_n),
            "small_sample_runs": int(runs),
            "small_sample_mean_of_means": 0.0,
            "small_sample_std_of_means": 0.0,
            "small_sample_mean_of_stds": 0.0,
            "small_sample_std_of_stds": 0.0,
        }
    rng = np.random.default_rng(int(seed))
    n = int(len(arr))
    m = int(max(1, min(int(sample_n), n)))
    means = np.zeros((int(runs),), dtype=np.float32)
    stds = np.zeros((int(runs),), dtype=np.float32)
    for i in range(int(runs)):
        # Match legacy seed-style randomness: small random window/sample.
        idx = rng.integers(0, n, size=m)
        s = arr[idx]
        means[i] = float(np.mean(s))
        stds[i] = float(np.std(s, ddof=1)) if len(s) > 1 else 0.0
    return {
        "small_sample_n": int(m),
        "small_sample_runs": int(runs),
        "small_sample_mean_of_means": float(np.mean(means)),
        "small_sample_std_of_means": float(np.std(means, ddof=1)) if len(means) > 1 else 0.0,
        "small_sample_mean_of_stds": float(np.mean(stds)),
        "small_sample_std_of_stds": float(np.std(stds, ddof=1)) if len(stds) > 1 else 0.0,
    }


def _deterministic_indices(total: int, take: int) -> List[int]:
    if total <= 0:
        return []
    if take <= 0 or take >= total:
        return list(range(total))
    idx = np.linspace(0, total - 1, num=int(take), dtype=np.int64)
    return [int(x) for x in idx.tolist()]


def _load_samples(bank_dir: Path, take: int) -> List[MapSample]:
    meta_path = bank_dir / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    counts = [int(s.get("count", 0)) for s in shards]
    total = int(sum(counts))
    if total <= 0:
        return []
    global_pick = _deterministic_indices(total=total, take=int(take))
    pick_set = set(global_pick)

    samples: List[MapSample] = []
    cursor = 0
    for si, s in enumerate(shards):
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in global_pick if cursor <= g < (cursor + cnt)]
        if len(local) == 0:
            cursor += cnt
            continue
        shard_path = bank_dir / str(s.get("file"))
        with np.load(shard_path, allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
                m = np.asarray(maps[li], dtype=np.uint8)
                im = np.asarray(inflated[li], dtype=np.uint8)
                gi = int(cursor + li)
                samples.append(
                    MapSample(
                        global_idx=gi,
                        map_arr=m.copy(),
                        inflated_arr=im.copy(),
                        human_traj=tr.copy(),
                        map_sha1=_sha1_bytes(m),
                        human_sha1=_sha1_bytes(tr),
                    )
                )
        cursor += cnt

    # Keep deterministic order aligned with selected global indices.
    samples.sort(key=lambda x: x.global_idx)
    if len(samples) != len(pick_set):
        raise RuntimeError(f"sample load mismatch: requested={len(pick_set)} loaded={len(samples)}")
    return samples


def _make_env(base_cfg: dict) -> SharedEnv:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("env", {})
    env_cfg = cfg["env"]
    env_cfg["map_pool_size"] = 0
    env_cfg["use_disk_map_bank"] = False
    env_cfg["follow_human_traj_motion"] = True
    env_cfg["human_involvement_gate_enabled"] = False
    env_cfg["enforce_intention_constraint_on_first_segment"] = True
    env = SharedEnv(cfg)
    return env


def _inject_sample_and_reset(env: SharedEnv, sample: MapSample):
    env.use_disk_map_bank = False
    env.map_pool = [
        {
            "map": np.asarray(sample.map_arr, dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample.inflated_arr, dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample.human_traj, dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    env.reset()


def _smooth_plan_from_result(env: SharedEnv, result) -> Optional[np.ndarray]:
    if result is None:
        return None
    if isinstance(result, dict):
        new_path = result.get("path", None)
        path1 = result.get("path1", None)
        path2 = result.get("path2", None)
        subgoal = result.get("subgoal", None)
    else:
        new_path = result
        path1, path2, subgoal = None, None, None

    if new_path is None or len(new_path) <= 1:
        return None

    if (
        path1 is not None
        and path2 is not None
        and subgoal is not None
        and len(path1) > 1
        and len(path2) > 1
    ):
        sm = env._smooth_two_stage_robot_path(path1, path2, env.robot_pos, subgoal, env.goal_pos)
    else:
        sm = env._smooth_robot_path(new_path, env.robot_pos, env.goal_pos)
    if sm is None or len(sm) <= 1:
        return None
    return np.asarray(sm, dtype=np.float32)


def _plan_no_intention(env: SharedEnv, planner: str) -> Optional[np.ndarray]:
    res = replan_path(
        env.inflated_map,
        env.robot_pos.copy(),
        env.goal_pos.copy(),
        None,
        env.res,
        sample_count=int(getattr(env, "replan_sample_count", 24)),
        max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
        astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
        no_intention_planner=str(planner),
        return_segments=True,
    )
    return _smooth_plan_from_result(env, res)


def _plan_with_intention(env: SharedEnv, intention: dict) -> Optional[np.ndarray]:
    res = replan_path(
        env.inflated_map,
        env.robot_pos.copy(),
        env.goal_pos.copy(),
        intention,
        env.res,
        sample_count=int(getattr(env, "replan_sample_count", 24)),
        max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
        astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
        enforce_first_segment_inside=bool(getattr(env, "enforce_first_segment_inside", True)),
        return_segments=True,
    )
    return _smooth_plan_from_result(env, res)


def _history_from_human(env: SharedEnv) -> Optional[np.ndarray]:
    htraj = np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    if len(htraj) < 2:
        return None
    pos = np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32)
    kh = int(np.argmin(np.linalg.norm(htraj - pos[None, :], axis=1)))
    hh = int(max(2, int(getattr(env, "H_h", 20))))
    st = max(0, kh - hh + 1)
    hist = htraj[st : kh + 1]
    if len(hist) < 2:
        return None
    return np.asarray(hist, dtype=np.float32)


def _decision_interval(env: SharedEnv) -> int:
    t_dec = float(env.config.get("T_decision", 0.5))
    dt = float(env.config.get("delta_t", 0.1))
    return max(1, int(round(t_dec / max(1e-6, dt))))


def _run_baseline_episode(
    env: SharedEnv,
    default_h: float,
    default_r: float,
    planner: str,
    max_frames: Optional[int],
) -> Dict[str, float]:
    frame = 0
    decision = 0
    done = False
    di = _decision_interval(env)
    meds: List[float] = []
    replans = 0
    replans_ok = 0

    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
        meds.append(float(pre))

        replans += 1
        p = _plan_no_intention(env, planner)
        if p is None and str(planner).lower() != "astar":
            p = _plan_no_intention(env, "astar")
        if p is not None and len(p) > 1:
            env.robot_path = p
            replans_ok += 1

        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(0, float(default_h), float(default_r), return_state=False, compute_full_info=False)
            frame += 1
            if done:
                break
        decision += 1

    arr = np.asarray(meds, dtype=np.float32)
    return {
        "mean": float(np.mean(arr)) if len(arr) > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "decisions": int(decision),
        "frames": int(frame),
        "replans": int(replans),
        "replans_ok": int(replans_ok),
        "replan_ok_rate": float(replans_ok / max(1, replans)),
    }


def _run_oracle_khr_episode(
    env: SharedEnv,
    default_h: float,
    default_r: float,
    h_grid: Sequence[float],
    angle_grid_deg: Sequence[float],
    decision_stride: int,
    max_frames: Optional[int],
) -> Dict[str, float]:
    frame = 0
    decision = 0
    done = False
    di = _decision_interval(env)
    meds: List[float] = []

    total_candidates = 0
    valid_candidates = 0
    choose_keep = 0
    choose_replan = 0

    best_hs: List[float] = []
    best_angs: List[float] = []
    episode_global_min = float("inf")

    stride = max(1, int(decision_stride))

    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
        meds.append(float(pre))

        chosen_path = None
        chosen_h = None
        chosen_ang = None
        best_score = float(pre)

        if (decision % stride) == 0:
            hist = _history_from_human(env)
            if hist is not None and len(hist) >= 2:
                for h in h_grid:
                    hh = float(max(0.5, min(5.0, h)))
                    for ang in angle_grid_deg:
                        angf = float(ang)
                        r = float(hh * math.tan(math.radians(0.5 * angf)))
                        r = float(max(0.1, min(3.5, r)))
                        total_candidates += 1
                        intention = get_intention_domain(hist, hh, r)
                        if intention is None:
                            continue
                        p = _plan_with_intention(env, intention)
                        if p is None or len(p) <= 1:
                            continue
                        valid_candidates += 1
                        sc = _paper_med_local(p, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
                        if float(sc) < float(best_score):
                            best_score = float(sc)
                            chosen_path = p
                            chosen_h = float(hh)
                            chosen_ang = float(angf)

        if chosen_path is not None and len(chosen_path) > 1:
            env.robot_path = chosen_path
            choose_replan += 1
            best_hs.append(float(chosen_h))
            best_angs.append(float(chosen_ang))
        else:
            choose_keep += 1

        episode_global_min = min(float(episode_global_min), float(best_score))

        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(0, float(default_h), float(default_r), return_state=False, compute_full_info=False)
            frame += 1
            if done:
                break
        decision += 1

    arr = np.asarray(meds, dtype=np.float32)
    return {
        "mean": float(np.mean(arr)) if len(arr) > 0 else 0.0,
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "decisions": int(decision),
        "frames": int(frame),
        "oracle_A_episode_min": float(episode_global_min) if np.isfinite(episode_global_min) else 0.0,
        "oracle_candidate_total": int(total_candidates),
        "oracle_candidate_valid": int(valid_candidates),
        "oracle_candidate_valid_rate": float(valid_candidates / max(1, total_candidates)),
        "oracle_choose_keep": int(choose_keep),
        "oracle_choose_replan": int(choose_replan),
        "oracle_choose_replan_rate": float(choose_replan / max(1, (choose_keep + choose_replan))),
        "oracle_best_h_mean": float(np.mean(np.asarray(best_hs, dtype=np.float32))) if len(best_hs) > 0 else 0.0,
        "oracle_best_angle_mean": float(np.mean(np.asarray(best_angs, dtype=np.float32))) if len(best_angs) > 0 else 0.0,
    }


def _evaluate_bank(
    base_cfg: dict,
    bank_name: str,
    bank_dir: Path,
    baseline_take: int,
    oracle_take: int,
    baseline_planner: str,
    default_h: float,
    default_r: float,
    h_grid: Sequence[float],
    angle_grid: Sequence[float],
    decision_stride: int,
    max_frames: Optional[int],
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    baseline_samples = _load_samples(bank_dir=bank_dir, take=int(baseline_take))
    # Oracle maps must be a strict subset of the baseline-evaluated maps to keep
    # comparison aligned and avoid index-set drift.
    if len(baseline_samples) <= 0:
        oracle_gset = set()
    else:
        local_pick = _deterministic_indices(total=len(baseline_samples), take=int(oracle_take))
        oracle_gset = {int(baseline_samples[i].global_idx) for i in local_pick}

    env = _make_env(base_cfg)

    rows: List[Dict[str, object]] = []
    baseline_vals: List[float] = []
    oracle_vals: List[float] = []
    oracle_min_vals: List[float] = []

    total_maps = int(len(baseline_samples))
    print(
        f"[{bank_name}] evaluating baseline_maps={total_maps}, oracle_maps={len(oracle_gset)} ...",
        flush=True,
    )
    for si, sample in enumerate(baseline_samples):
        _inject_sample_and_reset(env, sample)
        b = _run_baseline_episode(
            env=env,
            default_h=float(default_h),
            default_r=float(default_r),
            planner=str(baseline_planner),
            max_frames=max_frames,
        )

        row = {
            "bank_name": str(bank_name),
            "global_idx": int(sample.global_idx),
            "map_sha1": str(sample.map_sha1),
            "human_sha1": str(sample.human_sha1),
            "baseline_mean_emed_paper": float(b["mean"]),
            "baseline_std_emed_paper": float(b["std"]),
            "baseline_decisions": int(b["decisions"]),
            "baseline_replan_ok_rate": float(b["replan_ok_rate"]),
            "oracle_mean_emed_paper": "",
            "oracle_std_emed_paper": "",
            "oracle_A_episode_min": "",
            "oracle_gap": "",
            "oracle_candidate_valid_rate": "",
            "oracle_choose_replan_rate": "",
        }

        baseline_vals.append(float(b["mean"]))

        if int(sample.global_idx) in oracle_gset:
            _inject_sample_and_reset(env, sample)
            o = _run_oracle_khr_episode(
                env=env,
                default_h=float(default_h),
                default_r=float(default_r),
                h_grid=h_grid,
                angle_grid_deg=angle_grid,
                decision_stride=int(decision_stride),
                max_frames=max_frames,
            )
            row["oracle_mean_emed_paper"] = float(o["mean"])
            row["oracle_std_emed_paper"] = float(o["std"])
            row["oracle_A_episode_min"] = float(o["oracle_A_episode_min"])
            row["oracle_gap"] = float(float(b["mean"]) - float(o["mean"]))
            row["oracle_candidate_valid_rate"] = float(o["oracle_candidate_valid_rate"])
            row["oracle_choose_replan_rate"] = float(o["oracle_choose_replan_rate"])
            oracle_vals.append(float(o["mean"]))
            oracle_min_vals.append(float(o["oracle_A_episode_min"]))

        rows.append(row)
        if ((si + 1) % 8 == 0) or (si + 1 == total_maps):
            print(
                f"[{bank_name}] progress {si + 1}/{total_maps} | "
                f"baseline_mean_so_far={float(np.mean(np.asarray(baseline_vals, dtype=np.float32))):.4f}",
                flush=True,
            )

    b_mean = float(np.mean(np.asarray(baseline_vals, dtype=np.float32))) if baseline_vals else 0.0
    b_std = float(np.std(np.asarray(baseline_vals, dtype=np.float32), ddof=1)) if len(baseline_vals) > 1 else 0.0
    b_ci_l, b_ci_r = _bootstrap_ci(baseline_vals, n_boot=1200, seed=20260427)

    if oracle_vals:
        o_mean = float(np.mean(np.asarray(oracle_vals, dtype=np.float32)))
        o_std = float(np.std(np.asarray(oracle_vals, dtype=np.float32), ddof=1)) if len(oracle_vals) > 1 else 0.0
        o_ci_l, o_ci_r = _bootstrap_ci(oracle_vals, n_boot=1200, seed=20260428)
        gap_vals = [float(r["oracle_gap"]) for r in rows if r["oracle_gap"] != ""]
        g_mean = float(np.mean(np.asarray(gap_vals, dtype=np.float32))) if gap_vals else 0.0
        g_std = float(np.std(np.asarray(gap_vals, dtype=np.float32), ddof=1)) if len(gap_vals) > 1 else 0.0
        a_min_mean = float(np.mean(np.asarray(oracle_min_vals, dtype=np.float32))) if oracle_min_vals else 0.0
    else:
        o_mean = o_std = o_ci_l = o_ci_r = g_mean = g_std = a_min_mean = 0.0

    inst = _small_sample_instability(baseline_vals, sample_n=8, runs=2000, seed=20260429)

    summary = {
        "bank_name": str(bank_name),
        "bank_dir": str(bank_dir),
        "baseline_maps_evaluated": int(len(baseline_vals)),
        "oracle_maps_evaluated": int(len(oracle_vals)),
        "baseline_mean_emed_paper": float(b_mean),
        "baseline_std_emed_paper": float(b_std),
        "baseline_mean_95ci_l": float(b_ci_l),
        "baseline_mean_95ci_r": float(b_ci_r),
        "oracle_mean_emed_paper": float(o_mean),
        "oracle_std_emed_paper": float(o_std),
        "oracle_mean_95ci_l": float(o_ci_l),
        "oracle_mean_95ci_r": float(o_ci_r),
        "oracle_gap_baseline_minus_oracle": float(g_mean),
        "oracle_gap_std": float(g_std),
        "oracle_A_episode_min_mean": float(a_min_mean),
        "baseline_planner": str(baseline_planner),
        "h_grid": "|".join([f"{x:.3f}" for x in h_grid]),
        "angle_grid_deg": "|".join([f"{x:.1f}" for x in angle_grid]),
        "decision_stride": int(decision_stride),
        "max_frames": int(max_frames) if max_frames is not None else -1,
        "default_h": float(default_h),
        "default_r": float(default_r),
    }
    summary.update(inst)

    return rows, summary


def _parse_floats_csv(s: str) -> List[float]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Strict map-level baseline/oracle(k,h,r) compare across two map banks.")
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--bank-current", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    p.add_argument("--bank-current-name", type=str, default="current_mapbank20k")
    p.add_argument(
        "--bank-new",
        type=str,
        default=str(
            ROOT
            / "diagnostics"
            / "topology_by_traj_sampling_only_20260427_223752"
            / "final_cap269_diverse_on_128"
            / "map_bank"
        ),
    )
    p.add_argument("--bank-new-name", type=str, default="topology_cap269_mapbank128")
    p.add_argument("--baseline-maps-current", type=int, default=512)
    p.add_argument("--baseline-maps-new", type=int, default=128)
    p.add_argument("--oracle-maps-current", type=int, default=64)
    p.add_argument("--oracle-maps-new", type=int, default=64)
    p.add_argument("--baseline-planner", type=str, default="gvd_v5", choices=["gvd_v5", "astar"])
    p.add_argument("--h-grid", type=str, default="0.8,1.2,1.6,2.0,2.5,3.0")
    p.add_argument("--angle-grid", type=str, default="30,40,50,60,70,80")
    p.add_argument("--decision-stride", type=int, default=1)
    p.add_argument("--default-h", type=float, default=2.5)
    p.add_argument("--default-r", type=float, default=1.8)
    # <=0 means no truncation; default follows full episode to avoid metric drift.
    p.add_argument("--max-frames", type=int, default=-1)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"oracle_khr_strict_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    h_grid = _parse_floats_csv(args.h_grid)
    angle_grid = _parse_floats_csv(args.angle_grid)

    all_rows: List[Dict[str, object]] = []
    summaries: List[Dict[str, object]] = []

    banks = [
        (
            str(args.bank_current_name),
            Path(args.bank_current).resolve(),
            int(args.baseline_maps_current),
            int(args.oracle_maps_current),
        ),
        (
            str(args.bank_new_name),
            Path(args.bank_new).resolve(),
            int(args.baseline_maps_new),
            int(args.oracle_maps_new),
        ),
    ]

    for bank_name, bank_dir, b_take, o_take in banks:
        rows, summary = _evaluate_bank(
            base_cfg=base_cfg,
            bank_name=bank_name,
            bank_dir=bank_dir,
            baseline_take=int(b_take),
            oracle_take=int(o_take),
            baseline_planner=str(args.baseline_planner),
            default_h=float(args.default_h),
            default_r=float(args.default_r),
            h_grid=h_grid,
            angle_grid=angle_grid,
            decision_stride=int(args.decision_stride),
            max_frames=(None if int(args.max_frames) <= 0 else int(args.max_frames)),
        )
        all_rows.extend(rows)
        summaries.append(summary)
        print(
            f"[bank={bank_name}] baseline={summary['baseline_mean_emed_paper']:.6f}±{summary['baseline_std_emed_paper']:.6f} "
            f"(95%CI {summary['baseline_mean_95ci_l']:.6f}~{summary['baseline_mean_95ci_r']:.6f}) | "
            f"oracle={summary['oracle_mean_emed_paper']:.6f}±{summary['oracle_std_emed_paper']:.6f} | "
            f"gap={summary['oracle_gap_baseline_minus_oracle']:.6f}"
        )

    per_map_csv = out_dir / "per_map_results.csv"
    if all_rows:
        fields = sorted(all_rows[0].keys())
        with open(per_map_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)

    summary_csv = out_dir / "summary.csv"
    if summaries:
        fields = sorted(summaries[0].keys())
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(summaries)

    cmdline = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().isoformat(),
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(cmdline, f, ensure_ascii=False, indent=2)

    print("\n=== strict oracle compare done ===")
    print("output_dir:", out_dir)
    print("summary_csv:", summary_csv)
    print("per_map_csv:", per_map_csv)


if __name__ == "__main__":
    main()
