#!/usr/bin/env python3
"""
Oracle isolation experiment:
- Keep old strict-compare oracle semantics (k/h/r scan, paper MED local metric).
- Use isolated + parallel evaluation style (no training-chain code mutation).
- Output per-decision discrete choice and continuous parameters.
"""

import argparse
import copy
import csv
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _set_seed(seed: int):
    np.random.seed(int(seed))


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
    for s in shards:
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
                gi = int(cursor + li)
                samples.append(
                    MapSample(
                        global_idx=gi,
                        map_arr=np.asarray(maps[li], dtype=np.uint8).copy(),
                        inflated_arr=np.asarray(inflated[li], dtype=np.uint8).copy(),
                        human_traj=tr.copy(),
                    )
                )
        cursor += cnt

    samples.sort(key=lambda x: x.global_idx)
    if len(samples) != len(pick_set):
        raise RuntimeError(f"sample load mismatch: requested={len(pick_set)} loaded={len(samples)}")
    return samples


def _parse_floats_csv(s: str) -> List[float]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def _make_env(base_cfg: dict) -> SharedEnv:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("env", {})
    env_cfg = cfg["env"]
    env_cfg["map_pool_size"] = 0
    env_cfg["use_disk_map_bank"] = False
    env_cfg["follow_human_traj_motion"] = True
    env_cfg["human_involvement_gate_enabled"] = False
    env_cfg["enforce_intention_constraint_on_first_segment"] = True
    return SharedEnv(cfg)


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


def _run_oracle_episode_with_trace(
    env: SharedEnv,
    sample: MapSample,
    default_h: float,
    default_r: float,
    h_grid: Sequence[float],
    angle_grid_deg: Sequence[float],
    decision_stride: int,
    max_frames: Optional[int],
    eps_improve: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    _inject_sample_and_reset(env, sample)

    frame = 0
    decision = 0
    done = False
    di = _decision_interval(env)
    stride = max(1, int(decision_stride))

    meds: List[float] = []
    choose_keep = 0
    choose_replan = 0
    total_candidates = 0
    valid_candidates = 0
    best_hs: List[float] = []
    best_rs: List[float] = []
    best_angs: List[float] = []
    trace_rows: List[Dict[str, object]] = []

    while (not done) and (max_frames is None or frame < int(max_frames)):
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
        meds.append(float(pre))
        frame_start = int(frame)

        chosen_path = None
        chosen_h = None
        chosen_r = None
        chosen_ang = None
        best_score = float(pre)

        cand_total_step = 0
        cand_valid_step = 0

        if (decision % stride) == 0:
            hist = _history_from_human(env)
            if hist is not None and len(hist) >= 2:
                for h in h_grid:
                    hh = float(max(0.5, min(5.0, h)))
                    for ang in angle_grid_deg:
                        angf = float(ang)
                        rr = float(hh * math.tan(math.radians(0.5 * angf)))
                        rr = float(max(0.1, min(3.5, rr)))
                        total_candidates += 1
                        cand_total_step += 1
                        intention = get_intention_domain(hist, hh, rr)
                        if intention is None:
                            continue
                        p = _plan_with_intention(env, intention)
                        if p is None or len(p) <= 1:
                            continue
                        valid_candidates += 1
                        cand_valid_step += 1
                        sc = _paper_med_local(p, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
                        if float(sc) < float(best_score):
                            best_score = float(sc)
                            chosen_path = p
                            chosen_h = float(hh)
                            chosen_r = float(rr)
                            chosen_ang = float(angf)

        replan_flag = 0
        improve = float(pre - best_score)
        if chosen_path is not None and len(chosen_path) > 1 and improve > float(eps_improve):
            env.robot_path = chosen_path
            choose_replan += 1
            replan_flag = 1
            best_hs.append(float(chosen_h))
            best_rs.append(float(chosen_r))
            best_angs.append(float(chosen_ang))
        else:
            choose_keep += 1

        trace_rows.append(
            {
                "global_idx": int(sample.global_idx),
                "decision_idx": int(decision),
                "frame_start": int(frame_start),
                "pre_med": float(pre),
                "best_med_after": float(best_score),
                "med_improve": float(improve),
                "replan_flag": int(replan_flag),
                "chosen_h": float(chosen_h) if chosen_h is not None else "",
                "chosen_r": float(chosen_r) if chosen_r is not None else "",
                "chosen_angle_deg": float(chosen_ang) if chosen_ang is not None else "",
                "cand_total_step": int(cand_total_step),
                "cand_valid_step": int(cand_valid_step),
            }
        )

        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(
                0,
                float(default_h),
                float(default_r),
                return_state=False,
                compute_full_info=False,
            )
            frame += 1
            if done:
                break

        decision += 1

    arr = np.asarray(meds, dtype=np.float32)
    episode_summary = {
        "global_idx": int(sample.global_idx),
        "decisions": int(decision),
        "frames": int(frame),
        "oracle_mean_emed_paper": float(np.mean(arr)) if len(arr) > 0 else 0.0,
        "oracle_std_emed_paper": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "oracle_choose_replan": int(choose_replan),
        "oracle_choose_keep": int(choose_keep),
        "oracle_choose_replan_rate": float(choose_replan / max(1, choose_replan + choose_keep)),
        "oracle_candidate_total": int(total_candidates),
        "oracle_candidate_valid": int(valid_candidates),
        "oracle_candidate_valid_rate": float(valid_candidates / max(1, total_candidates)),
        "best_h_mean_on_replan": float(np.mean(np.asarray(best_hs, dtype=np.float32))) if len(best_hs) > 0 else 0.0,
        "best_r_mean_on_replan": float(np.mean(np.asarray(best_rs, dtype=np.float32))) if len(best_rs) > 0 else 0.0,
        "best_angle_mean_on_replan": float(np.mean(np.asarray(best_angs, dtype=np.float32))) if len(best_angs) > 0 else 0.0,
    }
    return trace_rows, episode_summary


def _worker_eval_one(
    sample: MapSample,
    base_cfg: dict,
    default_h: float,
    default_r: float,
    h_grid: Sequence[float],
    angle_grid_deg: Sequence[float],
    decision_stride: int,
    max_frames: Optional[int],
    eps_improve: float,
    seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    _set_seed(int(seed) + int(sample.global_idx))
    env = _make_env(base_cfg)
    return _run_oracle_episode_with_trace(
        env=env,
        sample=sample,
        default_h=float(default_h),
        default_r=float(default_r),
        h_grid=h_grid,
        angle_grid_deg=angle_grid_deg,
        decision_stride=int(decision_stride),
        max_frames=max_frames,
        eps_improve=float(eps_improve),
    )


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def parse_args():
    p = argparse.ArgumentParser(
        description="Isolated oracle(k,h,r) trace experiment on latest map bank/replanner."
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--bank-dir", type=str, default="", help="empty => use config env.disk_map_bank_dir")
    p.add_argument("--bank-name", type=str, default="current_mapbank20k")
    p.add_argument("--baseline-maps", type=int, default=64, help="old-size reference: 64")
    p.add_argument("--oracle-maps", type=int, default=16, help="old-size reference: 16")
    p.add_argument("--h-grid", type=str, default="0.8,1.2,1.6,2.0,2.5,3.0")
    p.add_argument("--angle-grid", type=str, default="30,40,50,60,70,80")
    p.add_argument("--decision-stride", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=180, help="<=0 means full episode")
    p.add_argument("--default-h", type=float, default=2.5)
    p.add_argument("--default-r", type=float, default=1.8)
    p.add_argument("--eps-improve", type=float, default=0.0, help="only apply replan if improve > eps")
    p.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 2)))
    p.add_argument("--seed", type=int, default=20260503)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"oracle_best_khr_trace_isolated_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)

    if str(args.bank_dir).strip():
        bank_dir = Path(args.bank_dir).resolve()
    else:
        env_cfg = base_cfg.get("env", {})
        bank_dir_cfg = str(env_cfg.get("disk_map_bank_dir", "data/map_bank_20k"))
        p = Path(bank_dir_cfg)
        if not p.is_absolute():
            p = ROOT / p
        bank_dir = p.resolve()

    h_grid = _parse_floats_csv(args.h_grid)
    angle_grid = _parse_floats_csv(args.angle_grid)

    baseline_samples = _load_samples(bank_dir=bank_dir, take=int(args.baseline_maps))
    if len(baseline_samples) <= 0:
        raise RuntimeError(f"No samples loaded from bank_dir={bank_dir}")
    oracle_pick_local = _deterministic_indices(total=len(baseline_samples), take=int(args.oracle_maps))
    oracle_samples = [baseline_samples[i] for i in oracle_pick_local]

    print("=== oracle best khr isolated ===")
    print("config:", Path(args.config).resolve())
    print("bank_name:", args.bank_name)
    print("bank_dir:", bank_dir)
    print("baseline_maps:", len(baseline_samples))
    print("oracle_maps:", len(oracle_samples))
    print("workers:", int(args.workers))
    print("h_grid:", h_grid)
    print("angle_grid:", angle_grid)
    print("decision_stride:", int(args.decision_stride))
    print("max_frames:", "full" if int(args.max_frames) <= 0 else int(args.max_frames))
    print("output_dir:", out_dir)

    max_frames = None if int(args.max_frames) <= 0 else int(args.max_frames)

    results: List[Tuple[List[Dict[str, object]], Dict[str, object]]] = []
    if int(args.workers) <= 1:
        for si, sample in enumerate(oracle_samples):
            r = _worker_eval_one(
                sample=sample,
                base_cfg=base_cfg,
                default_h=float(args.default_h),
                default_r=float(args.default_r),
                h_grid=h_grid,
                angle_grid_deg=angle_grid,
                decision_stride=int(args.decision_stride),
                max_frames=max_frames,
                eps_improve=float(args.eps_improve),
                seed=int(args.seed),
            )
            results.append(r)
            print(f"progress {si + 1}/{len(oracle_samples)}", flush=True)
    else:
        max_workers = max(1, min(int(args.workers), len(oracle_samples)))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [
                ex.submit(
                    _worker_eval_one,
                    sample,
                    base_cfg,
                    float(args.default_h),
                    float(args.default_r),
                    h_grid,
                    angle_grid,
                    int(args.decision_stride),
                    max_frames,
                    float(args.eps_improve),
                    int(args.seed),
                )
                for sample in oracle_samples
            ]
            done_n = 0
            for fut in as_completed(futs):
                results.append(fut.result())
                done_n += 1
                if (done_n % 4 == 0) or (done_n == len(oracle_samples)):
                    print(f"progress {done_n}/{len(oracle_samples)}", flush=True)

    decision_rows: List[Dict[str, object]] = []
    episode_rows: List[Dict[str, object]] = []
    for drows, erow in results:
        decision_rows.extend(drows)
        episode_rows.append(erow)

    decision_rows.sort(key=lambda x: (int(x["global_idx"]), int(x["decision_idx"])))
    episode_rows.sort(key=lambda x: int(x["global_idx"]))

    total_dec = int(sum(int(r["decisions"]) for r in episode_rows))
    total_replan = int(sum(int(r["oracle_choose_replan"]) for r in episode_rows))
    total_keep = int(sum(int(r["oracle_choose_keep"]) for r in episode_rows))
    total_cand = int(sum(int(r["oracle_candidate_total"]) for r in episode_rows))
    total_valid = int(sum(int(r["oracle_candidate_valid"]) for r in episode_rows))

    replan_h = [float(r["chosen_h"]) for r in decision_rows if str(r["chosen_h"]) != "" and int(r["replan_flag"]) == 1]
    replan_r = [float(r["chosen_r"]) for r in decision_rows if str(r["chosen_r"]) != "" and int(r["replan_flag"]) == 1]
    replan_a = [float(r["chosen_angle_deg"]) for r in decision_rows if str(r["chosen_angle_deg"]) != "" and int(r["replan_flag"]) == 1]

    episode_means = np.asarray([float(r["oracle_mean_emed_paper"]) for r in episode_rows], dtype=np.float32)
    global_summary = {
        "bank_name": str(args.bank_name),
        "bank_dir": str(bank_dir),
        "baseline_maps_loaded": int(len(baseline_samples)),
        "oracle_maps_evaluated": int(len(oracle_samples)),
        "oracle_mean_emed_paper": float(np.mean(episode_means)) if len(episode_means) > 0 else 0.0,
        "oracle_std_emed_paper": float(np.std(episode_means, ddof=1)) if len(episode_means) > 1 else 0.0,
        "oracle_total_decisions": int(total_dec),
        "oracle_choose_replan": int(total_replan),
        "oracle_choose_keep": int(total_keep),
        "oracle_choose_replan_rate": float(total_replan / max(1, total_replan + total_keep)),
        "oracle_candidate_valid_rate": float(total_valid / max(1, total_cand)),
        "best_h_mean_on_replan": float(np.mean(np.asarray(replan_h, dtype=np.float32))) if len(replan_h) > 0 else 0.0,
        "best_r_mean_on_replan": float(np.mean(np.asarray(replan_r, dtype=np.float32))) if len(replan_r) > 0 else 0.0,
        "best_angle_mean_on_replan": float(np.mean(np.asarray(replan_a, dtype=np.float32))) if len(replan_a) > 0 else 0.0,
        "h_grid": "|".join(f"{x:.3f}" for x in h_grid),
        "angle_grid_deg": "|".join(f"{x:.1f}" for x in angle_grid),
        "decision_stride": int(args.decision_stride),
        "max_frames": int(args.max_frames),
        "default_h": float(args.default_h),
        "default_r": float(args.default_r),
        "eps_improve": float(args.eps_improve),
    }

    compare_rows = [
        {
            "对比项": "取样策略",
            "旧脚本_oracle_khr_strict_compare": "按global_idx等间距确定性取样",
            "新脚本_calibrate_replanner_oracle": "按seed随机子集",
            "本实验采用": "按旧脚本（等间距+oracle子集）",
        },
        {
            "对比项": "Oracle语义",
            "旧脚本_oracle_khr_strict_compare": "每个决策步扫描(k,h,r)候选，取MED最优",
            "新脚本_calibrate_replanner_oracle": "固定(h,r)+eps策略，校准重规划率",
            "本实验采用": "按旧脚本(k,h,r)扫描",
        },
        {
            "对比项": "并行执行",
            "旧脚本_oracle_khr_strict_compare": "单进程顺序",
            "新脚本_calibrate_replanner_oracle": "ProcessPool并行",
            "本实验采用": "按新脚本并行隔离执行",
        },
        {
            "对比项": "决策步明细输出",
            "旧脚本_oracle_khr_strict_compare": "仅per-map摘要",
            "新脚本_calibrate_replanner_oracle": "仅聚合指标",
            "本实验采用": "新增per_decision_trace.csv逐步记录",
        },
    ]

    _write_csv(out_dir / "oracle_script_compare.csv", compare_rows)
    _write_csv(out_dir / "per_decision_trace.csv", decision_rows)
    _write_csv(out_dir / "episode_aggregate.csv", episode_rows)
    _write_csv(out_dir / "global_summary.csv", [global_summary])

    if len(episode_rows) > 0:
        with open(out_dir / "last_episode_aggregate.json", "w", encoding="utf-8") as f:
            json.dump(episode_rows[-1], f, ensure_ascii=False, indent=2)

    manifest = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().isoformat(),
        "output_dir": str(out_dir),
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("\n=== done ===")
    print("global_summary:", out_dir / "global_summary.csv")
    print("per_decision_trace:", out_dir / "per_decision_trace.csv")
    print("episode_aggregate:", out_dir / "episode_aggregate.csv")
    print("script_compare:", out_dir / "oracle_script_compare.csv")
    print("last_episode_aggregate:", out_dir / "last_episode_aggregate.json")


if __name__ == "__main__":
    main()

