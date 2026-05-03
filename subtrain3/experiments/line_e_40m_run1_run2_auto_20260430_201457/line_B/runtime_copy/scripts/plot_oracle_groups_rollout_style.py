#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from planner.intention_domain import get_intention_domain
from scripts import model_policy_rollout_batch as rollout
from scripts import oracle_khr_strict_compare as ok


def _parse_float_csv(s: str) -> List[float]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if x:
            out.append(float(x))
    return out


def _load_sample_by_global_idx(bank_dir: Path, global_idx: int) -> ok.MapSample:
    meta_path = bank_dir / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        if cursor <= int(global_idx) < (cursor + cnt):
            li = int(global_idx - cursor)
            shard_path = bank_dir / str(s.get("file"))
            with np.load(shard_path, allow_pickle=False) as d:
                maps = np.asarray(d["maps"], dtype=np.uint8)
                inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
                traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
                traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
                traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
                m = np.asarray(maps[li], dtype=np.uint8)
                im = np.asarray(inflated[li], dtype=np.uint8)
            return ok.MapSample(
                global_idx=int(global_idx),
                map_arr=m.copy(),
                inflated_arr=im.copy(),
                human_traj=tr.copy(),
                map_sha1=ok._sha1_bytes(m),
                human_sha1=ok._sha1_bytes(tr),
            )
        cursor += cnt
    raise IndexError(f"global_idx={global_idx} not found in {bank_dir}")


def _collect_valid_oracle_indices(
    per_map_csvs: List[Path],
) -> Dict[str, List[int]]:
    by_bank: Dict[str, Dict[int, float]] = {}
    for p in per_map_csvs:
        if (not p.exists()) or p.stat().st_size <= 0:
            continue
        with open(p, "r", encoding="utf-8", newline="") as f:
            rd = csv.DictReader(f)
            for r in rd:
                v = str(r.get("oracle_mean_emed_paper", "")).strip()
                if not v:
                    continue
                bank = str(r["bank_name"])
                g = int(r["global_idx"])
                vv = float(v)
                by_bank.setdefault(bank, {})
                # Keep the smallest value if duplicate (more optimistic oracle selection).
                old = by_bank[bank].get(g, None)
                if old is None or vv < old:
                    by_bank[bank][g] = vv
    out: Dict[str, List[int]] = {}
    for bank, m in by_bank.items():
        out[bank] = sorted(m.keys())
    return out


def _run_oracle_visual_episode(
    env,
    default_h: float,
    default_r: float,
    h_grid: List[float],
    angle_grid_deg: List[float],
    decision_stride: int,
    max_frames: Optional[int],
    out_dir: Path,
) -> Dict[str, object]:
    # reset from pre-injected map
    env.reset()
    di = ok._decision_interval(env)
    stride = max(1, int(decision_stride))

    robot_traj = [env.robot_pos.copy()]
    human_ref = np.asarray(env.human_traj, dtype=np.float32).copy()

    frames: List[int] = []
    rewards: List[float] = []
    meds: List[float] = []
    aligns: List[float] = []
    r_tasks: List[float] = []
    r_regs: List[float] = []
    trigs: List[int] = []
    invalids: List[int] = []
    angles: List[float] = []
    human_involved: List[int] = []
    h_dec: List[float] = []
    r_dec: List[float] = []
    dec_frames: List[int] = []
    replan_points: List[np.ndarray] = []
    invalid_points: List[np.ndarray] = []
    replan_paths: List[np.ndarray] = []
    candidate_paths: List[np.ndarray] = []
    cones: List[Dict[str, np.ndarray]] = []

    frame = 0
    decision = 0
    done = False
    maxf = None if max_frames is None or int(max_frames) <= 0 else int(max_frames)

    while (not done) and (maxf is None or frame < maxf):
        pre_pos = env.robot_pos.copy()
        pre_hist = np.asarray(getattr(env, "intervention_buffer", []), dtype=np.float32)
        if len(pre_hist) >= 2:
            hist_tangent = pre_hist[-1] - pre_hist[-2]
            nrm = float(np.linalg.norm(hist_tangent))
            hist_tangent = (hist_tangent / nrm).astype(np.float32) if nrm > 1e-6 else np.zeros((2,), dtype=np.float32)
        else:
            hist_tangent = np.zeros((2,), dtype=np.float32)

        chosen_path = None
        chosen_h = float(default_h)
        chosen_r = float(default_r)
        chosen_ang = float(np.degrees(2.0 * np.arctan2(float(default_r), max(float(default_h), 1e-6))))
        chosen_intention = None
        best_score = ok._paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))

        dec_frames.append(int(frame))
        if (decision % stride) == 0:
            hist = ok._history_from_human(env)
            if hist is not None and len(hist) >= 2:
                for h in h_grid:
                    hh = float(max(0.5, min(5.0, h)))
                    for ang in angle_grid_deg:
                        rr = float(hh * np.tan(np.deg2rad(0.5 * float(ang))))
                        rr = float(max(0.1, min(3.5, rr)))
                        intention = get_intention_domain(hist, hh, rr)
                        if intention is None:
                            continue
                        p = ok._plan_with_intention(env, intention)
                        if p is None or len(p) <= 1:
                            continue
                        sc = ok._paper_med_local(p, env.human_traj, env.robot_pos, int(getattr(env, "H_r", 100)))
                        if float(sc) < float(best_score):
                            best_score = float(sc)
                            chosen_path = np.asarray(p, dtype=np.float32).copy()
                            chosen_h = float(hh)
                            chosen_r = float(rr)
                            chosen_ang = float(ang)
                            chosen_intention = {
                                "apex": np.asarray(intention["apex"], dtype=np.float32),
                                "u": np.asarray(intention["u"], dtype=np.float32),
                                "v": np.asarray(intention["v"], dtype=np.float32),
                            }

        h_dec.append(float(chosen_h))
        r_dec.append(float(chosen_r))

        trig_this_dec = 0
        if chosen_path is not None and len(chosen_path) > 1:
            env.robot_path = chosen_path
            replan_points.append(pre_pos.copy())
            replan_paths.append(chosen_path.copy())
            trig_this_dec = 1
            if chosen_intention is not None:
                cones.append(
                    {
                        "frame": int(frame),
                        "apex": np.asarray(chosen_intention["apex"], dtype=np.float32),
                        "u": np.asarray(chosen_intention["u"], dtype=np.float32),
                        "v": np.asarray(chosen_intention["v"], dtype=np.float32),
                        "h": float(chosen_h),
                        "r": float(chosen_r),
                        "tangent": hist_tangent.copy(),
                        "valid": 1,
                        "selected": 1,
                    }
                )

        for inner_t in range(di):
            if maxf is not None and frame >= maxf:
                break
            _, _, rew, done, info = env.step(0, float(default_h), float(default_r), return_state=False, compute_full_info=False)
            rp = env.robot_pos.copy()
            robot_traj.append(rp)
            align = rollout._nearest_traj_dist(rp, human_ref)

            frames.append(int(frame))
            rewards.append(float(rew))
            meds.append(float(info.get("MED", 0.0)))
            aligns.append(float(align))
            r_tasks.append(float(info.get("r_task", 0.0)))
            r_regs.append(float(info.get("r_reg", 0.0)))
            trigs.append(int(trig_this_dec if inner_t == 0 else 0))
            invalids.append(0)
            angles.append(float(chosen_ang))
            human_involved.append(int(info.get("human_involved", 1)))
            frame += 1
            if done:
                break
        decision += 1

    robot_arr = np.asarray(robot_traj, dtype=np.float32)
    frame_arr = np.asarray(frames, dtype=np.int32)
    reward_arr = np.asarray(rewards, dtype=np.float32)
    med_arr = np.asarray(meds, dtype=np.float32)
    align_arr = np.asarray(aligns, dtype=np.float32)
    r_task_arr = np.asarray(r_tasks, dtype=np.float32)
    r_reg_arr = np.asarray(r_regs, dtype=np.float32)
    trig_arr = np.asarray(trigs, dtype=np.int32)
    inv_arr = np.asarray(invalids, dtype=np.int32)
    angle_arr = np.asarray(angles, dtype=np.float32)
    human_involved_arr = np.asarray(human_involved, dtype=np.int32)
    h_dec_arr = np.asarray(h_dec, dtype=np.float32)
    r_dec_arr = np.asarray(r_dec, dtype=np.float32)
    dec_frames_arr = np.asarray(dec_frames, dtype=np.int32)
    replan_arr = np.asarray(replan_points, dtype=np.float32) if len(replan_points) else np.zeros((0, 2), dtype=np.float32)
    invalid_arr = np.asarray(invalid_points, dtype=np.float32) if len(invalid_points) else np.zeros((0, 2), dtype=np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    report_png = str((out_dir / "report.png").resolve())
    rollout._plot_report(
        report_png,
        env,
        robot_arr,
        human_ref,
        frame_arr,
        reward_arr,
        med_arr,
        align_arr,
        r_task_arr,
        r_reg_arr,
        trig_arr,
        angle_arr,
        h_dec_arr,
        r_dec_arr,
        dec_frames_arr,
        human_involved_arr,
        replan_arr,
        invalid_arr,
        replan_paths,
        candidate_paths,
        cones,
    )

    np.savez_compressed(
        str((out_dir / "arrays.npz").resolve()),
        map=env.map.astype(np.uint8),
        inflated_map=env.inflated_map.astype(np.uint8),
        human_traj=human_ref,
        robot_traj=robot_arr,
        frame_idx=frame_arr,
        med=med_arr,
        reward=reward_arr,
        trigger=trig_arr,
        replan_points=replan_arr,
    )

    return {
        "frames": int(len(frame_arr)),
        "mean_med": float(np.mean(med_arr)) if len(med_arr) > 0 else 0.0,
        "std_med": float(np.std(med_arr, ddof=1)) if len(med_arr) > 1 else 0.0,
        "mean_reward": float(np.mean(reward_arr)) if len(reward_arr) > 0 else 0.0,
        "trigger_rate": float(np.mean(trig_arr)) if len(trig_arr) > 0 else 0.0,
        "n_replans": int(len(replan_paths)),
        "report_png": report_png,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Plot oracle compare groups in rollout-style figures.")
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--oracle-csv",
        type=str,
        nargs="+",
        default=[
            str(ROOT / "diagnostics" / "oracle_khr_strict_compare_cap269_vs_current_64x16_20260428" / "per_map_results.csv"),
            str(ROOT / "diagnostics" / "oracle_khr_strict_compare_cap269_vs_current_96x24_20260428" / "per_map_results.csv"),
        ],
    )
    p.add_argument("--bank-current-name", type=str, default="current_mapbank20k")
    p.add_argument("--bank-current", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    p.add_argument("--bank-new-name", type=str, default="cap269_diverse_routes_true")
    p.add_argument(
        "--bank-new",
        type=str,
        default=str(ROOT / "diagnostics" / "topology_by_traj_sampling_only_20260427_223752" / "final_cap269_diverse_on_128" / "map_bank"),
    )
    p.add_argument("--n-per-group", type=int, default=4)
    p.add_argument("--h-grid", type=str, default="0.8,1.2,1.6,2.0,2.5,3.0")
    p.add_argument("--angle-grid", type=str, default="30,40,50,60,70,80")
    p.add_argument("--decision-stride", type=int, default=1)
    p.add_argument("--default-h", type=float, default=2.5)
    p.add_argument("--default-r", type=float, default=1.8)
    p.add_argument("--max-frames", type=int, default=-1)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "oracle_groups_rollout_style_20260428"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    h_grid = _parse_float_csv(args.h_grid)
    ang_grid = _parse_float_csv(args.angle_grid)
    valid = _collect_valid_oracle_indices([Path(x).resolve() for x in args.oracle_csv])

    bank_map = {
        str(args.bank_current_name): Path(args.bank_current).resolve(),
        str(args.bank_new_name): Path(args.bank_new).resolve(),
    }

    rows: List[Dict[str, object]] = []
    for bank_name, bank_dir in bank_map.items():
        idx_all = valid.get(bank_name, [])
        idx_pick = idx_all[: max(0, int(args.n_per_group))]
        print(f"[{bank_name}] valid_oracle_maps={len(idx_all)} selected={idx_pick}", flush=True)
        for gidx in idx_pick:
            env = ok._make_env(copy.deepcopy(base_cfg))
            sample = _load_sample_by_global_idx(bank_dir, int(gidx))
            ok._inject_sample_and_reset(env, sample)
            out_dir = out_root / bank_name / f"map_{int(gidx)}"
            st = _run_oracle_visual_episode(
                env=env,
                default_h=float(args.default_h),
                default_r=float(args.default_r),
                h_grid=h_grid,
                angle_grid_deg=ang_grid,
                decision_stride=int(args.decision_stride),
                max_frames=(None if int(args.max_frames) <= 0 else int(args.max_frames)),
                out_dir=out_dir,
            )
            row = {
                "bank_name": str(bank_name),
                "global_idx": int(gidx),
                "map_sha1": str(sample.map_sha1),
                "human_sha1": str(sample.human_sha1),
                **st,
            }
            rows.append(row)
            print(
                f"[{bank_name} map={gidx}] med={float(st['mean_med']):.6f} "
                f"trig={float(st['trigger_rate']):.6f} replans={int(st['n_replans'])}",
                flush=True,
            )

    if rows:
        summary_csv = out_root / "summary.csv"
        with open(summary_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("summary:", str(summary_csv))
    else:
        print("No rows produced. Check oracle per-map csv and bank names.")


if __name__ == "__main__":
    main()

