#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv


def _load_trace(path: Path) -> Dict[int, Dict[int, dict]]:
    out: Dict[int, Dict[int, dict]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            gid = int(r["global_idx"])
            didx = int(r["decision_idx"])
            rf = int(float(r.get("replan_flag", 0)))
            ch = r.get("chosen_h", "")
            cr = r.get("chosen_r", "")
            out.setdefault(gid, {})[didx] = {
                "oracle_a": rf,
                "oracle_h": float(ch) if str(ch).strip() != "" else np.nan,
                "oracle_r": float(cr) if str(cr).strip() != "" else np.nan,
                "oracle_improve": float(r.get("med_improve", 0.0)),
                "frame_start": int(float(r.get("frame_start", 0))),
            }
    return out


def _load_maps_by_global_idx(bank_dir: Path, global_indices: List[int]):
    meta_path = bank_dir / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    target = sorted(set(int(x) for x in global_indices))
    tset = set(target)
    out = {}
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in target if cursor <= g < (cursor + cnt)]
        if len(local) == 0:
            cursor += cnt
            continue
        sp = bank_dir / str(s.get("file"))
        with np.load(sp, allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                gi = int(cursor + li)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
                out[gi] = {
                    "map": np.asarray(maps[li], dtype=np.uint8).copy(),
                    "inflated_map": np.asarray(inflated[li], dtype=np.uint8).copy(),
                    "human_traj": tr.copy(),
                }
        cursor += cnt
    miss = sorted(list(tset - set(out.keys())))
    if miss:
        raise RuntimeError(f"missing global_idx in map bank, e.g. {miss[:8]} total={len(miss)}")
    return out


def _inject_and_reset(env: SharedEnv, sample: dict):
    env.use_disk_map_bank = False
    env.map_pool = [
        {
            "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    env.reset()


def main():
    ap = argparse.ArgumentParser(description="Build offline oracle BC dataset from per_decision_trace.csv")
    ap.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    ap.add_argument("--map-bank", type=str, required=True)
    ap.add_argument("--oracle-trace", type=str, required=True)
    ap.add_argument("--output", type=str, required=True)
    ap.add_argument("--max-samples", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=20260503)
    ap.add_argument("--default-h", type=float, default=1.6)
    ap.add_argument("--default-r", type=float, default=0.9)
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    trace = _load_trace(Path(args.oracle_trace).resolve())
    gids = sorted(trace.keys())
    if len(gids) == 0:
        raise RuntimeError("oracle trace is empty")

    bank = _load_maps_by_global_idx(Path(args.map_bank).resolve(), gids)

    env_cfg = dict(cfg)
    env_cfg.setdefault("env", {})
    env_cfg["env"] = dict(env_cfg["env"])
    env_cfg["env"]["use_disk_map_bank"] = False
    env_cfg["env"]["map_pool_size"] = 0
    env_cfg["env"]["follow_human_traj_motion"] = True
    env_cfg["env"]["human_involvement_gate_enabled"] = False
    env_cfg["env"]["enforce_intention_constraint_on_first_segment"] = True
    env = SharedEnv(env_cfg)

    di = max(1, int(round(float(env.config.get("T_decision", 0.5)) / max(1e-6, float(env.config.get("delta_t", 0.1))))))

    state_maps = []
    state_vecs = []
    oracle_a = []
    oracle_h = []
    oracle_r = []
    oracle_improve = []
    meta_gid = []
    meta_didx = []
    meta_frame = []

    for gi in gids:
        sample = bank[int(gi)]
        _inject_and_reset(env, sample)
        rows = trace[int(gi)]
        max_d = max(rows.keys())
        done = False
        decision_idx = 0
        frame = 0
        while (not done) and (decision_idx <= max_d):
            if decision_idx in rows:
                sm, sv = env._get_state()
                rec = rows[decision_idx]
                oa = int(rec["oracle_a"])
                oh = float(rec["oracle_h"]) if (oa == 1 and np.isfinite(rec["oracle_h"])) else float(args.default_h)
                orr = float(rec["oracle_r"]) if (oa == 1 and np.isfinite(rec["oracle_r"])) else float(args.default_r)
                state_maps.append(np.asarray(sm, dtype=np.float32))
                state_vecs.append(np.asarray(sv, dtype=np.float32))
                oracle_a.append(float(oa))
                oracle_h.append(float(np.clip(oh, 0.5, 5.0)))
                oracle_r.append(float(np.clip(orr, 0.1, 3.5)))
                oracle_improve.append(float(rec["oracle_improve"]))
                meta_gid.append(int(gi))
                meta_didx.append(int(decision_idx))
                meta_frame.append(int(rec.get("frame_start", frame)))

            for _ in range(di):
                _, _, _, done, _ = env.step(
                    0,
                    float(args.default_h),
                    float(args.default_r),
                    return_state=False,
                    compute_full_info=False,
                )
                frame += 1
                if done:
                    break
            decision_idx += 1

    n = len(state_maps)
    if n <= 0:
        raise RuntimeError("no samples collected for oracle BC dataset")

    rng = np.random.default_rng(int(args.seed))
    if n > int(args.max_samples):
        idx = rng.choice(n, size=int(args.max_samples), replace=False)
        idx = np.sort(idx)
    else:
        idx = np.arange(n, dtype=np.int64)

    sm = np.asarray(state_maps, dtype=np.float32)[idx]
    sv = np.asarray(state_vecs, dtype=np.float32)[idx]
    oa = np.asarray(oracle_a, dtype=np.float32)[idx]
    oh = np.asarray(oracle_h, dtype=np.float32)[idx]
    orr = np.asarray(oracle_r, dtype=np.float32)[idx]
    oi = np.asarray(oracle_improve, dtype=np.float32)[idx]
    mg = np.asarray(meta_gid, dtype=np.int32)[idx]
    md = np.asarray(meta_didx, dtype=np.int32)[idx]
    mf = np.asarray(meta_frame, dtype=np.int32)[idx]

    outp = Path(args.output).resolve()
    outp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        outp,
        state_map=sm,
        state_vec=sv,
        oracle_a=oa,
        oracle_h=oh,
        oracle_r=orr,
        oracle_improve=oi,
        global_idx=mg,
        decision_idx=md,
        frame_start=mf,
    )

    print(f"[OK] oracle BC dataset saved: {outp}")
    print(f"samples={len(sm)} | maps={len(set(mg.tolist()))}")


if __name__ == "__main__":
    main()
