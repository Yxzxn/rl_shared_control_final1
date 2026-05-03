#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
from typing import List, Tuple

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.paper_style_map_batch import _diverse_path_metrics


def _resample_polyline(traj: np.ndarray, n: int = 64) -> np.ndarray:
    tr = np.asarray(traj, dtype=np.float32)
    n = int(max(8, n))
    if len(tr) <= 0:
        return np.zeros((n, 2), dtype=np.float32)
    if len(tr) == 1:
        return np.repeat(tr[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(tr, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total <= 1e-9:
        return np.repeat(tr[:1], n, axis=0)
    t = np.linspace(0.0, total, n)
    out = np.zeros((n, 2), dtype=np.float32)
    j = 0
    for i, ti in enumerate(t):
        while j < len(s) - 2 and s[j + 1] < ti:
            j += 1
        s0, s1 = float(s[j]), float(s[j + 1])
        a, b = tr[j], tr[j + 1]
        if s1 - s0 <= 1e-9:
            out[i] = a
        else:
            w = (ti - s0) / (s1 - s0)
            out[i] = a * (1.0 - w) + b * w
    return out


def _traj_signature(traj: np.ndarray, round_m: float = 0.1, resample_n: int = 64) -> bytes:
    rr = _resample_polyline(np.asarray(traj, dtype=np.float32), n=int(max(8, resample_n)))
    q = np.round(rr / float(max(1e-4, round_m))).astype(np.int16)
    return q.tobytes()


def _traj_pairwise_rms(trajs: List[np.ndarray], max_pairs: int = 4000, resample_n: int = 64, seed: int = 42) -> dict:
    if len(trajs) <= 1:
        return {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0, "pairs": 0}
    arr = [_resample_polyline(t, n=resample_n) for t in trajs]
    pairs = []
    n = len(arr)
    for i in range(n):
        for j in range(i + 1, n):
            pairs.append((i, j))
    if len(pairs) > int(max(1, max_pairs)):
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(len(pairs), size=int(max_pairs), replace=False)
        pairs = [pairs[int(k)] for k in idx.tolist()]
    vals = []
    for i, j in pairs:
        d = arr[i] - arr[j]
        vals.append(float(np.sqrt(np.mean(np.sum(d * d, axis=1)))))
    if len(vals) <= 0:
        return {"mean": 0.0, "q10": 0.0, "q50": 0.0, "q90": 0.0, "pairs": 0}
    vv = np.asarray(vals, dtype=np.float32)
    return {
        "mean": float(np.mean(vv)),
        "q10": float(np.quantile(vv, 0.10)),
        "q50": float(np.quantile(vv, 0.50)),
        "q90": float(np.quantile(vv, 0.90)),
        "pairs": int(len(vv)),
    }


def _traj_bidir_ratio(trajs: List[np.ndarray], lat_eps: float = 0.15) -> float:
    start = np.asarray([-4.0, -4.0], dtype=np.float32)
    goal = np.asarray([4.0, 4.0], dtype=np.float32)
    diag = goal - start
    nrm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.asarray([-diag[1], diag[0]], dtype=np.float32) / nrm
    pos = 0
    neg = 0
    valid = 0
    for tr in trajs:
        t = np.asarray(tr, dtype=np.float32)
        if len(t) <= 0:
            continue
        mid = t[len(t) // 2]
        lat = float(np.dot(mid - start, perp))
        if lat > float(lat_eps):
            pos += 1
        elif lat < -float(lat_eps):
            neg += 1
        valid += 1
    if valid <= 0:
        return 0.0
    return float(min(pos, neg)) / float(valid)


def _iter_bank_samples(bank_dir: str, max_maps: int) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    meta_path = os.path.join(bank_dir, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    maps = []
    trajs = []
    left = int(max_maps)
    for s in shards:
        if left <= 0:
            break
        p = os.path.join(bank_dir, str(s["file"]))
        with np.load(p, allow_pickle=False) as d:
            imaps = np.asarray(d["inflated_maps"], dtype=np.uint8)
            concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            n = int(min(len(imaps), left))
            for i in range(n):
                off = int(offsets[i])
                ln = int(lengths[i])
                tr = concat[off : off + ln]
                maps.append(imaps[i].copy())
                trajs.append(np.asarray(tr, dtype=np.float32).copy())
            left -= n
    return maps, trajs


def parse_args():
    p = argparse.ArgumentParser(description="Verify trajectory diversity of current disk-map-bank training setup.")
    p.add_argument("--config", type=str, default=os.path.join(ROOT, "config.yaml"))
    p.add_argument("--max-maps", type=int, default=6000)
    p.add_argument("--route-sample", type=int, default=1200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=str, default=os.path.join(ROOT, "diagnostics", "current_traj_diversity_report.json"))
    p.add_argument("--sig-round-m", type=float, default=0.1)
    p.add_argument("--sig-resample-n", type=int, default=64)
    p.add_argument("--pairwise-max-pairs", type=int, default=4000)
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    env_cfg = cfg.get("env", {})
    bank_dir_raw = str(env_cfg.get("disk_map_bank_dir", "data/map_bank_20k"))
    bank_dir = bank_dir_raw if os.path.isabs(bank_dir_raw) else os.path.join(ROOT, bank_dir_raw)
    bank_dir = os.path.abspath(bank_dir)
    if not os.path.isdir(bank_dir):
        raise FileNotFoundError(f"disk map bank not found: {bank_dir}")

    maps, trajs = _iter_bank_samples(bank_dir=bank_dir, max_maps=int(max(1, args.max_maps)))
    if len(maps) <= 0:
        raise RuntimeError("no map samples loaded from disk bank")

    sigs = [_traj_signature(t, round_m=float(args.sig_round_m), resample_n=int(args.sig_resample_n)) for t in trajs]
    uniq = len(set(sigs))
    uniq_ratio = float(uniq) / float(len(sigs))
    dup_rate = 1.0 - uniq_ratio
    pairwise = _traj_pairwise_rms(
        trajs,
        max_pairs=int(args.pairwise_max_pairs),
        resample_n=int(args.sig_resample_n),
        seed=int(args.seed),
    )
    bidir_ratio = _traj_bidir_ratio(trajs, lat_eps=0.15)

    rng = np.random.default_rng(int(args.seed))
    ridx = np.arange(len(maps), dtype=np.int32)
    if len(ridx) > int(args.route_sample):
        ridx = rng.choice(ridx, size=int(args.route_sample), replace=False)
    start = np.asarray([-4.0, -4.0], dtype=np.float32)
    goal = np.asarray([4.0, 4.0], dtype=np.float32)
    res = float(env_cfg.get("resolution", 0.05))
    route2_3000 = []
    route2_15000 = []
    for i in ridx.tolist():
        im = np.asarray(maps[int(i)], dtype=np.uint8)
        pm_3000 = _diverse_path_metrics(im, start, goal, res, max_iter=3000)
        pm_15000 = _diverse_path_metrics(im, start, goal, res, max_iter=15000)
        route2_3000.append(float(int(pm_3000.get("path_count_est", 0)) >= 2))
        route2_15000.append(float(int(pm_15000.get("path_count_est", 0)) >= 2))

    # Practical pass criteria for "anti-early-maturity" from trajectory/topology side.
    # We require both geometric diversity and enough alternative-route coverage.
    pass_geom = (dup_rate <= 0.05) and (pairwise["mean"] >= 1.0) and (bidir_ratio >= 0.25)
    pass_topo = (float(np.mean(route2_15000)) >= 0.35)
    verdict = "pass" if (pass_geom and pass_topo) else "fail"

    out = {
        "bank_dir": bank_dir,
        "sampled_maps": int(len(maps)),
        "route_sampled_maps": int(len(ridx)),
        "traj_unique_count": int(uniq),
        "traj_unique_ratio": float(uniq_ratio),
        "traj_duplicate_rate": float(dup_rate),
        "traj_pairwise_rms": pairwise,
        "traj_bidir_ratio": float(bidir_ratio),
        "route_path2_ratio_maxiter3000": float(np.mean(route2_3000) if route2_3000 else 0.0),
        "route_path2_ratio_maxiter15000": float(np.mean(route2_15000) if route2_15000 else 0.0),
        "pass_geom": bool(pass_geom),
        "pass_topology": bool(pass_topo),
        "overall_verdict_for_anti_early_maturity": verdict,
        "criteria": {
            "dup_rate_leq": 0.05,
            "pairwise_rms_mean_geq_m": 1.0,
            "bidir_ratio_geq": 0.25,
            "route_path2_ratio_geq": 0.35,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"saved: {os.path.abspath(args.out_json)}")


if __name__ == "__main__":
    main()
