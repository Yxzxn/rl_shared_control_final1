#!/usr/bin/env python3
import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np


def _resample_polyline(path, step=0.05):
    p = np.asarray(path, dtype=np.float32)
    if len(p) < 2:
        return p
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate(([0.0], np.cumsum(d)))
    total = float(cum[-1])
    if total <= 1e-8:
        return np.asarray([p[0], p[-1]], dtype=np.float32)
    tgt = np.arange(0.0, total, max(step, 1e-4), dtype=np.float32)
    if len(tgt) == 0 or abs(float(tgt[-1]) - total) > 1e-6:
        tgt = np.concatenate((tgt, np.asarray([total], dtype=np.float32)))
    out = []
    j = 0
    for t in tgt:
        while j < len(cum) - 2 and cum[j + 1] < float(t):
            j += 1
        c0 = float(cum[j])
        c1 = float(cum[j + 1])
        if c1 <= c0 + 1e-9:
            out.append(p[j].copy())
            continue
        a = float((float(t) - c0) / (c1 - c0))
        out.append((1.0 - a) * p[j] + a * p[j + 1])
    return np.asarray(out, dtype=np.float32)


def _mean_nn_dist(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.inf
    da = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float(0.5 * (np.mean(np.min(da, axis=1)) + np.mean(np.min(da, axis=0))))


def _path_head_tail(path, head_ratio=0.20, tail_ratio=0.60):
    p = np.asarray(path, dtype=np.float32)
    n = len(p)
    if n < 4:
        return p, p
    h = int(np.clip(round(head_ratio * n), 2, n - 2))
    t = int(np.clip(round((1.0 - tail_ratio) * n), 1, n - 2))
    return p[:h], p[t:]


def _cluster_count(dist_mat, thresh):
    n = dist_mat.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if dist_mat[i, j] <= float(thresh):
                union(i, j)
    roots = {find(i) for i in range(n)}
    return len(roots)


def analyze_dir(rollout_dir, threshold):
    npz_paths = sorted(glob.glob(os.path.join(rollout_dir, "map_seed_*", "arrays.npz")))
    rows = []
    for npz in npz_paths:
        seed = os.path.basename(os.path.dirname(npz)).replace("map_seed_", "")
        data = np.load(npz, allow_pickle=True)
        stack = np.asarray(data["replan_path_stack"], dtype=np.float32)
        lens = np.asarray(data["replan_path_len"], dtype=np.int32)
        paths = []
        for i in range(len(lens)):
            ln = int(lens[i])
            if ln >= 6:
                p = stack[i, :ln]
                keep = int(np.clip(round(0.20 * ln), 1, ln - 2))
                tail = p[keep:]
                paths.append(_resample_polyline(tail, step=0.05))
        m = len(paths)
        if m < 2:
            rows.append(
                {
                    "seed": seed,
                    "num_replans": m,
                    "pair_count": 0,
                    "tail_dist_mean": np.nan,
                    "tail_dist_p50": np.nan,
                    "tail_dist_p80": np.nan,
                    "tail_cluster_count": m,
                    "front_diverged_tail_merged_ratio": np.nan,
                }
            )
            continue

        dist = np.zeros((m, m), dtype=np.float32)
        pair_vals = []
        diff_head_and_merged_tail = 0
        pair_total = 0
        for i in range(m):
            for j in range(i + 1, m):
                dij = _mean_nn_dist(paths[i], paths[j])
                dist[i, j] = dist[j, i] = float(dij)
                pair_vals.append(float(dij))

                h1, t1 = _path_head_tail(paths[i])
                h2, t2 = _path_head_tail(paths[j])
                d_head = _mean_nn_dist(h1, h2)
                d_tail = _mean_nn_dist(t1, t2)
                if d_head > 0.35 and d_tail < 0.20:
                    diff_head_and_merged_tail += 1
                pair_total += 1

        rows.append(
            {
                "seed": seed,
                "num_replans": m,
                "pair_count": len(pair_vals),
                "tail_dist_mean": float(np.mean(pair_vals)),
                "tail_dist_p50": float(np.percentile(pair_vals, 50)),
                "tail_dist_p80": float(np.percentile(pair_vals, 80)),
                "tail_cluster_count": int(_cluster_count(dist, threshold)),
                "front_diverged_tail_merged_ratio": float(diff_head_and_merged_tail / max(pair_total, 1)),
            }
        )

    agg = defaultdict(list)
    for r in rows:
        for k, v in r.items():
            if k in ("seed",):
                continue
            if isinstance(v, (int, float)) and not (isinstance(v, float) and np.isnan(v)):
                agg[k].append(float(v))
    summary = {"seed": "ALL_MEAN"}
    for k, vs in agg.items():
        summary[k] = float(np.mean(vs)) if len(vs) > 0 else np.nan
    rows.append(summary)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--cluster-thresh", type=float, default=0.22)
    args = ap.parse_args()

    rows = analyze_dir(args.rollout_dir, args.cluster_thresh)
    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys())
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"saved {args.output_csv}")


if __name__ == "__main__":
    main()

