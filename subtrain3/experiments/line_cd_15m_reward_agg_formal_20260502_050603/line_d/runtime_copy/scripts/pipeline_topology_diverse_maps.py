import argparse
import copy
import csv
import datetime as dt
import json
import os
import random
import sys

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from planner.astar import astar_grid
from scripts.paper_style_map_batch import _diverse_path_metrics, _draw_panel_png


def _set_seed(seed):
    seed_i = int(seed)
    random.seed(seed_i)
    np.random.seed(seed_i)


def _resample_polyline(path, n=96):
    p = np.asarray(path, dtype=np.float32)
    n = int(max(8, n))
    if len(p) <= 0:
        return np.zeros((n, 2), dtype=np.float32)
    if len(p) == 1:
        return np.repeat(p[:1], n, axis=0)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(s[-1])
    if total <= 1e-9:
        return np.repeat(p[:1], n, axis=0)
    t = np.linspace(0.0, total, n)
    out = np.zeros((n, 2), dtype=np.float32)
    j = 0
    for i, ti in enumerate(t):
        while j < len(s) - 2 and s[j + 1] < ti:
            j += 1
        s0, s1 = float(s[j]), float(s[j + 1])
        a, b = p[j], p[j + 1]
        if s1 - s0 <= 1e-9:
            out[i] = a
        else:
            w = (ti - s0) / (s1 - s0)
            out[i] = a * (1.0 - w) + b * w
    return out


def _traj_rms(path_a, path_b, n=96):
    pa = _resample_polyline(path_a, n=n)
    pb = _resample_polyline(path_b, n=n)
    d = pa - pb
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def _map_iou(map_a, map_b):
    a = (np.asarray(map_a, dtype=np.uint8) > 0)
    b = (np.asarray(map_b, dtype=np.uint8) > 0)
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    if union <= 0:
        return 1.0
    return float(inter) / float(union)


def _candidate_routes(inflated_map, start, goal, res, max_iter):
    p0 = astar_grid(
        inflated_map,
        start,
        goal,
        res,
        inflate_obstacles=False,
        max_iter=int(max_iter),
    )
    diag = (np.asarray(goal, dtype=np.float32) - np.asarray(start, dtype=np.float32)).astype(np.float32)
    dnorm = float(np.linalg.norm(diag) + 1e-9)
    perp = np.array([-diag[1], diag[0]], dtype=np.float32) / dnorm
    center = 0.5 * (np.asarray(start, dtype=np.float32) + np.asarray(goal, dtype=np.float32))
    offset = 1.8
    half = 0.5 * float(inflated_map.shape[0] * res)
    low = -half + float(res)
    high = half - float(res)
    wps = [np.clip(center + offset * perp, low, high), np.clip(center - offset * perp, low, high)]
    routes = []
    for wp in wps:
        p_a = astar_grid(
            inflated_map,
            start,
            wp,
            res,
            inflate_obstacles=False,
            max_iter=int(max_iter),
        )
        if p_a is None or len(p_a) <= 1:
            continue
        p_b = astar_grid(
            inflated_map,
            wp,
            goal,
            res,
            inflate_obstacles=False,
            max_iter=int(max_iter),
        )
        if p_b is None or len(p_b) <= 1:
            continue
        routes.append(np.vstack((np.asarray(p_a), np.asarray(p_b)[1:])))
    return p0, routes, wps


def _draw_topology_png(env, map_img, human_traj, direct, routes, waypoints, pm, out_png, seed):
    fig, ax = plt.subplots(1, 1, figsize=(7, 7), constrained_layout=True)
    extent = [-env.half_map_size, env.half_map_size, -env.half_map_size, env.half_map_size]
    ax.imshow(map_img.T, origin="lower", extent=extent, cmap="gray_r")
    if direct is not None and len(direct) > 1:
        d = np.asarray(direct, dtype=np.float32)
        ax.plot(d[:, 0], d[:, 1], color="#1f77b4", lw=1.4, alpha=0.9, label="direct")
    colors = ["#d62728", "#2ca02c", "#ff7f0e"]
    for i, rt in enumerate(routes):
        rr = np.asarray(rt, dtype=np.float32)
        if len(rr) > 1:
            ax.plot(
                rr[:, 0],
                rr[:, 1],
                color=colors[i % len(colors)],
                lw=1.8,
                alpha=0.9,
                label=f"alt_{i+1}",
            )
    for i, wp in enumerate(waypoints):
        w = np.asarray(wp, dtype=np.float32).reshape(-1)[:2]
        ax.scatter([w[0]], [w[1]], c="yellow", s=42, edgecolors="black", linewidths=0.3, marker="x")
        ax.text(float(w[0]) + 0.08, float(w[1]) + 0.08, f"wp{i+1}", fontsize=8, color="black")
    ht = np.asarray(human_traj, dtype=np.float32)
    if len(ht) > 1:
        ax.plot(ht[:, 0], ht[:, 1], color="#9467bd", lw=1.4, ls="--", alpha=0.85, label="human_traj")
    s = np.asarray(env.start_pos_template, dtype=np.float32)
    g = np.asarray(env.goal_pos_template, dtype=np.float32)
    ax.scatter([s[0]], [s[1]], c="green", s=56, edgecolors="black", linewidths=0.4, label="start")
    ax.scatter([g[0]], [g[1]], c="red", s=56, edgecolors="black", linewidths=0.4, label="goal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(
        f"seed={int(seed)} | paths={int(pm['path_count_est'])} | overlap={float(pm['overlap_ratio']):.3f}"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _save_gallery(image_paths, out_png, cols=4):
    paths = [p for p in image_paths if os.path.exists(p)]
    if len(paths) <= 0:
        return
    cols = int(max(1, cols))
    rows = int(np.ceil(float(len(paths)) / float(cols)))
    fig, axs = plt.subplots(rows, cols, figsize=(4.8 * cols, 4.8 * rows), constrained_layout=True)
    if rows == 1 and cols == 1:
        axs = np.asarray([[axs]])
    elif rows == 1:
        axs = np.asarray([axs])
    elif cols == 1:
        axs = np.asarray([[ax] for ax in axs])
    for i in range(rows * cols):
        r = i // cols
        c = i % cols
        ax = axs[r][c]
        ax.axis("off")
        if i >= len(paths):
            continue
        img = plt.imread(paths[i])
        ax.imshow(img)
        ax.set_title(os.path.basename(os.path.dirname(paths[i])), fontsize=9)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Scan many seeds and export topology-diverse pipeline maps.")
    p.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output dir under subtrain2/diagnostics. Default uses timestamp.",
    )
    p.add_argument("--target-count", type=int, default=12)
    p.add_argument("--scan-seed-start", type=int, default=20260600)
    p.add_argument("--scan-seeds", type=int, default=220)
    p.add_argument("--path-max-iter", type=int, default=15000)
    p.add_argument("--max-path-overlap", type=float, default=0.84)
    p.add_argument("--max-map-iou", type=float, default=0.58)
    p.add_argument("--min-traj-rms", type=float, default=0.95)
    p.add_argument("--paper-aligned-env", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = str(args.output_dir).strip()
    if out_dir == "":
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(ROOT, "diagnostics", f"pipeline_topology_diverse_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    env_cfg = cfg["env"]
    env_cfg["map_pool_size"] = 0
    env_cfg["use_disk_map_bank"] = False
    env_cfg["follow_human_traj_motion"] = True
    env_cfg["enforce_intention_constraint_on_first_segment"] = True
    env_cfg["human_traj_mode"] = "paper"

    if bool(args.paper_aligned_env):
        env_cfg["map_size"] = 10.0
        env_cfg["resolution"] = 0.1
        env_cfg["control_step_m"] = 0.1
        env_cfg["delta_t"] = 0.1
        env_cfg["T_decision"] = 0.5
        env_cfg["H_r"] = 100
        env_cfg["H_h"] = 20
        env_cfg["local_map_size"] = 5.0

    selected = []
    rows = []
    topology_pngs = []
    panel_pngs = []
    rejected_by_overlap = 0
    rejected_by_similarity = 0
    total_scanned = 0

    for sid in range(int(args.scan_seed_start), int(args.scan_seed_start) + int(args.scan_seeds)):
        total_scanned += 1
        _set_seed(sid)
        env = SharedEnv(cfg)
        debug = getattr(env, "human_traj_debug", {})
        pm = _diverse_path_metrics(
            env.inflated_map,
            env.start_pos_template,
            env.goal_pos_template,
            env.res,
            max_iter=int(args.path_max_iter),
        )
        if int(pm.get("path_count_est", 0)) < 2:
            continue
        if float(pm.get("overlap_ratio", 1.0)) >= float(args.max_path_overlap):
            rejected_by_overlap += 1
            continue

        cand_map = np.asarray(env.map, dtype=np.uint8).copy()
        cand_traj = np.asarray(env.human_traj, dtype=np.float32).copy()
        max_iou = 0.0
        min_rms = 1e9
        for old in selected:
            iou = _map_iou(cand_map, old["map"])
            max_iou = max(max_iou, iou)
            rms = _traj_rms(cand_traj, old["human_traj"], n=96)
            min_rms = min(min_rms, rms)
        if len(selected) > 0:
            if max_iou > float(args.max_map_iou) or min_rms < float(args.min_traj_rms):
                rejected_by_similarity += 1
                continue

        rank = len(selected) + 1
        sub = os.path.join(out_dir, f"map_{rank:02d}_seed_{int(sid)}")
        os.makedirs(sub, exist_ok=True)

        panel_png = os.path.join(sub, "paper_pipeline.png")
        _draw_panel_png(env, debug, cand_traj, panel_png)

        direct, routes, wps = _candidate_routes(
            env.inflated_map,
            env.start_pos_template,
            env.goal_pos_template,
            env.res,
            max_iter=int(args.path_max_iter),
        )
        topo_png = os.path.join(sub, "topology_routes.png")
        _draw_topology_png(env, cand_map, cand_traj, direct, routes, wps, pm, topo_png, sid)

        np.savez_compressed(
            os.path.join(sub, "arrays.npz"),
            map=np.asarray(env.map, dtype=np.uint8),
            inflated_map=np.asarray(env.inflated_map, dtype=np.uint8),
            human_traj=np.asarray(env.human_traj, dtype=np.float32),
            start_world=np.asarray(env.start_pos_template, dtype=np.float32),
            goal_world=np.asarray(env.goal_pos_template, dtype=np.float32),
            smooth_path_world=np.asarray(debug.get("smooth_path_world", np.zeros((0, 2))), dtype=np.float32),
            dense_path_world=np.asarray(debug.get("dense_path_world", np.zeros((0, 2))), dtype=np.float32),
            via_points_world=np.asarray(debug.get("via_points_world", np.zeros((0, 2))), dtype=np.float32),
        )

        row = {
            "rank": int(rank),
            "seed": int(sid),
            "path_count_est": int(pm["path_count_est"]),
            "path_overlap_ratio": float(pm["overlap_ratio"]),
            "path1_len": int(pm["path1_len"]),
            "path2_len": int(pm["path2_len"]),
            "max_map_iou_to_prev": float(max_iou),
            "min_traj_rms_to_prev_m": (float(min_rms) if len(selected) > 0 else -1.0),
            "obstacle_count": int(len(getattr(env, "last_generated_circles", []))),
            "resolution": float(env.res),
            "paper_pipeline_png": panel_png,
            "topology_png": topo_png,
        }
        rows.append(row)
        selected.append({"map": cand_map, "human_traj": cand_traj})
        topology_pngs.append(topo_png)
        panel_pngs.append(panel_png)

        print(
            f"[pick {rank:02d}] seed={sid} overlap={float(pm['overlap_ratio']):.3f} "
            f"max_iou={float(max_iou):.3f} min_rms={(float(min_rms) if len(selected)>1 else -1.0):.3f}"
        )
        if len(selected) >= int(args.target_count):
            break

    summary_csv = os.path.join(out_dir, "summary.csv")
    if len(rows) > 0:
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _save_gallery(topology_pngs, os.path.join(out_dir, "topology_gallery.png"), cols=4)
    _save_gallery(panel_pngs, os.path.join(out_dir, "pipeline_gallery.png"), cols=4)

    meta = {
        "target_count": int(args.target_count),
        "selected_count": int(len(rows)),
        "total_scanned": int(total_scanned),
        "rejected_by_path_overlap": int(rejected_by_overlap),
        "rejected_by_similarity": int(rejected_by_similarity),
        "path_max_iter": int(args.path_max_iter),
        "max_path_overlap": float(args.max_path_overlap),
        "max_map_iou": float(args.max_map_iou),
        "min_traj_rms": float(args.min_traj_rms),
        "paper_aligned_env": bool(args.paper_aligned_env),
        "summary_csv": summary_csv if len(rows) > 0 else "",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"output: {out_dir}")
    print(f"selected: {len(rows)}/{int(args.target_count)} | scanned: {total_scanned}")
    if len(rows) > 0:
        print(f"summary: {summary_csv}")


if __name__ == "__main__":
    main()
