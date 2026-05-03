#!/usr/bin/env python3
import argparse
import csv
import importlib.util
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT_ROOT = os.path.abspath(os.path.join(ROOT, ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import env.shared_env as shared_env_mod
from env.shared_env import SharedEnv
from model.network import SharedControlNet
import planner.replanning as replanning_subtrain3


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _policy_action(net, state_map, state_vec, deterministic=True):
    map_t = torch.as_tensor(state_map, dtype=torch.float32).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        if deterministic:
            a_d = int(torch.argmax(logits, dim=-1).item())
            a_c = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        else:
            dist_d = torch.distributions.Categorical(logits=logits)
            dist_c = torch.distributions.Normal(mu_raw, std)
            a_d = int(dist_d.sample().item())
            z = dist_c.sample()
            a_c = (low + span * torch.sigmoid(z)).squeeze(0)
    a_c = a_c.detach().cpu().numpy().astype(np.float32)
    a_c[0] = float(np.clip(a_c[0], 0.5, 5.0))
    a_c[1] = float(np.clip(a_c[1], 0.1, 3.5))
    return a_d, a_c


def _load_subtrain1_replan():
    path = os.path.join(PROJECT_ROOT, "subtrain1", "planner", "replanning.py")
    spec = importlib.util.spec_from_file_location("subtrain1_replanning_mod", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.replan_path


def run(args):
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = dict(cfg)
    cfg["env"] = dict(cfg.get("env", {}))
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    net = SharedControlNet(history_len=cfg["env"]["H_h"], plan_len=cfg["env"]["H_r"])
    state = torch.load(args.checkpoint, map_location="cpu")
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()

    calls = []
    original = shared_env_mod.replan_path

    def wrapped_replan(*a, **kw):
        # Capture immutable snapshots for offline timing.
        grid_map = np.asarray(a[0], dtype=np.uint8).copy()
        current_pos = np.asarray(a[1], dtype=np.float32).copy()
        final_goal = np.asarray(a[2], dtype=np.float32).copy()
        intention = None
        if a[3] is not None:
            intention = {
                "apex": np.asarray(a[3]["apex"], dtype=np.float32).copy(),
                "u": np.asarray(a[3]["u"], dtype=np.float32).copy(),
                "v": np.asarray(a[3]["v"], dtype=np.float32).copy(),
                "h": float(a[3]["h"]),
                "r": float(a[3]["r"]),
            }
        case = {
            "grid_map": grid_map,
            "current_pos": current_pos,
            "final_goal": final_goal,
            "intention": intention,
            "resolution": float(a[4]),
            "sample_count": int(kw.get("sample_count", 24)),
            "max_astar_candidates": int(kw.get("max_astar_candidates", 6)),
            "astar_max_iter": int(kw.get("astar_max_iter", 3000)),
            "enforce_first_segment_inside": bool(kw.get("enforce_first_segment_inside", True)),
        }
        calls.append(case)
        return original(*a, **kw)

    shared_env_mod.replan_path = wrapped_replan
    try:
        for seed in args.seeds:
            _set_seed(seed)
            env = SharedEnv(config=cfg)
            s_map, s_vec = env.reset()
            done = False
            step = 0
            while (not done) and step < int(args.max_steps):
                a_d, a_c = _policy_action(net, s_map, s_vec, deterministic=(not args.stochastic))
                s_map, s_vec, _, done, _ = env.step(a_d, float(a_c[0]), float(a_c[1]))
                step += 1
    finally:
        shared_env_mod.replan_path = original

    if len(calls) <= 0:
        raise RuntimeError("No replan calls captured.")
    if args.max_cases > 0 and len(calls) > int(args.max_cases):
        calls = calls[: int(args.max_cases)]

    replan_subtrain1 = _load_subtrain1_replan()
    replan_subtrain3 = replanning_subtrain3.replan_path

    rows = []
    t1_list = []
    t3_list = []
    for i, c in enumerate(calls):
        kwargs = dict(
            sample_count=int(c["sample_count"]),
            max_astar_candidates=int(c["max_astar_candidates"]),
            astar_max_iter=int(c["astar_max_iter"]),
            enforce_first_segment_inside=bool(c["enforce_first_segment_inside"]),
            return_segments=False,
        )

        t0 = time.perf_counter()
        _ = replan_subtrain1(
            c["grid_map"],
            c["current_pos"],
            c["final_goal"],
            c["intention"],
            c["resolution"],
            **kwargs,
        )
        t1 = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        _ = replan_subtrain3(
            c["grid_map"],
            c["current_pos"],
            c["final_goal"],
            c["intention"],
            c["resolution"],
            **kwargs,
        )
        t3 = (time.perf_counter() - t0) * 1000.0

        t1_list.append(t1)
        t3_list.append(t3)
        rows.append((i, t1, t3, (t3 / max(t1, 1e-9))))

    def _p95(x):
        return float(np.percentile(np.asarray(x, dtype=np.float64), 95.0))

    mean1 = float(np.mean(t1_list))
    mean3 = float(np.mean(t3_list))
    p951 = _p95(t1_list)
    p953 = _p95(t3_list)
    ratio_mean = mean3 / max(mean1, 1e-9)
    ratio_p95 = p953 / max(p951, 1e-9)

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_idx", "subtrain1_ms", "subtrain3_ms", "ratio_subtrain3_over_subtrain1"])
        for r in rows:
            w.writerow(r)
        w.writerow([])
        w.writerow(["SUMMARY", "mean_subtrain1_ms", "mean_subtrain3_ms", "mean_ratio"])
        w.writerow(["SUMMARY", mean1, mean3, ratio_mean])
        w.writerow(["SUMMARY", "p95_subtrain1_ms", "p95_subtrain3_ms", "p95_ratio"])
        w.writerow(["SUMMARY", p951, p953, ratio_p95])
        w.writerow(["SUMMARY", "num_cases", len(rows), ""])

    print(f"saved {args.output_csv}")
    print(f"mean_ms: subtrain1={mean1:.3f} subtrain3={mean3:.3f} ratio={ratio_mean:.3f}")
    print(f"p95_ms: subtrain1={p951:.3f} subtrain3={p953:.3f} ratio={ratio_p95:.3f}")
    print(f"num_cases={len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20260410, 20260411, 20260412, 20260413, 20260414])
    ap.add_argument("--max-steps", type=int, default=320)
    ap.add_argument("--max-cases", type=int, default=120)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()

