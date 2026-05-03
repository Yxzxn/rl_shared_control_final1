#!/usr/bin/env python3
import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from model.network import SharedControlNet
import planner.replanning as replanning_mod


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _policy_action(net, state_map, state_vec, device, deterministic=True):
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-csv", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[20260410, 20260411])
    ap.add_argument("--max-steps", type=int, default=220)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Inference device for policy rollout during profiling.",
    )
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = dict(cfg)
    cfg["env"] = dict(cfg.get("env", {}))
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested --device cuda but CUDA is not available.")
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    net = SharedControlNet(history_len=cfg["env"]["H_h"], plan_len=cfg["env"]["H_r"]).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    print(f"profile device: {device}")

    targets = [
        "_build_clearance_map",
        "_build_voronoi_edge_score",
        "_build_goal_reverse_potential",
        "_astar_with_voronoi_guidance_retry",
        "_trace_path2_on_potential",
        "_refine_path2_with_corridor_teb",
        "replan_path",
    ]
    stats = {k: {"t": 0.0, "n": 0} for k in targets}
    originals = {}

    for name in targets:
        fn = getattr(replanning_mod, name)
        originals[name] = fn

        def make_wrap(n, f):
            def w(*a, **kw):
                t0 = time.perf_counter()
                try:
                    return f(*a, **kw)
                finally:
                    dt = time.perf_counter() - t0
                    stats[n]["t"] += dt
                    stats[n]["n"] += 1

            return w

        setattr(replanning_mod, name, make_wrap(name, fn))

    try:
        for seed in args.seeds:
            _set_seed(seed)
            env = SharedEnv(config=cfg)
            state_map, state_vec = env.reset()
            done = False
            step = 0
            while (not done) and step < int(args.max_steps):
                a_d, a_c = _policy_action(
                    net,
                    state_map,
                    state_vec,
                    device=device,
                    deterministic=(not args.stochastic),
                )
                state_map, state_vec, _, done, _ = env.step(a_d, float(a_c[0]), float(a_c[1]))
                step += 1
    finally:
        for name, fn in originals.items():
            setattr(replanning_mod, name, fn)

    rows = []
    for name in targets:
        total = float(stats[name]["t"])
        calls = int(stats[name]["n"])
        avg = total / calls if calls > 0 else 0.0
        rows.append((name, calls, total, avg))
    rows.sort(key=lambda x: x[2], reverse=True)

    os.makedirs(os.path.dirname(args.output_csv), exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["func", "calls", "time_s_total", "time_s_avg"])
        for r in rows:
            w.writerow(r)

    print(f"saved {args.output_csv}")
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
