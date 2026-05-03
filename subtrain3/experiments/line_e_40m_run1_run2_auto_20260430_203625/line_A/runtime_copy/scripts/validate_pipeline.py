import copy
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from env.subproc_vec_env import SubprocVecEnv
from model.hppo import HPPO, RolloutBuffer
from model.network import SharedControlNet
from planner.astar import astar_grid
from planner.intention_domain import get_intention_domain
from planner.replanning import replan_path


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)

def _load_base_config():
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_submodules():
    print("[Submodule] A*")
    grid = np.zeros((100, 100), dtype=np.uint8)
    p = astar_grid(grid, np.array([-4.0, -4.0]), np.array([4.0, 4.0]), 0.1, inflate_obstacles=False)
    _assert(p is not None and len(p) >= 2, "astar should find path in empty map")

    print("[Submodule] Intention Domain")
    history = [np.array([0.0, 0.0]), np.array([0.2, 0.1]), np.array([0.4, 0.2]), np.array([0.6, 0.3])]
    intention = get_intention_domain(history, 2.0, 1.0)
    _assert(intention is not None, "intention domain should be valid with moving history")
    _assert(abs(np.linalg.norm(intention["u"]) - 1.0) < 1e-4, "u must be unit vector")

    print("[Submodule] Replanning")
    rp = replan_path(grid, np.array([0.0, 0.0]), np.array([3.0, 3.0]), intention, 0.1)
    _assert(rp is not None and len(rp) >= 2, "replan path should be feasible in empty map")

    print("[Submodule] Network + HPPO Update")
    base_cfg = _load_base_config()
    history_len = int(base_cfg["env"]["H_h"])
    plan_len = int(base_cfg["env"]["H_r"])
    local_grid = int(round(float(base_cfg["env"]["local_map_size"]) / float(base_cfg["env"]["resolution"])))
    vec_dim = 2 + 2 * history_len + 2 * plan_len + 1

    net = SharedControlNet(history_len=history_len, plan_len=plan_len)
    cfg = {
        "train": {
            "lr": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "ppo_epochs": 1,
        }
    }
    agent = HPPO(net, cfg)
    m = torch.zeros((2, 1, local_grid, local_grid), dtype=torch.float32, device=agent.device)
    v = torch.zeros((2, vec_dim), dtype=torch.float32, device=agent.device)
    logits, mu, std, val = net(m, v)
    _assert(logits.shape == (2, 2), "discrete logits shape mismatch")
    _assert(mu.shape == (2, 2), "continuous mean shape mismatch")
    _assert(std.shape == (2, 2), "continuous std shape mismatch")
    _assert(val.shape == (2, 1), "value shape mismatch")

    buf = RolloutBuffer()
    dummy_map = np.zeros((1, local_grid, local_grid), dtype=np.float32)
    dummy_vec = np.zeros((vec_dim,), dtype=np.float32)
    dummy_action = np.array([1.0, 0.5], dtype=np.float32)
    with torch.no_grad():
        zc_t, _ = agent._action_to_latent(
            torch.as_tensor(dummy_action, dtype=torch.float32, device=agent.device).unsqueeze(0)
        )
    dummy_zc = zc_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
    for _ in range(8):
        buf.add(
            dummy_map,
            dummy_vec,
            0,
            dummy_action,
            0.0,
            False,
            0.0,
            0.0,
            0.0,
            zc=dummy_zc,
            env_id=0,
        )
    agent.update(buf, np.array([0.0], dtype=np.float32))
    print("[Submodule] PASS")


def test_composed_modules():
    print("[Composed] SharedEnv rollout")
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    local_cfg = copy.deepcopy(cfg)
    local_cfg["env"]["map_pool_size"] = 0
    env = SharedEnv(local_cfg)
    s_map, s_vec = env.reset()
    _assert(np.isfinite(s_map).all() and np.isfinite(s_vec).all(), "reset state should be finite")
    for t in range(30):
        a_d = 1 if t % 3 == 0 else 0
        h, r = 2.0, 0.6
        s_map, s_vec, rew, done, info = env.step(a_d, h, r)
        _assert(np.isfinite(rew), "reward must be finite")
        _assert(np.isfinite(s_map).all() and np.isfinite(s_vec).all(), "state must be finite")
        _assert("MED" in info and "angle" in info, "info should include metrics")
        if done:
            env.reset()

    print("[Composed] SubprocVecEnv rollout")
    sub_cfg = copy.deepcopy(local_cfg)
    sub_cfg["env"]["map_pool_size"] = 8
    vec = SubprocVecEnv(num_envs=2, config=sub_cfg)
    try:
        states = vec.reset()
        _assert(len(states) == 2, "subproc reset should return 2 states")
        out = vec.rollout_decisions(np.array([0, 1]), np.array([[2.0, 0.8], [2.0, 0.8]], dtype=np.float32), 3)
        _assert(len(out) == 2, "subproc rollout should return 2 env results")
    finally:
        vec.close()
    print("[Composed] PASS")


def test_full_pipeline():
    print("[Full] Tiny training smoke")
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="train_smoke_") as td:
        root = ROOT
        keep = ["env", "planner", "model", "utils", "train.py", "config.yaml"]
        for name in keep:
            src = os.path.join(root, name)
            dst = os.path.join(td, name)
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)

        cfg_path = os.path.join(td, "config.yaml")
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        cfg["train"]["total_steps"] = 10000
        cfg["train"]["batch_size"] = 512
        cfg["train"]["save_interval"] = 5000
        cfg["train"]["num_envs"] = 2
        cfg["train"]["use_subproc_envs"] = False
        cfg["env"]["use_disk_map_bank"] = False
        cfg["env"]["map_pool_size"] = 0
        cfg["env"]["obstacle_count"] = 8
        cfg["env"]["H_r"] = 60
        cfg["env"]["H_h"] = 12
        with open(cfg_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

        proc = subprocess.run(
            [sys.executable, "train.py"],
            cwd=td,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=360,
            check=False,
        )
        _assert(proc.returncode == 0, f"tiny train failed:\n{proc.stdout[-2000:]}")
        log_file = os.path.join(td, "logs", "train_log.csv")
        _assert(os.path.exists(log_file), "train_log.csv should exist after tiny train")

    elapsed = time.time() - t0
    print(f"[Full] PASS in {elapsed:.2f}s")


if __name__ == "__main__":
    test_submodules()
    test_composed_modules()
    test_full_pipeline()
    print("ALL VALIDATIONS PASSED")
