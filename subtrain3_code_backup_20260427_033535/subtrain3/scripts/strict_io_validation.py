import copy
import math
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from env.shared_env import SharedEnv
from env.subproc_vec_env import SubprocVecEnv
from planner.replanning import replan_path


def _assert(cond, msg):
    if not cond:
        raise AssertionError(msg)


def _base_config():
    with open(os.path.join(ROOT, "config.yaml"), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg["env"]["map_pool_size"] = 0
    return cfg


def test_state_io_contract():
    cfg = _base_config()
    env = SharedEnv(cfg)
    state_map, state_vec = env.reset()
    local_grid = int(round(float(cfg["env"]["local_map_size"]) / float(cfg["env"]["resolution"])))
    _assert(state_map.shape == (1, local_grid, local_grid), f"map shape mismatch: {state_map.shape}")
    expected_vec = 2 + 2 * cfg["env"]["H_h"] + 2 * cfg["env"]["H_r"] + 1
    _assert(state_vec.shape == (expected_vec,), f"vec shape mismatch: {state_vec.shape}")
    _assert(np.isfinite(state_map).all() and np.isfinite(state_vec).all(), "reset state has non-finite")

    s2 = env.step(0, 1.0, 0.5)
    _assert(len(s2) == 5, "step must return (map, vec, reward, done, info)")
    nmap, nvec, rew, done, info = s2
    _assert(nmap.shape == (1, local_grid, local_grid), "next map shape mismatch")
    _assert(nvec.shape == (expected_vec,), "next vec shape mismatch")
    _assert(isinstance(rew, float), "reward should be float")
    _assert(isinstance(done, (bool, np.bool_)), "done should be bool")
    for k in ["r_task", "r_reg", "MED", "angle", "triggered", "invalid_trigger", "human_involved", "buffer_len"]:
        _assert(k in info, f"missing info key: {k}")
    print("[Strict] state/step I/O contract PASS")


def test_history_buffer_contract():
    cfg = _base_config()
    env = SharedEnv(cfg)
    env.reset()
    # Force sustained motion so Δd-based history accumulation is observable.
    env.robot_path = np.array(
        [env.robot_pos.copy(), env.robot_pos + np.array([3.0, 0.0], dtype=np.float32)],
        dtype=np.float32,
    )

    # γ_h should keep accumulating when the robot moves.
    last_len = int(len(env.intervention_buffer))
    grew = False
    for _ in range(20):
        _, _, _, _, info = env.step(0, 1.0, 0.5)
        curr = int(info["buffer_len"])
        _assert(curr >= last_len, "history buffer should be non-decreasing")
        if curr > last_len:
            grew = True
        last_len = curr
    _assert(grew, "history buffer did not grow")
    print("[Strict] history buffer contract PASS")


def test_halt_until_feasible_contract():
    cfg = _base_config()
    env = SharedEnv(cfg)
    env.reset()

    # Build a valid directional γ_h buffer.
    start = env.robot_pos.copy()
    env.intervention_buffer = [start + np.array([0.02 * i, 0.0], dtype=np.float32) for i in range(env.H_h)]

    # Force invalid replanning by blocking all cells.
    env.inflated_map[:] = 1
    pos0 = env.robot_pos.copy()
    _, _, _, _, info1 = env.step(1, 2.0, 0.8)
    _assert(info1["invalid_trigger"] == 1, "first replanning should be invalid")
    _assert(np.linalg.norm(env.robot_pos - pos0) < 1e-8, "robot should not move when invalid")
    _assert(env.blocked_by_invalid_domain, "env should enter blocked state")

    # Still blocked without a feasible trigger: action 0 must keep robot frozen.
    env.inflated_map[:] = 0
    pos1 = env.robot_pos.copy()
    env.step(0, 2.0, 0.8)
    _assert(np.linalg.norm(env.robot_pos - pos1) < 1e-8, "robot must remain halted while blocked")

    # Feasible replanning should unblock.
    env.intervention_buffer = [env.robot_pos + np.array([0.02 * i, 0.0], dtype=np.float32) for i in range(env.H_h)]
    env.step(1, 2.0, 0.3)
    _assert(not env.blocked_by_invalid_domain, "valid replanning should clear blocked state")
    print("[Strict] halt-until-feasible contract PASS")


def test_reward_equation_contract():
    cfg = _base_config()
    env = SharedEnv(cfg)
    env.reset()

    # Controlled geometry for Eq.(8).
    env.robot_pos = np.array([0.0, 0.0], dtype=np.float32)
    env.robot_path = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    env.human_traj = np.array([[0.0, 0.0], [0.9, 0.0], [1.8, 0.0], [2.7, 0.0]], dtype=np.float32)

    R, info = env._compute_reward(domain_valid=True, phi=0.0, action_d=0)
    lambda_val = cfg["reward"]["lambda_val"]
    H_r = cfg["env"]["H_r"]
    j_idx = np.arange(1, H_r + 1)
    weights = lambda_val ** (j_idx - 1)
    weights /= np.sum(weights)

    idx_r = np.clip(np.arange(1, 1 + H_r), 0, len(env.robot_path) - 1)
    idx_h = np.clip(np.arange(1, 1 + H_r), 0, len(env.human_traj) - 1)
    dists = np.linalg.norm(env.robot_path[idx_r] - env.human_traj[idx_h], axis=1)
    dists = np.clip(dists, 0.0, 10.0)
    expected_r_task = float(np.sum(weights * np.exp(-cfg["reward"]["eta"] * dists)))
    _assert(abs(info["r_task"] - expected_r_task) < 1e-6, "r_task does not match Eq.(8)")
    _assert(math.isfinite(R), "reward must be finite")
    print("[Strict] reward equation contract PASS")


def test_replanning_contract():
    grid = np.zeros((100, 100), dtype=np.uint8)
    intention = {
        "apex": np.array([0.0, 0.0], dtype=np.float32),
        "u": np.array([1.0, 0.0], dtype=np.float32),
        "v": np.array([0.0, 1.0], dtype=np.float32),
        "h": 2.0,
        "r": 1.0,
    }
    path = replan_path(grid, np.array([0.0, 0.0]), np.array([4.0, 0.0]), intention, 0.1, sample_count=25)
    _assert(path is not None and len(path) > 1, "replanning should produce a feasible path")
    # Path should include a base-near subgoal around s ~= h.
    rel = path - intention["apex"][None, :]
    s = rel @ intention["u"]
    _assert(np.max(s) >= 1.8, "path should reach near cone base (s≈h)")
    print("[Strict] replanning contract PASS")


def test_subproc_io_contract():
    cfg = _base_config()
    cfg["train"]["num_envs"] = 2
    cfg["env"]["map_pool_size"] = 4
    vec = SubprocVecEnv(num_envs=2, config=cfg)
    try:
        states = vec.reset()
        _assert(len(states) == 2, "subproc reset should return per-env states")
        out = vec.rollout_decisions(
            np.array([0, 1], dtype=np.int64),
            np.array([[2.0, 0.8], [2.0, 0.8]], dtype=np.float32),
            5,
        )
        _assert(len(out) == 2, "subproc rollout should return 2 results")
        local_grid = int(round(float(cfg["env"]["local_map_size"]) / float(cfg["env"]["resolution"])))
        for item in out:
            _assert(len(item) == 7, "worker output must be 7-tuple")
            nmap, nvec, dreward, done, dinfo, rpos, steps_taken = item
            _assert(nmap.shape == (1, local_grid, local_grid), "subproc next map shape mismatch")
            _assert(nvec.ndim == 1, "subproc vec must be flat")
            _assert(np.isfinite(dreward), "subproc decision reward must be finite")
            _assert(1 <= int(steps_taken) <= 5, "steps_taken must be within decision interval")
            _assert("triggered" in dinfo and "invalid_trigger" in dinfo, "decision info keys missing")
            _assert(np.asarray(rpos).shape == (2,), "robot pos should be 2D")
    finally:
        vec.close()
    print("[Strict] subproc I/O contract PASS")


def main():
    test_state_io_contract()
    test_history_buffer_contract()
    test_halt_until_feasible_contract()
    test_reward_equation_contract()
    test_replanning_contract()
    test_subproc_io_contract()
    print("ALL STRICT I/O VALIDATIONS PASSED")


if __name__ == "__main__":
    main()
