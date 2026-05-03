import argparse
import copy
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

import yaml


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
THROUGHPUT_RE = re.compile(r"Throughput\(env/dec\):\s*([0-9.]+)/([0-9.]+)\s*step/s")
STEP_RE = re.compile(r"\[EnvStep\s+([0-9]+)\]")


def _copy_tree_for_isolated_run(tmp_dir):
    keep = ["env", "planner", "model", "utils", "train.py", "config.yaml"]
    for name in keep:
        src = os.path.join(ROOT, name)
        dst = os.path.join(tmp_dir, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _prepare_config(tmp_dir, total_steps, light_inner_reward):
    cfg_path = os.path.join(tmp_dir, "config.yaml")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg = copy.deepcopy(cfg)
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    cfg["train"]["total_steps"] = int(total_steps)
    cfg["train"]["resume_from_checkpoint"] = False
    cfg["train"]["save_interval"] = int(max(total_steps + 100000, 1000000))
    cfg["train"]["light_inner_reward"] = bool(light_inner_reward)

    # Keep workload aligned with real training setup.
    cfg["train"]["use_subproc_envs"] = True
    cfg["env"]["use_disk_map_bank"] = True
    cfg["env"]["disk_map_bank_dir"] = os.path.join(ROOT, "data", "map_bank_20k")

    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def run_bench(total_steps, light_inner_reward, tail_windows, astar_mode):
    env_sps = []
    dec_sps = []
    env_steps = []

    with tempfile.TemporaryDirectory(prefix="bench_train_window_") as td:
        _copy_tree_for_isolated_run(td)
        _prepare_config(td, total_steps=total_steps, light_inner_reward=light_inner_reward)

        child_env = os.environ.copy()
        child_env["ASTAR_USE_FAST"] = "1" if astar_mode == "fast" else "0"
        child_env["ASTAR_USE_LEGACY_OPT"] = "1" if astar_mode == "legacy_opt" else "0"

        proc = subprocess.Popen(
            [sys.executable, "-u", "train.py"],
            cwd=td,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            tm = THROUGHPUT_RE.search(line)
            if tm:
                env_sps.append(float(tm.group(1)))
                dec_sps.append(float(tm.group(2)))
                sm = STEP_RE.search(line)
                if sm:
                    env_steps.append(int(sm.group(1)))

        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"training exited with code {ret}")

    if not env_sps:
        raise RuntimeError("no throughput lines captured")

    tail_n = min(int(tail_windows), len(env_sps))
    env_tail = env_sps[-tail_n:]
    dec_tail = dec_sps[-tail_n:]

    env_mean_all = float(statistics.mean(env_sps))
    dec_mean_all = float(statistics.mean(dec_sps))
    env_mean_tail = float(statistics.mean(env_tail))
    dec_mean_tail = float(statistics.mean(dec_tail))

    est_hours_20m = float(20000000.0 / max(env_mean_tail, 1e-6) / 3600.0)

    summary = {
        "total_windows": len(env_sps),
        "env_step_last": int(env_steps[-1]) if env_steps else None,
        "env_sps_mean_all": env_mean_all,
        "env_sps_mean_tail": env_mean_tail,
        "dec_sps_mean_all": dec_mean_all,
        "dec_sps_mean_tail": dec_mean_tail,
        "est_hours_for_20m_steps": est_hours_20m,
        "light_inner_reward": bool(light_inner_reward),
        "astar_mode": str(astar_mode),
    }
    print("\n=== BENCH SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=True, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-steps", type=int, default=120000)
    p.add_argument("--light-inner-reward", type=int, choices=[0, 1], default=1)
    p.add_argument("--astar-mode", choices=["legacy", "legacy_opt", "fast"], default="legacy")
    p.add_argument("--tail-windows", type=int, default=6)
    args = p.parse_args()

    run_bench(
        total_steps=int(args.total_steps),
        light_inner_reward=bool(args.light_inner_reward),
        tail_windows=int(args.tail_windows),
        astar_mode=str(args.astar_mode),
    )


if __name__ == "__main__":
    main()
