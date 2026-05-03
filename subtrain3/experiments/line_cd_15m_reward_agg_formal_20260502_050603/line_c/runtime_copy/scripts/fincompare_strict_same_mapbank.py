#!/usr/bin/env python3
import argparse
import csv
import hashlib
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _run(cmd: List[str], cwd: Path, env: Dict[str, str] = None):
    print("[cmd]", " ".join(cmd), flush=True)
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    subprocess.run(cmd, cwd=str(cwd), env=run_env, check=True)


def _read_selected_seeds(path: Path) -> List[int]:
    out = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append(int(r["seed"]))
    return out


def _copy_runtime_tree(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    keep = [
        "env",
        "planner",
        "model",
        "utils",
        "scripts",
        "config.yaml",
        "train.py",
        "run.py",
        "evaluate.py",
        "ppo.py",
    ]
    for rel in keep:
        src = ROOT / rel
        tgt = dst / rel
        if src.is_dir():
            shutil.copytree(src, tgt, dirs_exist_ok=True)
        elif src.is_file():
            tgt.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tgt)


def _patch_rollout_script_for_disk_bank(path: Path):
    text = path.read_text(encoding="utf-8")
    old = (
        '    cfg["env"]["map_pool_size"] = 0\n'
        '    cfg["env"]["use_disk_map_bank"] = False\n'
        '    cfg["env"]["follow_human_traj_motion"] = True\n'
    )
    new = (
        '    cfg["env"]["map_pool_size"] = 0\n'
        '    cfg["env"]["use_disk_map_bank"] = True\n'
        '    strict_bank = os.environ.get("STRICT_MAP_BANK_DIR", "").strip()\n'
        '    if strict_bank:\n'
        '        cfg["env"]["disk_map_bank_dir"] = strict_bank\n'
        '    cfg["env"]["map_pool_in_memory_total"] = int(os.environ.get("STRICT_MAP_INMEM_TOTAL", "128"))\n'
        '    cfg["env"]["follow_human_traj_motion"] = True\n'
    )
    if old not in text:
        raise RuntimeError("Patch anchor not found in model_policy_rollout_batch.py")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def _patch_shared_env_seedwalk(path: Path):
    text = path.read_text(encoding="utf-8")
    old = (
        "        if self.disk_map_bank_balanced_worker_walk:\n"
        "            # Balanced ring walk: spread workers over different shard phases and\n"
        "            # advance by worker_count stride to reduce overlap per reload epoch.\n"
        "            self._disk_bank_start = int(self.worker_rank % n_shards)\n"
        "            self._disk_bank_stride = int(max(1, min(self.worker_count, n_shards)))\n"
        "        else:\n"
        "            # Legacy walk.\n"
        "            self._disk_bank_start = int(\n"
        "                (self.worker_rank * 104729 + self.grid_size + self.obstacle_count) % n_shards\n"
        "            )\n"
        "            self._disk_bank_stride = 1\n"
    )
    new = (
        "        strict_seed_walk = bool(int(os.environ.get(\"STRICT_MAP_SEED_WALK\", \"0\")))\n"
        "        if strict_seed_walk:\n"
        "            # Deterministic per-seed map choice for strict aligned eval:\n"
        "            # caller sets np.random seed before env construction.\n"
        "            self._disk_bank_start = int(np.random.randint(0, n_shards))\n"
        "            self._disk_bank_stride = 1\n"
        "        elif self.disk_map_bank_balanced_worker_walk:\n"
        "            # Balanced ring walk: spread workers over different shard phases and\n"
        "            # advance by worker_count stride to reduce overlap per reload epoch.\n"
        "            self._disk_bank_start = int(self.worker_rank % n_shards)\n"
        "            self._disk_bank_stride = int(max(1, min(self.worker_count, n_shards)))\n"
        "        else:\n"
        "            # Legacy walk.\n"
        "            self._disk_bank_start = int(\n"
        "                (self.worker_rank * 104729 + self.grid_size + self.obstacle_count) % n_shards\n"
        "            )\n"
        "            self._disk_bank_stride = 1\n"
    )
    if old not in text:
        raise RuntimeError("Patch anchor not found in shared_env.py")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def _paper_med_local(robot_path: np.ndarray, human_path: np.ndarray, robot_pos: np.ndarray, horizon: int = 100) -> float:
    rp = np.asarray(robot_path, dtype=np.float32)
    hp = np.asarray(human_path, dtype=np.float32)
    pos = np.asarray(robot_pos, dtype=np.float32)
    if len(rp) == 0 or len(hp) == 0 or int(horizon) <= 0:
        return 0.0
    k_r = int(np.argmin(np.linalg.norm(rp - pos[None, :], axis=1)))
    k_h = int(np.argmin(np.linalg.norm(hp - pos[None, :], axis=1)))
    idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + int(horizon)), 0, len(rp) - 1)
    idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + int(horizon)), 0, len(hp) - 1)
    pr = rp[idx_r]
    ph = hp[idx_h]
    d = np.linalg.norm(pr - ph, axis=1)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    return float(np.mean(d))


def _sha1_map(npz_path: Path) -> str:
    with np.load(npz_path, allow_pickle=False) as d:
        m = np.asarray(d["map"], dtype=np.uint8)
    h = hashlib.sha1(m.tobytes()).hexdigest()
    return h


def _read_baseline_summary(path: Path) -> Dict[int, Dict[str, float]]:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            s = int(r["seed"])
            out[s] = {
                "baseline_mean_emed_paper": float(r["mean_emed_paper"]),
                "baseline_std_emed_paper": float(r["std_emed_paper"]),
                "baseline_mean_med_frame": float(r["mean_med_frame"]),
            }
    return out


def _read_rollout_summary(path: Path) -> Dict[int, Dict[str, float]]:
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            s = int(r["seed"])
            out[s] = {
                "rollout_mean_med": float(r["mean_med"]),
                "rollout_mean_reward": float(r["mean_reward"]),
                "rollout_trigger_rate": float(r["trigger_rate"]),
                "rollout_trigger_rate_env_step": float(r.get("trigger_rate_env_step", 0.0)),
            }
    return out


def _collect_rollout_exec_emed(rollout_dir: Path, seeds: List[int], horizon: int = 100) -> Dict[int, float]:
    out = {}
    for s in seeds:
        npz = rollout_dir / f"map_seed_{s}" / "arrays.npz"
        if not npz.exists():
            continue
        with np.load(npz, allow_pickle=False) as d:
            robot = np.asarray(d["robot_traj"], dtype=np.float32)
            human = np.asarray(d["human_traj"], dtype=np.float32)
        vals = np.asarray([_paper_med_local(robot, human, robot[i], horizon=horizon) for i in range(len(robot))], dtype=np.float32)
        out[s] = float(np.mean(vals)) if len(vals) > 0 else 0.0
    return out


def _mean_std(vals: List[float]):
    arr = np.asarray(vals, dtype=np.float32)
    if len(arr) == 0:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mu, sd


def parse_args():
    p = argparse.ArgumentParser(description="Strict aligned fincompare on the same disk map bank.")
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument(
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "map_bank_128_eval_20260427"),
    )
    p.add_argument(
        "--selected-seeds-csv",
        type=str,
        default=str(ROOT / "diagnostics" / "fincompare_20260427_final" / "selected_seeds.csv"),
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            ROOT
            / "experiments"
            / "subtrain3_20m_rebuild_official_20260427_050320"
            / "runtime_copy"
            / "checkpoints"
            / "model_step_20000000.pth"
        ),
    )
    p.add_argument("--map-inmem-total", type=int, default=128)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"fincompare_strict_same_mapbank_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Path(args.config).resolve()
    map_bank = Path(args.map_bank_dir).resolve()
    seeds_csv = Path(args.selected_seeds_csv).resolve()
    ckpt = Path(args.checkpoint).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if not cfg.exists():
        raise FileNotFoundError(cfg)
    if not map_bank.exists():
        raise FileNotFoundError(map_bank)
    if not seeds_csv.exists():
        raise FileNotFoundError(seeds_csv)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    seeds = _read_selected_seeds(seeds_csv)
    if len(seeds) == 0:
        raise RuntimeError("No seeds loaded.")

    # Build runtime copy and patch both baseline+rollout to use identical disk-bank semantics.
    runtime = out_root / "runtime_copy"
    _copy_runtime_tree(runtime)
    _patch_rollout_script_for_disk_bank(runtime / "scripts" / "model_policy_rollout_batch.py")
    _patch_shared_env_seedwalk(runtime / "env" / "shared_env.py")

    # 1) Baseline on disk map bank (runtime copy).
    baseline_dir = out_root / "baseline"
    baseline_cmd = [
        PYTHON,
        str(runtime / "scripts" / "continual_trigger_baseline_med.py"),
        "--config",
        str(cfg),
        "--output-dir",
        str(baseline_dir),
        "--use-disk-map-bank",
        "--disk-map-bank-dir",
        str(map_bank),
        "--no-intention-planner",
        "gvd_v5",
        "--follow-human-traj-motion",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(
        baseline_cmd,
        cwd=runtime,
        env={
            "STRICT_MAP_SEED_WALK": "1",
        },
    )

    # 2) Rollout on same disk map bank (same runtime copy + seed-walk patch).
    rollout_dir = out_root / "rollout"
    rollout_cmd = [
        PYTHON,
        str(runtime / "scripts" / "model_policy_rollout_batch.py"),
        "--output-dir",
        str(rollout_dir),
        "--checkpoint",
        str(ckpt),
        "--deterministic",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(
        rollout_cmd,
        cwd=runtime,
        env={
            "STRICT_MAP_BANK_DIR": str(map_bank),
            "STRICT_MAP_INMEM_TOTAL": str(int(args.map_inmem_total)),
            "STRICT_MAP_SEED_WALK": "1",
        },
    )

    # 3) Compare map hashes + metrics.
    baseline_seed = _read_baseline_summary(baseline_dir / "summary.csv")
    rollout_seed = _read_rollout_summary(rollout_dir / "summary.csv")
    rollout_exec = _collect_rollout_exec_emed(rollout_dir, seeds, horizon=100)

    rows = []
    hash_matches = []
    for s in seeds:
        b_npz = baseline_dir / f"map_seed_{s}" / "arrays.npz"
        r_npz = rollout_dir / f"map_seed_{s}" / "arrays.npz"
        b_hash = _sha1_map(b_npz) if b_npz.exists() else ""
        r_hash = _sha1_map(r_npz) if r_npz.exists() else ""
        same = int((len(b_hash) > 0) and (b_hash == r_hash))
        hash_matches.append(same)
        row = {
            "seed": int(s),
            "same_map_hash": int(same),
            "baseline_map_sha1": b_hash,
            "rollout_map_sha1": r_hash,
            **baseline_seed.get(s, {}),
            **rollout_seed.get(s, {}),
            "rollout_exec_emed_paper": float(rollout_exec.get(s, 0.0)),
        }
        rows.append(row)

    fields = sorted({k for r in rows for k in r.keys()}, key=lambda x: (x != "seed", x))
    with open(out_root / "compare_seed_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    baseline_vals = [float(r.get("baseline_mean_emed_paper", 0.0)) for r in rows]
    rollout_exec_vals = [float(r.get("rollout_exec_emed_paper", 0.0)) for r in rows]
    rollout_med_vals = [float(r.get("rollout_mean_med", 0.0)) for r in rows]
    rollout_trig_vals = [float(r.get("rollout_trigger_rate", 0.0)) for r in rows]
    map_match_rate = float(np.mean(np.asarray(hash_matches, dtype=np.float32))) if len(hash_matches) > 0 else 0.0

    b_mu, b_sd = _mean_std(baseline_vals)
    re_mu, re_sd = _mean_std(rollout_exec_vals)
    rm_mu, rm_sd = _mean_std(rollout_med_vals)
    rt_mu, rt_sd = _mean_std(rollout_trig_vals)

    summary = {
        "n_selected_maps": int(len(rows)),
        "map_hash_match_rate": float(map_match_rate),
        "baseline_avg_emed_paper_over_selected": float(b_mu),
        "baseline_std_over_selected": float(b_sd),
        "rollout_exec_avg_emed_paper_over_selected": float(re_mu),
        "rollout_exec_std_over_selected": float(re_sd),
        "rollout_avg_mean_med_over_selected": float(rm_mu),
        "rollout_std_mean_med_over_selected": float(rm_sd),
        "rollout_avg_trigger_rate_over_selected": float(rt_mu),
        "rollout_std_trigger_rate_over_selected": float(rt_sd),
        "checkpoint_used": str(ckpt),
        "map_bank_used": str(map_bank),
        "selected_seeds_csv": str(seeds_csv),
    }
    with open(out_root / "compare_overall.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print("\n=== strict same-mapbank fincompare done ===")
    print("output_dir:", out_root)
    print("map_hash_match_rate:", summary["map_hash_match_rate"])
    print(
        "baseline eMED:",
        f"{summary['baseline_avg_emed_paper_over_selected']:.6f} ± {summary['baseline_std_over_selected']:.6f}",
    )
    print(
        "rollout exec-eMED:",
        f"{summary['rollout_exec_avg_emed_paper_over_selected']:.6f} ± {summary['rollout_exec_std_over_selected']:.6f}",
    )
    print(
        "rollout mean_MED:",
        f"{summary['rollout_avg_mean_med_over_selected']:.6f} ± {summary['rollout_std_mean_med_over_selected']:.6f}",
    )
    print(
        "rollout trigger_rate:",
        f"{summary['rollout_avg_trigger_rate_over_selected']:.6f} ± {summary['rollout_std_trigger_rate_over_selected']:.6f}",
    )


if __name__ == "__main__":
    main()
