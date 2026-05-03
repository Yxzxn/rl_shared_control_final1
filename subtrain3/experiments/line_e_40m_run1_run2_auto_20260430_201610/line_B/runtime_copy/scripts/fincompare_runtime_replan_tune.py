#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _read_selected_seeds(path: Path) -> List[int]:
    out: List[int] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append(int(r["seed"]))
    return out


def _read_compare_overall(path: Path) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        r = next(csv.DictReader(f))
    out: Dict[str, float] = {}
    for k, v in r.items():
        try:
            out[k] = float(v)
        except Exception:
            pass
    return out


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


def _patch_replanning(path: Path, profile: str) -> Dict[str, float]:
    text = path.read_text(encoding="utf-8")

    # keep method unchanged: only tune weights/thresholds to reduce micro-arcs.
    if profile == "v2_stronger_natural":
        replacements = {
            "_RIDGE_SNAP_W_VORO": "0.95",
            "_ENTRY_BLEND_POINTS": "14",
            "_ENTRY_BLEND_TURN_DEG": "18.0",
            "_TURN_SMOOTH_PASSES": "4",
            "_TURN_SMOOTH_TURN_DEG": "45.0",
            "_TURN_SMOOTH_W_VORO": "0.25",
            "_CURVE_SMOOTH_PASSES": "7",
            "_CURVE_SMOOTH_HEAD_SKIP": "6",
            "_CURVE_SMOOTH_W_VORO": "0.22",
            "_NARROW_MID_W_VORO": "0.70",
            "_POT_TRACE_W_TURN": "0.80",
            "_PATH2_CANONICAL_TAIL_SMOOTH_PASSES": "4",
        }
        entry_w = ("0.9", "1.0", "1.1", "0.55")
        tail_w = ("0.70", "1.05")
    else:
        replacements = {
            "_RIDGE_SNAP_W_VORO": "1.45",
            "_ENTRY_BLEND_POINTS": "10",
            "_ENTRY_BLEND_TURN_DEG": "22.0",
            "_TURN_SMOOTH_PASSES": "3",
            "_TURN_SMOOTH_TURN_DEG": "55.0",
            "_TURN_SMOOTH_W_VORO": "0.45",
            "_CURVE_SMOOTH_PASSES": "5",
            "_CURVE_SMOOTH_W_VORO": "0.35",
            "_NARROW_MID_W_VORO": "1.10",
            "_POT_TRACE_W_TURN": "0.55",
            "_PATH2_CANONICAL_TAIL_SMOOTH_PASSES": "3",
        }
        entry_w = ("1.4", "0.9", "1.0", "0.45")
        tail_w = ("0.95", "0.95")

    for key, val in replacements.items():
        text = re.sub(rf"^{re.escape(key)}\s*=\s*.*$", f"{key} = {val}", text, flags=re.MULTILINE)

    # local projection weights inside entry/tail smoothing blocks
    text = text.replace("w_voro=2.8,", f"w_voro={entry_w[0]},")
    text = text.replace("w_clear=0.6,", f"w_clear={entry_w[1]},")
    text = text.replace("w_target=0.9,", f"w_target={entry_w[2]},")
    text = text.replace("w_ref=0.25,", f"w_ref={entry_w[3]},")
    text = text.replace("w_voro=1.35,", f"w_voro={tail_w[0]},")
    text = text.replace("w_clear=0.85,", f"w_clear={tail_w[1]},")

    path.write_text(text, encoding="utf-8")
    return {k: float(v) if v.replace(".", "", 1).isdigit() else v for k, v in replacements.items()}


def _run(cmd: List[str], cwd: Path):
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _collect_rollout_metrics(rollout_dir: Path, seeds: List[int]) -> Dict[str, float]:
    rows = []
    for s in seeds:
        npz = rollout_dir / f"map_seed_{s}" / "arrays.npz"
        if not npz.exists():
            continue
        with np.load(npz, allow_pickle=False) as d:
            robot = np.asarray(d["robot_traj"], dtype=np.float32)
            human = np.asarray(d["human_traj"], dtype=np.float32)
            med = np.asarray(d["med"], dtype=np.float32)
            rew = np.asarray(d["reward"], dtype=np.float32)
            trig = np.asarray(d["triggered"], dtype=np.float32)
        vals = np.asarray([_paper_med_local(robot, human, robot[i], 100) for i in range(len(robot))], dtype=np.float32)
        rows.append(
            {
                "seed": s,
                "rollout_exec_emed_mean": float(np.mean(vals)) if len(vals) else 0.0,
                "rollout_mean_med": float(np.mean(med)) if len(med) else 0.0,
                "rollout_mean_reward": float(np.mean(rew)) if len(rew) else 0.0,
                "rollout_trigger_rate": float(np.mean(trig)) if len(trig) else 0.0,
            }
        )

    if not rows:
        raise RuntimeError("No rollout rows collected.")

    def _mean_std(k: str):
        arr = np.asarray([r[k] for r in rows], dtype=np.float32)
        return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)

    em_mu, em_sd = _mean_std("rollout_exec_emed_mean")
    tr_mu, tr_sd = _mean_std("rollout_trigger_rate")
    md_mu, md_sd = _mean_std("rollout_mean_med")
    rw_mu, rw_sd = _mean_std("rollout_mean_reward")
    return {
        "n_maps": float(len(rows)),
        "rollout_exec_avg_emed_paper_over_selected": em_mu,
        "rollout_exec_std_over_selected": em_sd,
        "rollout_avg_trigger_rate_over_selected": tr_mu,
        "rollout_std_trigger_rate_over_selected": tr_sd,
        "rollout_avg_mean_med_over_selected": md_mu,
        "rollout_std_mean_med_over_selected": md_sd,
        "rollout_avg_mean_reward_over_selected": rw_mu,
        "rollout_std_mean_reward_over_selected": rw_sd,
    }


def parse_args():
    p = argparse.ArgumentParser(description="Non-invasive runtime tuning for replanning + fincompare-style metrics.")
    p.add_argument(
        "--base-fincompare-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "fincompare_20260427_final"),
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
    p.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "diagnostics"),
    )
    p.add_argument(
        "--profile",
        type=str,
        default="v2_stronger_natural",
        choices=["v1_mild", "v2_stronger_natural"],
    )
    return p.parse_args()


def main():
    args = parse_args()
    base_dir = Path(args.base_fincompare_dir).resolve()
    if not base_dir.exists():
        raise FileNotFoundError(f"base fincompare dir missing: {base_dir}")
    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint missing: {ckpt}")

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.output_root).resolve() / f"fincompare_runtime_replan_tune_{ts}"
    runtime = out_root / "runtime_copy"
    rollout_out = out_root / "rollout_tuned"
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = _read_selected_seeds(base_dir / "selected_seeds.csv")
    ref_overall = _read_compare_overall(base_dir / "compare_overall.csv")

    _copy_runtime_tree(runtime)
    patched = _patch_replanning(runtime / "planner" / "replanning.py", profile=str(args.profile))

    cmd = [
        PYTHON,
        str(runtime / "scripts" / "model_policy_rollout_batch.py"),
        "--output-dir",
        str(rollout_out),
        "--checkpoint",
        str(ckpt),
        "--deterministic",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(cmd, cwd=runtime)

    tuned = _collect_rollout_metrics(rollout_out, seeds)
    summary = {
        "reference_rollout_exec_emed": ref_overall.get("rollout_exec_avg_emed_paper_over_selected", float("nan")),
        "reference_rollout_trigger_rate": ref_overall.get("rollout_avg_trigger_rate_over_selected", float("nan")),
        "tuned_rollout_exec_emed": tuned["rollout_exec_avg_emed_paper_over_selected"],
        "tuned_rollout_trigger_rate": tuned["rollout_avg_trigger_rate_over_selected"],
        "delta_emed": tuned["rollout_exec_avg_emed_paper_over_selected"]
        - ref_overall.get("rollout_exec_avg_emed_paper_over_selected", 0.0),
        "delta_trigger_rate": tuned["rollout_avg_trigger_rate_over_selected"]
        - ref_overall.get("rollout_avg_trigger_rate_over_selected", 0.0),
    }

    with open(out_root / "tune_constants.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "value"])
        w.writerow(["profile", str(args.profile)])
        for k, v in sorted(patched.items()):
            w.writerow([k, v])

    with open(out_root / "tuned_rollout_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tuned.keys()))
        w.writeheader()
        w.writerow(tuned)

    with open(out_root / "compare_vs_reference.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print("\n=== runtime tune done ===")
    print("output_root:", out_root)
    print("delta_emed:", summary["delta_emed"])
    print("delta_trigger_rate:", summary["delta_trigger_rate"])


if __name__ == "__main__":
    main()
