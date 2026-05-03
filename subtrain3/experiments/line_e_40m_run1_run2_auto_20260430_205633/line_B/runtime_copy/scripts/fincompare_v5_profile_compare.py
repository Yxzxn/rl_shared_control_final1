#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _run(cmd: List[str], cwd: Path):
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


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


def _read_selected_seeds(path: Path) -> List[int]:
    out: List[int] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.append(int(r["seed"]))
    return out


def _read_baseline_summary(path: Path) -> Dict[str, float]:
    vals = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            vals.append(float(r["mean_emed_paper"]))
    arr = np.asarray(vals, dtype=np.float32)
    return {
        "baseline_emed_mean": float(np.mean(arr)) if len(arr) > 0 else float("nan"),
        "baseline_emed_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def _read_rollout_summary(path: Path) -> Dict[str, float]:
    med = []
    trig = []
    reward = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            med.append(float(r["mean_med"]))
            trig.append(float(r["trigger_rate"]))
            reward.append(float(r["mean_reward"]))
    ma = np.asarray(med, dtype=np.float32)
    ta = np.asarray(trig, dtype=np.float32)
    ra = np.asarray(reward, dtype=np.float32)
    return {
        "rollout_mean_med_mean": float(np.mean(ma)) if len(ma) > 0 else float("nan"),
        "rollout_mean_med_std": float(np.std(ma, ddof=1)) if len(ma) > 1 else 0.0,
        "rollout_trigger_rate_mean": float(np.mean(ta)) if len(ta) > 0 else float("nan"),
        "rollout_trigger_rate_std": float(np.std(ta, ddof=1)) if len(ta) > 1 else 0.0,
        "rollout_mean_reward_mean": float(np.mean(ra)) if len(ra) > 0 else float("nan"),
    }


def _profile_path(name: str) -> Optional[Path]:
    if name == "current":
        return None
    mapping = {
        "v5_exact": ROOT / "diagnostics" / "_code_backups" / "replanning_v5_exact_replay_chain16_20260426_0601.py",
        "v5_before_obstacle_label": ROOT / "diagnostics" / "_code_backups" / "replanning_before_obstacle_label_gvd_20260426_035259.py",
    }
    if name not in mapping:
        raise ValueError(f"unknown profile: {name}")
    p = mapping[name]
    if not p.exists():
        raise FileNotFoundError(f"profile file missing: {p}")
    return p


def _compat_patch_replanning(path: Path):
    """
    Make old backup replanning.py compatible with current caller signature at runtime copy.
    """
    txt = path.read_text(encoding="utf-8")
    current_replan = (ROOT / "planner" / "replanning.py").read_text(encoding="utf-8")

    # 1) signature compatibility: add no_intention_planner argument if missing.
    m = re.search(r"def\s+replan_path\s*\((.*?)\):", txt, flags=re.S)
    if m:
        sig = m.group(1)
        if "no_intention_planner" not in sig:
            # insert a trailing arg before the closing `):` without creating `,,`
            new_sig = sig.rstrip()
            if new_sig.endswith(","):
                new_sig = new_sig + "\n    no_intention_planner=\"astar\""
            else:
                new_sig = new_sig + ",\n    no_intention_planner=\"astar\""
            txt = txt[: m.start(1)] + new_sig + txt[m.end(1) :]

    # 2) runtime gvd no-intention behavior for v5 backup:
    #    inject helper if missing and switch intention=None branch to planner_mode dispatch.
    if "def replan_path_no_intention_gvd(" not in txt:
        mm = re.search(r"\ndef\s+replan_path_no_intention_gvd\s*\(.*?\n(?=\ndef\s|\Z)", current_replan, flags=re.S)
        if mm:
            txt = txt.rstrip() + "\n" + mm.group(0).rstrip() + "\n"

    txt = re.sub(
        r"if intention is None:\n\s*path0 = _astar_with_retry\(grid_map, current_pos, final_goal, resolution, astar_max_iter\)\n\s*return _format_result\(path0, path1=path0, path2=None, subgoal=None\)",
        (
            "if intention is None:\n"
            "        planner_mode = str(no_intention_planner).lower().strip()\n"
            "        if planner_mode in (\"gvd\", \"gvd_v5\", \"v5\"):\n"
            "            path0 = replan_path_no_intention_gvd(\n"
            "                grid_map=grid_map,\n"
            "                current_pos=current_pos,\n"
            "                final_goal=final_goal,\n"
            "                resolution=resolution,\n"
            "                astar_max_iter=astar_max_iter,\n"
            "            )\n"
            "        else:\n"
            "            path0 = _astar_with_retry(grid_map, current_pos, final_goal, resolution, astar_max_iter)\n"
            "        return _format_result(path0, path1=path0, path2=None, subgoal=None)"
        ),
        txt,
        flags=re.S,
        count=1,
    )

    path.write_text(txt, encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="Compare current replanner vs v5 backups with fincompare metrics.")
    p.add_argument(
        "--base-fincompare-dir",
        type=str,
        default=str(ROOT / "diagnostics" / "fincompare_20260427_final"),
        help="Use selected_seeds.csv from here.",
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
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "data" / "map_bank_20k"),
    )
    p.add_argument(
        "--profiles",
        nargs="+",
        default=["current", "v5_exact", "v5_before_obstacle_label"],
        help="Profiles to compare: current / v5_exact / v5_before_obstacle_label",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"fincompare_v5_profile_compare_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    base_dir = Path(args.base_fincompare_dir).resolve()
    seeds = _read_selected_seeds(base_dir / "selected_seeds.csv")
    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    map_bank = Path(args.map_bank_dir).resolve()

    rows = []
    for profile in args.profiles:
        print(f"\n=== profile: {profile} ===", flush=True)
        prof_dir = out_root / profile
        runtime = prof_dir / "runtime_copy"
        baseline_out = prof_dir / "baseline"
        rollout_out = prof_dir / "rollout"

        _copy_runtime_tree(runtime)
        src_profile = _profile_path(profile)
        if src_profile is not None:
            shutil.copy2(src_profile, runtime / "planner" / "replanning.py")
            _compat_patch_replanning(runtime / "planner" / "replanning.py")

        baseline_cmd = [
            PYTHON,
            str(runtime / "scripts" / "continual_trigger_baseline_med.py"),
            "--config",
            str(runtime / "config.yaml"),
            "--output-dir",
            str(baseline_out),
            "--use-disk-map-bank",
            "--disk-map-bank-dir",
            str(map_bank),
            "--no-intention-planner",
            "gvd_v5",
            "--follow-human-traj-motion",
            "--seeds",
            *[str(s) for s in seeds],
        ]
        _run(baseline_cmd, cwd=runtime)

        rollout_cmd = [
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
        _run(rollout_cmd, cwd=runtime)

        b = _read_baseline_summary(baseline_out / "summary.csv")
        r = _read_rollout_summary(rollout_out / "summary.csv")
        row = {
            "profile": profile,
            **b,
            **r,
            "gap_baseline_minus_rollout_mean_med": float(b["baseline_emed_mean"] - r["rollout_mean_med_mean"]),
        }
        rows.append(row)

    # deltas against current
    ref = None
    for r in rows:
        if r["profile"] == "current":
            ref = r
            break
    if ref is not None:
        for r in rows:
            r["delta_trigger_rate_vs_current"] = float(r["rollout_trigger_rate_mean"] - ref["rollout_trigger_rate_mean"])
            r["delta_gap_vs_current"] = float(r["gap_baseline_minus_rollout_mean_med"] - ref["gap_baseline_minus_rollout_mean_med"])
    else:
        for r in rows:
            r["delta_trigger_rate_vs_current"] = float("nan")
            r["delta_gap_vs_current"] = float("nan")

    out_csv = out_root / "profile_compare.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== compare done ===")
    print("output_dir:", out_root)
    print("compare_csv:", out_csv)
    for r in rows:
        print(
            f"{r['profile']}: baseline={r['baseline_emed_mean']:.6f}, "
            f"rollout_med={r['rollout_mean_med_mean']:.6f}, "
            f"gap={r['gap_baseline_minus_rollout_mean_med']:.6f}, "
            f"trigger={r['rollout_trigger_rate_mean']:.6f}, "
            f"delta_trigger_vs_current={r['delta_trigger_rate_vs_current']:+.6f}"
        )


if __name__ == "__main__":
    main()
