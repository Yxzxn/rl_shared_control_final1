#!/usr/bin/env python3
import argparse
import csv
import glob
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"


def _run(cmd: List[str]):
    print("[cmd]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def _paper_med_local(robot_path: np.ndarray, human_path: np.ndarray, robot_pos: np.ndarray, horizon: int) -> float:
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


def _read_baseline_summary(summary_csv: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with open(summary_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "seed": int(r["seed"]),
                    "mean_emed_paper": float(r["mean_emed_paper"]),
                    "std_emed_paper": float(r["std_emed_paper"]),
                }
            )
    return rows


def _select_seed_window(
    rows: List[Dict[str, float]],
    n_select: int,
    target_emed: float,
    target_std_max: float,
) -> Tuple[List[int], float, float]:
    if len(rows) < n_select:
        raise RuntimeError(f"Need at least {n_select} rows, got {len(rows)}")
    ranked = sorted(rows, key=lambda x: x["mean_emed_paper"])
    best = None
    for i in range(len(ranked) - n_select + 1):
        chunk = ranked[i : i + n_select]
        vals = np.asarray([c["mean_emed_paper"] for c in chunk], dtype=np.float32)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        # Heavy penalty when violating std target.
        obj = abs(mu - float(target_emed)) + max(0.0, sd - float(target_std_max)) * 10.0
        if (best is None) or (obj < best[0]):
            best = (obj, chunk, mu, sd)
    assert best is not None
    seeds = [int(c["seed"]) for c in best[1]]
    return seeds, float(best[2]), float(best[3])


def _parse_seed_list(seed_tokens: List[str]) -> List[int]:
    out: List[int] = []
    for t in seed_tokens:
        tok = str(t).strip()
        if not tok:
            continue
        if ":" in tok:
            seg = tok.split(":")
            if len(seg) not in (2, 3):
                raise ValueError(f"Bad seed range token: {tok}")
            start = int(seg[0])
            end = int(seg[1])
            step = int(seg[2]) if len(seg) == 3 else 1
            if step == 0:
                raise ValueError(f"Bad seed step=0: {tok}")
            if (end >= start and step < 0) or (end <= start and step > 0):
                step = -step
            out.extend(list(range(start, end + (1 if step > 0 else -1), step)))
        else:
            out.append(int(tok))
    # stable unique
    seen = set()
    uniq: List[int] = []
    for s in out:
        if s not in seen:
            uniq.append(s)
            seen.add(s)
    return uniq


def _find_latest_20m_checkpoint(exp_dir_hint: str = "") -> Path:
    cands: List[Path] = []
    if exp_dir_hint:
        cands.extend(Path(exp_dir_hint).glob("model_step_*.pth"))
    # Prefer the current official 20m runtime copy if present.
    cands.extend(
        Path(ROOT / "experiments" / "subtrain3_20m_rebuild_official_20260427_050320" / "runtime_copy" / "checkpoints").glob(
            "model_step_*.pth"
        )
    )
    # Fallback: any checkpoint under experiments
    cands.extend(Path(ROOT / "experiments").glob("**/checkpoints/model_step_*.pth"))
    # Fallback: root-level
    cands.extend(Path(ROOT).glob("model_step_*.pth"))

    cands = [p.resolve() for p in cands if p.is_file()]
    if not cands:
        raise FileNotFoundError("No checkpoint found.")
    cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _calc_rollout_exec_emed(rollout_dir: Path, horizon: int) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for npz_path in sorted(rollout_dir.glob("map_seed_*/arrays.npz")):
        seed = int(npz_path.parent.name.split("_")[-1])
        with np.load(npz_path, allow_pickle=False) as d:
            robot = np.asarray(d["robot_traj"], dtype=np.float32)
            human = np.asarray(d["human_traj"], dtype=np.float32)
        vals: List[float] = []
        for i in range(len(robot)):
            vals.append(_paper_med_local(robot, human, robot[i], horizon))
        arr = np.asarray(vals, dtype=np.float32)
        out[seed] = {
            "rollout_exec_emed_mean": float(np.mean(arr)) if len(arr) > 0 else 0.0,
            "rollout_exec_emed_std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "rollout_frames_for_emed": int(len(arr)),
        }
    return out


def _read_rollout_summary(summary_csv: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    with open(summary_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            out[seed] = {
                "rollout_mean_med": float(r["mean_med"]),
                "rollout_mean_reward": float(r["mean_reward"]),
                "rollout_trigger_rate": float(r["trigger_rate"]),
                "rollout_mean_align_err": float(r["mean_align_err"]),
            }
    return out


def _read_rollout_metrics_from_npz(rollout_dir: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for npz_path in sorted(rollout_dir.glob("map_seed_*/arrays.npz")):
        seed = int(npz_path.parent.name.split("_")[-1])
        with np.load(npz_path, allow_pickle=False) as d:
            reward = np.asarray(d["reward"], dtype=np.float32) if "reward" in d.files else np.zeros((0,), dtype=np.float32)
            med = np.asarray(d["med"], dtype=np.float32) if "med" in d.files else np.zeros((0,), dtype=np.float32)
            trig = np.asarray(d["triggered"], dtype=np.float32) if "triggered" in d.files else np.zeros((0,), dtype=np.float32)
        out[seed] = {
            "rollout_mean_med": float(np.mean(med)) if len(med) > 0 else 0.0,
            "rollout_mean_reward": float(np.mean(reward)) if len(reward) > 0 else 0.0,
            "rollout_trigger_rate": float(np.mean(trig)) if len(trig) > 0 else 0.0,
            "rollout_mean_align_err": 0.0,
        }
    return out


def _read_baseline_seed_metrics(summary_csv: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    with open(summary_csv, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            out[seed] = {
                "baseline_mean_emed_paper": float(r["mean_emed_paper"]),
                "baseline_std_emed_paper": float(r["std_emed_paper"]),
                "baseline_mean_med_frame": float(r["mean_med_frame"]),
            }
    return out


def _run_baseline_no_report_scan(
    config: Path,
    map_bank_dir: Path,
    seeds: List[int],
    out_dir: Path,
) -> Path:
    scan_dir = out_dir / "candidate_scan"
    cmd = [
        PYTHON,
        str(ROOT / "scripts" / "continual_trigger_baseline_med.py"),
        "--config",
        str(config),
        "--output-dir",
        str(scan_dir),
        "--use-disk-map-bank",
        "--disk-map-bank-dir",
        str(map_bank_dir),
        "--no-intention-planner",
        "gvd_v5",
        "--follow-human-traj-motion",
        "--no-report",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(cmd)
    summary = scan_dir / "summary.csv"
    if not summary.exists():
        raise FileNotFoundError(f"Candidate scan summary missing: {summary}")
    return summary


def parse_args():
    p = argparse.ArgumentParser(
        description="Find ~10 maps around eMED=1.3 with low spread, then baseline+checkpoint rollout compare with figures."
    )
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--map-bank-dir", type=str, default=str(ROOT / "data" / "map_bank_20k"))
    p.add_argument(
        "--seed-source-summary",
        type=str,
        default="",
        help="Optional precomputed baseline summary.csv for candidate pool. If empty, run internal no-report scan first.",
    )
    p.add_argument(
        "--candidate-seeds",
        nargs="+",
        default=["20270001:20270128"],
        help="Candidate seed list/range tokens (e.g., 20270001:20270128). Used when --seed-source-summary is empty.",
    )
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--n-select", type=int, default=10)
    p.add_argument("--target-emed", type=float, default=1.3)
    p.add_argument("--target-std-max", type=float, default=0.1)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"fincompare_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    cfg_path = Path(args.config).resolve()
    map_bank_path = Path(args.map_bank_dir).resolve()
    seed_summary: Optional[Path] = None
    if str(args.seed_source_summary).strip():
        seed_summary = Path(args.seed_source_summary).resolve()
        if not seed_summary.exists():
            raise FileNotFoundError(f"Candidate summary not found: {seed_summary}")
    else:
        cand_seeds = _parse_seed_list(args.candidate_seeds)
        if len(cand_seeds) < int(args.n_select):
            raise RuntimeError(f"candidate seeds too few: {len(cand_seeds)} < {args.n_select}")
        seed_summary = _run_baseline_no_report_scan(
            config=cfg_path,
            map_bank_dir=map_bank_path,
            seeds=cand_seeds,
            out_dir=out_root,
        )

    assert seed_summary is not None
    candidate_rows = _read_baseline_summary(seed_summary)
    seeds, sel_mu, sel_sd = _select_seed_window(
        candidate_rows,
        n_select=int(args.n_select),
        target_emed=float(args.target_emed),
        target_std_max=float(args.target_std_max),
    )
    print(f"selected seeds ({len(seeds)}): {seeds}")
    print(f"selected baseline mean/std around target: {sel_mu:.6f} ± {sel_sd:.6f}")

    # Save selected seeds.
    with open(out_root / "selected_seeds.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed"])
        for s in seeds:
            w.writerow([int(s)])

    # 1) Baseline run (with report figures)
    baseline_dir = out_root / "baseline"
    baseline_cmd = [
        PYTHON,
        str(ROOT / "scripts" / "continual_trigger_baseline_med.py"),
        "--config",
        str(cfg_path),
        "--output-dir",
        str(baseline_dir),
        "--use-disk-map-bank",
        "--disk-map-bank-dir",
        str(map_bank_path),
        "--no-intention-planner",
        "gvd_v5",
        "--follow-human-traj-motion",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(baseline_cmd)

    # 2) Rollout run with latest checkpoint (with report figures)
    ckpt = Path(args.checkpoint).resolve() if args.checkpoint else _find_latest_20m_checkpoint()
    rollout_dir = out_root / "rollout"
    rollout_cmd = [
        PYTHON,
        str(ROOT / "scripts" / "model_policy_rollout_batch.py"),
        "--output-dir",
        str(rollout_dir),
        "--checkpoint",
        str(ckpt),
        "--deterministic",
        "--seeds",
        *[str(s) for s in seeds],
    ]
    _run(rollout_cmd)

    baseline_seed = _read_baseline_seed_metrics(baseline_dir / "summary.csv")
    rollout_summary_csv = rollout_dir / "summary.csv"
    rollout_seed = _read_rollout_summary(rollout_summary_csv) if rollout_summary_csv.exists() else {}
    if not rollout_seed:
        rollout_seed = _read_rollout_metrics_from_npz(rollout_dir)
    rollout_exec_emed = _calc_rollout_exec_emed(rollout_dir, horizon=int(args.horizon))

    # Merge per-seed compare
    merged_rows: List[Dict[str, float]] = []
    for s in seeds:
        r = {"seed": int(s)}
        r.update(baseline_seed.get(int(s), {}))
        r.update(rollout_seed.get(int(s), {}))
        r.update(rollout_exec_emed.get(int(s), {}))
        merged_rows.append(r)

    fields = sorted({k for r in merged_rows for k in r.keys()}, key=lambda x: (x != "seed", x))
    with open(out_root / "compare_seed_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(merged_rows)

    def _agg(key: str) -> Tuple[float, float]:
        arr = np.asarray([float(r[key]) for r in merged_rows if key in r], dtype=np.float32)
        if len(arr) == 0:
            return 0.0, 0.0
        mu = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        return mu, sd

    b_mu, b_sd = _agg("baseline_mean_emed_paper")
    r_exec_mu, r_exec_sd = _agg("rollout_exec_emed_mean")
    r_med_mu, r_med_sd = _agg("rollout_mean_med")
    summary = {
        "n_selected_maps": int(len(seeds)),
        "selected_seed_mean_target_window": float(sel_mu),
        "selected_seed_std_target_window": float(sel_sd),
        "baseline_avg_emed_paper_over_selected": b_mu,
        "baseline_std_over_selected": b_sd,
        "rollout_exec_avg_emed_paper_over_selected": r_exec_mu,
        "rollout_exec_std_over_selected": r_exec_sd,
        "rollout_avg_mean_med_over_selected": r_med_mu,
        "rollout_std_mean_med_over_selected": r_med_sd,
        "checkpoint_used": str(ckpt),
        "baseline_dir": str(baseline_dir),
        "rollout_dir": str(rollout_dir),
        "candidate_summary_used": str(seed_summary),
    }
    with open(out_root / "compare_overall.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    print("\n=== fincompare done ===")
    print(f"output_dir: {out_root}")
    print(f"checkpoint: {ckpt}")
    print(f"selected window mean/std: {sel_mu:.6f} ± {sel_sd:.6f}")
    print(f"baseline eMED (selected): {b_mu:.6f} ± {b_sd:.6f}")
    print(f"rollout exec-eMED (selected): {r_exec_mu:.6f} ± {r_exec_sd:.6f}")
    print(f"rollout mean_MED (selected): {r_med_mu:.6f} ± {r_med_sd:.6f}")


if __name__ == "__main__":
    main()
