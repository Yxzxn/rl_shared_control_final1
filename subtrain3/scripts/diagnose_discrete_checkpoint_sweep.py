#!/usr/bin/env python3
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import json
import math
import random
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

CKPT_RE = re.compile(r"model_step_(\d+)\.pth$")
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from model.network import SharedControlNet


@dataclass
class CkptMatch:
    requested_step: int
    actual_step: int
    path: Path


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Discrete-head checkpoint sweep diagnosis (read-only eval).")
    p.add_argument("--runtime-dir", required=True)
    p.add_argument("--map-bank-dir", required=True)
    p.add_argument("--checkpoints", nargs="+", type=int, required=True)
    p.add_argument("--num-eval-maps", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260503)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--_single", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args()


def _collect_checkpoints(runtime_dir: Path) -> List[Tuple[int, Path]]:
    ckpt_dir = runtime_dir / "checkpoints"
    out: List[Tuple[int, Path]] = []
    for p in sorted(glob.glob(str(ckpt_dir / "model_step_*.pth"))):
        m = CKPT_RE.search(p)
        if m:
            out.append((int(m.group(1)), Path(p)))
    return out


def _nearest_ckpt(available: List[Tuple[int, Path]], req: int) -> CkptMatch:
    if not available:
        raise RuntimeError("No model_step_*.pth found under runtime/checkpoints")
    step, path = min(available, key=lambda x: abs(x[0] - req))
    return CkptMatch(requested_step=req, actual_step=step, path=path)


def _load_cfg(runtime_dir: Path) -> dict:
    with open(runtime_dir / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_bank_indices(bank_dir: Path, num_eval_maps: int, seed: int) -> List[int]:
    with open(bank_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    total = int(meta.get("total", meta.get("total_maps", 0)) or 0)
    if total <= 0:
        shards = meta.get("shards", [])
        total = int(sum(int(s.get("count", 0)) for s in shards))
    if total <= 0:
        raise RuntimeError(f"empty map bank: {bank_dir}")
    rng = np.random.default_rng(seed)
    all_idx = np.arange(total, dtype=np.int64)
    rng.shuffle(all_idx)
    k = min(int(num_eval_maps), total)
    return [int(x) for x in all_idx[:k]]


def _load_samples_by_global_indices(bank_dir: Path, target_indices: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
    with open(bank_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    target = sorted(set(int(x) for x in target_indices))
    target_set = set(target)

    out: Dict[int, Dict[str, np.ndarray]] = {}
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in target if cursor <= g < (cursor + cnt)]
        if not local:
            cursor += cnt
            continue
        shard_path = bank_dir / str(s.get("file"))
        with np.load(shard_path, allow_pickle=False) as d:
            maps = np.asarray(d["maps"], dtype=np.uint8)
            inflated = np.asarray(d["inflated_maps"], dtype=np.uint8)
            traj_concat = np.asarray(d["human_traj_concat"], dtype=np.float32)
            traj_offsets = np.asarray(d["human_traj_offsets"], dtype=np.int64)
            traj_lengths = np.asarray(d["human_traj_lengths"], dtype=np.int64)
            for li in local:
                gi = int(cursor + li)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off: off + ln], dtype=np.float32)
                out[gi] = {
                    "map": np.asarray(maps[li], dtype=np.uint8).copy(),
                    "inflated_map": np.asarray(inflated[li], dtype=np.uint8).copy(),
                    "human_traj": tr.copy(),
                }
        cursor += cnt

    miss = sorted(target_set - set(out.keys()))
    if miss:
        raise RuntimeError(f"Missing global_idx in map bank: {miss[:8]} (total {len(miss)})")
    return out


def _inject_sample_and_reset(env: SharedEnv, sample: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    env.use_disk_map_bank = False
    env.map_pool = [{
        "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
        "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
        "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
    }]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    return env.reset()


def _build_policy(cfg: dict, ckpt_path: Path, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=int(cfg["env"]["H_h"]), plan_len=int(cfg["env"]["H_r"]))
    net.to(device)
    state = torch.load(str(ckpt_path), map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    return net


def _policy_forward(net: SharedControlNet, state_map: np.ndarray, state_vec: np.ndarray, device: torch.device) -> Dict[str, float]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        p_replan = float(probs[1].item())
        ent = torch.distributions.Categorical(logits=logits).entropy().squeeze(0)
        # deterministic continuous head: mapped means
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        hr = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        h = float(torch.clamp(hr[0], 0.5, 5.0).item())
        r = float(torch.clamp(hr[1], 0.1, 3.5).item())
    angle = float(2.0 * math.degrees(math.atan2(max(r, 1e-8), max(h, 1e-8))))
    return {
        "prob_replan": p_replan,
        "entropy_d": float(ent.item()),
        "h_pred": h,
        "r_pred": r,
        "angle_pred": angle,
    }


def _write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _safe_mean(xs: List[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def _safe_std(xs: List[float]) -> float:
    return float(np.std(xs)) if len(xs) > 1 else 0.0


def _plot_series(summary_rows: List[dict], key: str, out_png: Path, title: str):
    xs = [int(r["checkpoint_actual_step"]) for r in summary_rows]
    ys = [float(r[key]) for r in summary_rows]
    plt.figure(figsize=(9, 4))
    plt.plot(xs, ys, marker="o", linewidth=1.6)
    plt.title(title)
    plt.xlabel("checkpoint actual step")
    plt.ylabel(key)
    plt.grid(alpha=0.25)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close()


def _dry_run(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir).resolve()
    map_bank_dir = Path(args.map_bank_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    available = _collect_checkpoints(runtime_dir)
    matches = [_nearest_ckpt(available, r) for r in args.checkpoints]

    planned_reads = [
        str(runtime_dir / "config.yaml"),
        str(runtime_dir / "train.py"),
        str(runtime_dir / "model" / "network.py"),
        str(runtime_dir / "model" / "hppo.py"),
        str(runtime_dir / "env" / "shared_env.py"),
        str(map_bank_dir),
    ] + [str(m.path) for m in matches]

    planned_writes = [
        str(output_dir / "per_decision.csv"),
        str(output_dir / "summary.csv"),
        str(output_dir / "checkpoint_sweep_replan_ratio.png"),
        str(output_dir / "checkpoint_sweep_prob_replan.png"),
        str(output_dir / "checkpoint_sweep_entropy_d.png"),
        str(output_dir / "checkpoint_sweep_eMED.png"),
        str(output_dir / "checkpoint_sweep_angle.png"),
        str(output_dir / "summary_notes.txt"),
    ]

    print("[dry-run] diagnose_discrete_checkpoint_sweep")
    print(json.dumps(
        {
            "runtime_dir": str(runtime_dir),
            "map_bank_dir": str(map_bank_dir),
            "num_eval_maps": int(args.num_eval_maps),
            "seed": int(args.seed),
            "output_dir": str(output_dir),
            "checkpoint_matches": [
                {
                    "requested_step": m.requested_step,
                    "actual_step": m.actual_step,
                    "checkpoint_path": str(m.path),
                }
                for m in matches
            ],
            "will_read": planned_reads,
            "will_write": planned_writes,
            "note": "dry-run does not execute evaluation",
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


def _run(args: argparse.Namespace) -> int:
    runtime_dir = Path(args.runtime_dir).resolve()
    map_bank_dir = Path(args.map_bank_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    cfg = _load_cfg(runtime_dir)
    decision_interval = max(1, int(round(float(cfg["env"].get("T_decision", 0.5)) / max(float(cfg["env"].get("delta_t", 0.1)), 1e-6))))
    available = _collect_checkpoints(runtime_dir)
    matches = [_nearest_ckpt(available, r) for r in args.checkpoints]

    # Parallel orchestration by checkpoint via self-subprocess (safe, read-only).
    workers = max(1, int(args.workers))
    if (not args._single) and workers > 1 and len(matches) > 1:
        parts_dir = output_dir / "_parts"
        parts_dir.mkdir(parents=True, exist_ok=False)

        def _launch_one(req_step: int) -> Tuple[int, int, str]:
            sub_out = parts_dir / f"ckpt_{req_step}"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--runtime-dir", str(runtime_dir),
                "--map-bank-dir", str(map_bank_dir),
                "--checkpoints", str(req_step),
                "--num-eval-maps", str(int(args.num_eval_maps)),
                "--seed", str(int(args.seed)),
                "--output-dir", str(sub_out),
                "--workers", "1",
                "--_single",
            ]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return req_step, p.returncode, p.stdout

        failures: List[Tuple[int, int, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(matches))) as ex:
            futs = [ex.submit(_launch_one, int(m.requested_step)) for m in matches]
            for f in concurrent.futures.as_completed(futs):
                req, rc, out = f.result()
                if rc != 0:
                    failures.append((req, rc, out))

        if failures:
            bad = failures[0]
            raise RuntimeError(f"subprocess worker failed for checkpoint={bad[0]} rc={bad[1]}\n{bad[2]}")

        # Merge child outputs.
        per_rows: List[dict] = []
        summary_rows: List[dict] = []
        per_fields = [
            "policy_mode",
            "map_id",
            "episode_id",
            "decision_idx",
            "checkpoint_requested_step",
            "checkpoint_actual_step",
            "prob_replan",
            "sampled_action_d",
            "deterministic_action_d",
            "can_replan",
            "entropy_d",
            "h_pred",
            "r_pred",
            "angle_pred",
            "paper_path_eMED",
            "r_task",
            "reward",
            "replan_success",
            "invalid_trigger",
        ]
        sum_fields = [
            "checkpoint_requested_step",
            "checkpoint_actual_step",
            "deterministic_replan_ratio",
            "stochastic_replan_ratio",
            "mean_prob_replan",
            "prob_replan_std",
            "trigger_given_can",
            "entropy_d_mean",
            "paper_path_eMED_mean",
            "angle_trig_mean",
            "h_mean",
            "r_mean",
            "sampled_vs_deterministic_gap",
        ]
        for m in matches:
            sub = parts_dir / f"ckpt_{int(m.requested_step)}"
            with open(sub / "summary.csv", "r", encoding="utf-8", newline="") as f:
                rr = list(csv.DictReader(f))
                if rr:
                    summary_rows.append(rr[0])
            with open(sub / "per_decision.csv", "r", encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    per_rows.append(r)

        summary_rows.sort(key=lambda r: int(float(r["checkpoint_actual_step"])))
        _write_csv(output_dir / "per_decision.csv", per_rows, per_fields)
        _write_csv(output_dir / "summary.csv", summary_rows, sum_fields)

        _plot_series(summary_rows, "deterministic_replan_ratio", output_dir / "checkpoint_sweep_replan_ratio.png", "deterministic replan ratio")
        _plot_series(summary_rows, "mean_prob_replan", output_dir / "checkpoint_sweep_prob_replan.png", "mean prob replan")
        _plot_series(summary_rows, "entropy_d_mean", output_dir / "checkpoint_sweep_entropy_d.png", "entropy_d mean")
        _plot_series(summary_rows, "paper_path_eMED_mean", output_dir / "checkpoint_sweep_eMED.png", "paper path eMED mean")
        _plot_series(summary_rows, "angle_trig_mean", output_dir / "checkpoint_sweep_angle.png", "angle trig mean")

        notes = [
            "A. If 8.35M / 18.7M / 24.3M also show higher mean_prob_replan and deterministic_replan_ratio on fixed maps, peak is true policy drift.",
            "B. If fixed-set peak disappears, training log peak is likely sampling distribution drift.",
            "C. If deterministic is stable but stochastic is high, issue is mainly discrete entropy/sampling noise.",
        ]
        (output_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

        print(json.dumps({
            "ok": True,
            "parallel_workers": int(min(workers, len(matches))),
            "output_dir": str(output_dir),
            "summary_csv": str(output_dir / "summary.csv"),
            "per_decision_csv": str(output_dir / "per_decision.csv"),
            "rows_per_decision": len(per_rows),
            "rows_summary": len(summary_rows),
        }, ensure_ascii=False, indent=2))
        return 0

    map_ids = _load_bank_indices(map_bank_dir, int(args.num_eval_maps), int(args.seed))
    samples = _load_samples_by_global_indices(map_bank_dir, map_ids)

    _set_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    per_rows: List[dict] = []
    summary_rows: List[dict] = []

    for m in matches:
        net = _build_policy(cfg, m.path, device)

        mode_stats: Dict[str, Dict[str, List[float]]] = {
            "deterministic": {k: [] for k in ["triggered", "prob", "can", "ent", "emed", "angle", "h", "r", "invalid"]},
            "stochastic": {k: [] for k in ["triggered", "prob", "can", "ent", "emed", "angle", "h", "r", "invalid"]},
        }

        for mode in ["deterministic", "stochastic"]:
            env = SharedEnv(cfg)
            episode_id = 0
            for gid in map_ids:
                episode_id += 1
                s_map, s_vec = _inject_sample_and_reset(env, samples[gid])
                done = False
                decision_idx = 0
                max_decisions = max(1, int(cfg["env"].get("max_episode_steps", 800)) // decision_interval + 3)

                while (not done) and (decision_idx < max_decisions):
                    po = _policy_forward(net, s_map, s_vec, device)
                    prob = float(po["prob_replan"])
                    action_det = int(prob > 0.5)
                    action_sample = int(np.random.rand() < prob)
                    action_use = action_det if mode == "deterministic" else action_sample
                    h = float(po["h_pred"])
                    r = float(po["r_pred"])

                    s_map, s_vec, reward, done, info, _, _ = env.rollout_decision(
                        action_d=action_use,
                        h=h,
                        r=r,
                        decision_interval=decision_interval,
                        light_inner_reward=False,
                        return_state=True,
                    )

                    can_replan = int(info.get("can_replan", 0))
                    triggered = int(info.get("triggered", 0))
                    invalid = int(info.get("invalid_trigger", 0))
                    replan_success = int((triggered == 1) and (invalid == 0))
                    emed = float(info.get("eMED_paper", 0.0))
                    r_task = float(info.get("r_task", 0.0))

                    per_rows.append({
                        "policy_mode": mode,
                        "map_id": int(gid),
                        "episode_id": int(episode_id),
                        "decision_idx": int(decision_idx),
                        "checkpoint_requested_step": int(m.requested_step),
                        "checkpoint_actual_step": int(m.actual_step),
                        "prob_replan": prob,
                        "sampled_action_d": int(action_sample),
                        "deterministic_action_d": int(action_det),
                        "can_replan": int(can_replan),
                        "entropy_d": float(po["entropy_d"]),
                        "h_pred": h,
                        "r_pred": r,
                        "angle_pred": float(po["angle_pred"]),
                        "paper_path_eMED": emed,
                        "r_task": r_task,
                        "reward": float(reward),
                        "replan_success": int(replan_success),
                        "invalid_trigger": int(invalid),
                    })

                    st = mode_stats[mode]
                    st["triggered"].append(float(triggered))
                    st["prob"].append(prob)
                    st["can"].append(float(can_replan))
                    st["ent"].append(float(po["entropy_d"]))
                    st["emed"].append(emed)
                    st["angle"].append(float(po["angle_pred"]))
                    st["h"].append(h)
                    st["r"].append(r)
                    st["invalid"].append(float(invalid))

                    decision_idx += 1

        det = mode_stats["deterministic"]
        stc = mode_stats["stochastic"]
        det_ratio = _safe_mean(det["triggered"])
        stc_ratio = _safe_mean(stc["triggered"])
        trigger_given_can = float(np.sum(stc["triggered"]) / max(np.sum(stc["can"]), 1e-8))

        summary_rows.append({
            "checkpoint_requested_step": int(m.requested_step),
            "checkpoint_actual_step": int(m.actual_step),
            "deterministic_replan_ratio": det_ratio,
            "stochastic_replan_ratio": stc_ratio,
            "mean_prob_replan": _safe_mean(stc["prob"]),
            "prob_replan_std": _safe_std(stc["prob"]),
            "trigger_given_can": trigger_given_can,
            "entropy_d_mean": _safe_mean(stc["ent"]),
            "paper_path_eMED_mean": _safe_mean(stc["emed"]),
            "angle_trig_mean": _safe_mean(stc["angle"]),
            "h_mean": _safe_mean(stc["h"]),
            "r_mean": _safe_mean(stc["r"]),
            "sampled_vs_deterministic_gap": float(stc_ratio - det_ratio),
        })

    per_fields = [
        "policy_mode",
        "map_id",
        "episode_id",
        "decision_idx",
        "checkpoint_requested_step",
        "checkpoint_actual_step",
        "prob_replan",
        "sampled_action_d",
        "deterministic_action_d",
        "can_replan",
        "entropy_d",
        "h_pred",
        "r_pred",
        "angle_pred",
        "paper_path_eMED",
        "r_task",
        "reward",
        "replan_success",
        "invalid_trigger",
    ]
    _write_csv(output_dir / "per_decision.csv", per_rows, per_fields)

    sum_fields = [
        "checkpoint_requested_step",
        "checkpoint_actual_step",
        "deterministic_replan_ratio",
        "stochastic_replan_ratio",
        "mean_prob_replan",
        "prob_replan_std",
        "trigger_given_can",
        "entropy_d_mean",
        "paper_path_eMED_mean",
        "angle_trig_mean",
        "h_mean",
        "r_mean",
        "sampled_vs_deterministic_gap",
    ]
    _write_csv(output_dir / "summary.csv", summary_rows, sum_fields)

    _plot_series(summary_rows, "deterministic_replan_ratio", output_dir / "checkpoint_sweep_replan_ratio.png", "deterministic replan ratio")
    _plot_series(summary_rows, "mean_prob_replan", output_dir / "checkpoint_sweep_prob_replan.png", "mean prob replan")
    _plot_series(summary_rows, "entropy_d_mean", output_dir / "checkpoint_sweep_entropy_d.png", "entropy_d mean")
    _plot_series(summary_rows, "paper_path_eMED_mean", output_dir / "checkpoint_sweep_eMED.png", "paper path eMED mean")
    _plot_series(summary_rows, "angle_trig_mean", output_dir / "checkpoint_sweep_angle.png", "angle trig mean")

    notes = [
        "A. If 8.35M / 18.7M / 24.3M also show higher mean_prob_replan and deterministic_replan_ratio on fixed maps, peak is true policy drift.",
        "B. If fixed-set peak disappears, training log peak is likely sampling distribution drift.",
        "C. If deterministic is stable but stochastic is high, issue is mainly discrete entropy/sampling noise.",
    ]
    (output_dir / "summary_notes.txt").write_text("\n".join(notes), encoding="utf-8")

    print(json.dumps({
        "ok": True,
        "output_dir": str(output_dir),
        "summary_csv": str(output_dir / "summary.csv"),
        "per_decision_csv": str(output_dir / "per_decision.csv"),
        "rows_per_decision": len(per_rows),
        "rows_summary": len(summary_rows),
    }, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = _parse_args()
    if args.dry_run:
        return _dry_run(args)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
