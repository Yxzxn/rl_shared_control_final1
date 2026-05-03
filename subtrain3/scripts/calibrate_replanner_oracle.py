#!/usr/bin/env python3
import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]  # /.../subtrain3
REPO_ROOT = ROOT.parent  # /.../rl_shared_control_final1
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import env.shared_env as shared_env_module
from env.shared_env import SharedEnv
from planner.intention_domain import get_intention_domain
import planner.replanning_oracle_backup as replanner_oracle

_PAIR_WORKER_CTX: Dict[str, object] = {}


@dataclass
class MapSample:
    global_idx: int
    map_arr: np.ndarray
    inflated_arr: np.ndarray
    human_traj: np.ndarray
    map_sha1: str
    human_sha1: str


def _sha1_bytes(arr: np.ndarray) -> str:
    a = np.asarray(arr)
    return hashlib.sha1(a.tobytes()).hexdigest()


def _set_global_seed(seed: int):
    random.seed(int(seed))
    np.random.seed(int(seed))


def _paper_med_local(
    robot_path: np.ndarray,
    human_path: np.ndarray,
    robot_pos: np.ndarray,
    horizon: int,
) -> float:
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


def _deterministic_pick(total: int, take: int, seed: int) -> List[int]:
    if total <= 0:
        return []
    if take <= 0 or take >= total:
        return list(range(total))
    rng = np.random.default_rng(int(seed))
    idx = np.arange(total, dtype=np.int64)
    rng.shuffle(idx)
    picked = np.sort(idx[: int(take)])
    return [int(x) for x in picked.tolist()]


def _load_samples(bank_dir: Path, take: int, seed: int) -> List[MapSample]:
    meta_path = bank_dir / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    shards = meta.get("shards", [])
    counts = [int(s.get("count", 0)) for s in shards]
    total = int(sum(counts))
    if total <= 0:
        return []
    global_pick = _deterministic_pick(total=total, take=int(take), seed=int(seed))
    pick_set = set(global_pick)

    samples: List[MapSample] = []
    cursor = 0
    for s in shards:
        cnt = int(s.get("count", 0))
        if cnt <= 0:
            continue
        local = [int(g - cursor) for g in global_pick if cursor <= g < (cursor + cnt)]
        if len(local) == 0:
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
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
                m = np.asarray(maps[li], dtype=np.uint8)
                im = np.asarray(inflated[li], dtype=np.uint8)
                gi = int(cursor + li)
                samples.append(
                    MapSample(
                        global_idx=gi,
                        map_arr=m.copy(),
                        inflated_arr=im.copy(),
                        human_traj=tr.copy(),
                        map_sha1=_sha1_bytes(m),
                        human_sha1=_sha1_bytes(tr),
                    )
                )
        cursor += cnt

    samples.sort(key=lambda x: x.global_idx)
    if len(samples) != len(pick_set):
        raise RuntimeError(f"sample load mismatch: requested={len(pick_set)} loaded={len(samples)}")
    return samples


def _resolve_bank_dir(cfg: dict) -> Path:
    env_cfg = cfg.get("env", {})
    bank_dir_cfg = str(env_cfg.get("disk_map_bank_dir", "data/map_bank_20k"))
    p = Path(bank_dir_cfg)
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def _make_env(base_cfg: dict) -> SharedEnv:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("env", {})
    env_cfg = cfg["env"]
    env_cfg["map_pool_size"] = 0
    env_cfg["use_disk_map_bank"] = False
    env_cfg["map_pool_reload_episodes"] = 1
    return SharedEnv(cfg)


def _inject_sample_and_reset(env: SharedEnv, sample: MapSample):
    env.use_disk_map_bank = False
    env.map_pool = [
        {
            "map": np.asarray(sample.map_arr, dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample.inflated_arr, dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample.human_traj, dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    env.reset()


def _smooth_plan_from_result(env: SharedEnv, result) -> Optional[np.ndarray]:
    if result is None:
        return None
    if isinstance(result, dict):
        new_path = result.get("path", None)
        path1 = result.get("path1", None)
        path2 = result.get("path2", None)
        subgoal = result.get("subgoal", None)
    else:
        new_path = result
        path1, path2, subgoal = None, None, None

    if new_path is None or len(new_path) <= 1:
        return None

    if (
        path1 is not None
        and path2 is not None
        and subgoal is not None
        and len(path1) > 1
        and len(path2) > 1
    ):
        sm = env._smooth_two_stage_robot_path(path1, path2, env.robot_pos, subgoal, env.goal_pos)
    else:
        sm = env._smooth_robot_path(new_path, env.robot_pos, env.goal_pos)
    if sm is None or len(sm) <= 1:
        return None
    return np.asarray(sm, dtype=np.float32)


def _plan_with_intention(
    env: SharedEnv,
    intention: dict,
    mode: str,
) -> Optional[np.ndarray]:
    res = replanner_oracle.replan_path(
        env.inflated_map,
        env.robot_pos.copy(),
        env.goal_pos.copy(),
        intention,
        env.res,
        sample_count=int(getattr(env, "replan_sample_count", 24)),
        max_astar_candidates=int(getattr(env, "replan_max_astar_candidates", 16)),
        astar_max_iter=int(getattr(env, "replan_astar_max_iter", 3000)),
        enforce_first_segment_inside=bool(getattr(env, "enforce_first_segment_inside", True)),
        return_segments=True,
        replanner_mode=str(mode),
    )
    return _smooth_plan_from_result(env, res)


def _history_from_human(env: SharedEnv) -> Optional[np.ndarray]:
    htraj = np.asarray(getattr(env, "human_traj", np.zeros((0, 2), dtype=np.float32)), dtype=np.float32)
    if len(htraj) < 2:
        return None
    pos = np.asarray(getattr(env, "robot_pos", np.zeros((2,), dtype=np.float32)), dtype=np.float32)
    kh = int(np.argmin(np.linalg.norm(htraj - pos[None, :], axis=1)))
    hh = int(max(2, int(getattr(env, "H_h", 20))))
    st = max(0, kh - hh + 1)
    hist = htraj[st : kh + 1]
    if len(hist) < 2:
        return None
    return np.asarray(hist, dtype=np.float32)


def _decision_interval(env: SharedEnv) -> int:
    t_dec = float(env.config.get("T_decision", 0.5))
    dt = float(env.config.get("delta_t", 0.1))
    return max(1, int(round(t_dec / max(1e-6, dt))))


def _run_oracle_episode(
    env: SharedEnv,
    sample: MapSample,
    mode: str,
    eps_improve: float,
    fixed_h: float,
    fixed_r: float,
    h_eval: int,
    max_frames: Optional[int],
) -> Dict[str, float]:
    _inject_sample_and_reset(env, sample)
    frame = 0
    done = False
    di = _decision_interval(env)

    decisions = 0
    oracle_triggers = 0
    attempts = 0
    success = 0
    invalid = 0
    emed_before_sum = 0.0
    emed_after_sum = 0.0

    while (not done) and (max_frames is None or frame < int(max_frames)):
        decisions += 1
        pre = _paper_med_local(env.robot_path, env.human_traj, env.robot_pos, int(h_eval))
        emed_before_sum += float(pre)
        after_val = float(pre)

        hist = _history_from_human(env)
        if hist is None or len(hist) < 2:
            invalid += 1
        else:
            attempts += 1
            intention = get_intention_domain(hist, float(fixed_h), float(fixed_r))
            if intention is None:
                invalid += 1
            else:
                p = _plan_with_intention(env, intention, mode=mode)
                if p is None or len(p) <= 1:
                    invalid += 1
                else:
                    success += 1
                    post = _paper_med_local(p, env.human_traj, env.robot_pos, int(h_eval))
                    improve = float(pre - post)
                    if improve > float(eps_improve):
                        env.robot_path = p
                        oracle_triggers += 1
                        after_val = float(post)

        emed_after_sum += float(after_val)

        for _ in range(di):
            if max_frames is not None and frame >= int(max_frames):
                break
            _, _, _, done, _ = env.step(
                0,
                float(fixed_h),
                float(fixed_r),
                return_state=False,
                compute_full_info=False,
            )
            frame += 1
            if done:
                break

    return {
        "decisions": int(decisions),
        "oracle_triggers": int(oracle_triggers),
        "attempts": int(attempts),
        "success": int(success),
        "invalid": int(invalid),
        "emed_before_sum": float(emed_before_sum),
        "emed_after_sum": float(emed_after_sum),
    }


def _aggregate_rows(parts: Iterable[Dict[str, float]]) -> Dict[str, float]:
    agg = {
        "decisions": 0,
        "oracle_triggers": 0,
        "attempts": 0,
        "success": 0,
        "invalid": 0,
        "emed_before_sum": 0.0,
        "emed_after_sum": 0.0,
    }
    for p in parts:
        agg["decisions"] += int(p.get("decisions", 0))
        agg["oracle_triggers"] += int(p.get("oracle_triggers", 0))
        agg["attempts"] += int(p.get("attempts", 0))
        agg["success"] += int(p.get("success", 0))
        agg["invalid"] += int(p.get("invalid", 0))
        agg["emed_before_sum"] += float(p.get("emed_before_sum", 0.0))
        agg["emed_after_sum"] += float(p.get("emed_after_sum", 0.0))
    return agg


def _eval_single_sample_worker(
    sample: MapSample,
    base_cfg: dict,
    mode: str,
    eps_improve: float,
    fixed_h: float,
    fixed_r: float,
    h_eval: int,
    max_frames: Optional[int],
    seed: int,
) -> Dict[str, float]:
    _set_global_seed(int(seed) + int(sample.global_idx))
    shared_env_module.replan_path = replanner_oracle.replan_path
    replanner_oracle.set_default_replanner_mode(mode)
    os.environ["SUBTRAIN3_REPLANNER_MODE"] = str(mode)
    env = _make_env(base_cfg)
    return _run_oracle_episode(
        env=env,
        sample=sample,
        mode=mode,
        eps_improve=float(eps_improve),
        fixed_h=float(fixed_h),
        fixed_r=float(fixed_r),
        h_eval=int(h_eval),
        max_frames=max_frames,
    )


def _evaluate_mode_eps(
    samples: Sequence[MapSample],
    base_cfg: dict,
    mode: str,
    eps_improve: float,
    fixed_h: float,
    fixed_r: float,
    h_eval: int,
    max_frames: Optional[int],
    workers: int,
    seed: int,
    log_progress: bool = True,
) -> Dict[str, float]:
    if int(workers) <= 1:
        shared_env_module.replan_path = replanner_oracle.replan_path
        replanner_oracle.set_default_replanner_mode(mode)
        os.environ["SUBTRAIN3_REPLANNER_MODE"] = str(mode)
        env = _make_env(base_cfg)
        rows = []
        for si, sample in enumerate(samples):
            _set_global_seed(int(seed) + int(sample.global_idx))
            rows.append(
                _run_oracle_episode(
                    env=env,
                    sample=sample,
                    mode=mode,
                    eps_improve=float(eps_improve),
                    fixed_h=float(fixed_h),
                    fixed_r=float(fixed_r),
                    h_eval=int(h_eval),
                    max_frames=max_frames,
                )
            )
            if log_progress and (((si + 1) % 16 == 0) or (si + 1 == len(samples))):
                print(
                    f"[mode={mode} eps={eps_improve:.3f}] progress {si + 1}/{len(samples)}",
                    flush=True,
                )
    else:
        rows = []
        max_workers = max(1, min(int(workers), len(samples)))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [
                ex.submit(
                    _eval_single_sample_worker,
                    sample,
                    base_cfg,
                    mode,
                    float(eps_improve),
                    float(fixed_h),
                    float(fixed_r),
                    int(h_eval),
                    max_frames,
                    int(seed),
                )
                for sample in samples
            ]
            done_n = 0
            for fut in as_completed(futs):
                rows.append(fut.result())
                done_n += 1
                if log_progress and ((done_n % 16 == 0) or (done_n == len(samples))):
                    print(
                        f"[mode={mode} eps={eps_improve:.3f}] progress {done_n}/{len(samples)}",
                        flush=True,
                    )

    agg = _aggregate_rows(rows)
    decisions = int(agg["decisions"])
    attempts = int(agg["attempts"])
    angle_deg = float(math.degrees(2.0 * math.atan2(float(fixed_r), max(1e-6, float(fixed_h)))))
    return {
        "mode": str(mode),
        "eps_improve": float(eps_improve),
        "oracle_replan_ratio": float(agg["oracle_triggers"] / max(1, decisions)),
        "eMED_before": float(agg["emed_before_sum"] / max(1, decisions)),
        "eMED_after": float(agg["emed_after_sum"] / max(1, decisions)),
        "mean_angle_if_fixed_domain": float(angle_deg),
        "replan_success_rate": float(agg["success"] / max(1, attempts)),
        "invalid_rate": float(agg["invalid"] / max(1, decisions)),
        "decisions": int(decisions),
        "attempts": int(attempts),
        "success": int(agg["success"]),
        "invalid": int(agg["invalid"]),
        "oracle_triggers": int(agg["oracle_triggers"]),
    }


def _init_pair_worker_from_disk(
    base_cfg: dict,
    bank_dir: str,
    samples_take: int,
    seed: int,
    fixed_h: float,
    fixed_r: float,
    h_eval: int,
    max_frames: Optional[int],
):
    _PAIR_WORKER_CTX["base_cfg"] = copy.deepcopy(base_cfg)
    _PAIR_WORKER_CTX["fixed_h"] = float(fixed_h)
    _PAIR_WORKER_CTX["fixed_r"] = float(fixed_r)
    _PAIR_WORKER_CTX["h_eval"] = int(h_eval)
    _PAIR_WORKER_CTX["max_frames"] = max_frames
    _PAIR_WORKER_CTX["seed"] = int(seed)
    _PAIR_WORKER_CTX["samples"] = _load_samples(
        bank_dir=Path(bank_dir).resolve(),
        take=int(samples_take),
        seed=int(seed),
    )
    shared_env_module.replan_path = replanner_oracle.replan_path


def _evaluate_mode_eps_pair_worker(mode: str, eps_improve: float) -> Dict[str, float]:
    return _evaluate_mode_eps(
        samples=_PAIR_WORKER_CTX["samples"],
        base_cfg=_PAIR_WORKER_CTX["base_cfg"],
        mode=str(mode),
        eps_improve=float(eps_improve),
        fixed_h=float(_PAIR_WORKER_CTX["fixed_h"]),
        fixed_r=float(_PAIR_WORKER_CTX["fixed_r"]),
        h_eval=int(_PAIR_WORKER_CTX["h_eval"]),
        max_frames=_PAIR_WORKER_CTX["max_frames"],
        workers=1,
        seed=int(_PAIR_WORKER_CTX["seed"]),
        log_progress=False,
    )


def _save_git_diff(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    cmds = [
        (["git", "-C", str(REPO_ROOT), "status", "--short"], "git_status.txt"),
        (["git", "-C", str(REPO_ROOT), "diff"], "git_diff.patch"),
        (["git", "-C", str(REPO_ROOT), "diff", "--cached"], "git_diff_cached.patch"),
        (["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], "git_head.txt"),
    ]
    for cmd, name in cmds:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            text = p.stdout
            if p.stderr:
                text = text + "\n[stderr]\n" + p.stderr
            (out_dir / name).write_text(text, encoding="utf-8")
        except Exception as exc:
            (out_dir / f"{name}.error.txt").write_text(str(exc), encoding="utf-8")


def _plot_curves(rows: Sequence[Dict[str, float]], out_dir: Path):
    os.environ.setdefault("MPLCONFIGDIR", str((out_dir / "mplconfig").resolve()))
    import matplotlib.pyplot as plt

    modes = sorted({str(r["mode"]) for r in rows})
    color_map = {
        "current": "#1f77b4",
        "no_canonical_tail": "#ff7f0e",
        "astar_path2": "#2ca02c",
        "paper_simple": "#d62728",
    }

    def _series(mode: str, key: str) -> Tuple[List[float], List[float]]:
        sub = sorted(
            [r for r in rows if str(r["mode"]) == str(mode)],
            key=lambda x: float(x["eps_improve"]),
        )
        xs = [float(r["eps_improve"]) for r in sub]
        ys = [float(r[key]) for r in sub]
        return xs, ys

    fig = plt.figure(figsize=(8.4, 5.0), dpi=140)
    ax = fig.add_subplot(1, 1, 1)
    for mode in modes:
        xs, ys = _series(mode, "oracle_replan_ratio")
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=mode, color=color_map.get(mode, None))
    ax.axhline(0.30, color="#555555", linestyle="--", linewidth=1.0, label="target=0.30")
    ax.set_xlabel("eps_improve")
    ax.set_ylabel("oracle_replan_ratio")
    ax.set_title("Oracle Replan Ratio vs eps_improve")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "oracle_replan_ratio_vs_eps.png")
    plt.close(fig)

    fig = plt.figure(figsize=(8.4, 5.0), dpi=140)
    ax = fig.add_subplot(1, 1, 1)
    for mode in modes:
        xs, ys = _series(mode, "eMED_after")
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=mode, color=color_map.get(mode, None))
    ax.set_xlabel("eps_improve")
    ax.set_ylabel("eMED_after")
    ax.set_title("eMED_after vs eps_improve")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "emed_after_vs_eps.png")
    plt.close(fig)


def _choose_best_eps(rows: Sequence[Dict[str, float]], target_ratio: float = 0.30) -> Dict[str, Dict[str, float]]:
    by_mode: Dict[str, List[Dict[str, float]]] = {}
    for r in rows:
        by_mode.setdefault(str(r["mode"]), []).append(r)

    best: Dict[str, Dict[str, float]] = {}
    for mode, sub in by_mode.items():
        sub_sorted = sorted(
            sub,
            key=lambda x: (
                abs(float(x["oracle_replan_ratio"]) - float(target_ratio)),
                float(x["eMED_after"]),
                float(x["eps_improve"]),
            ),
        )
        best[mode] = sub_sorted[0]
    return best


def _build_mode_summary(rows: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    best = _choose_best_eps(rows, target_ratio=0.30)
    current_emed = float(best.get("current", {}).get("eMED_after", np.inf))
    emed_tol = max(0.01, 0.02 * current_emed) if np.isfinite(current_emed) else 0.02

    out = []
    for mode in sorted(best.keys()):
        r = best[mode]
        rr = float(r["oracle_replan_ratio"])
        emed = float(r["eMED_after"])
        hit_ratio = bool(0.29 <= rr <= 0.33)
        emed_not_worse = bool((not np.isfinite(current_emed)) or (emed <= current_emed + emed_tol))
        out.append(
            {
                "mode": str(mode),
                "best_eps": float(r["eps_improve"]),
                "oracle_replan_ratio_at_best_eps": float(rr),
                "eMED_after": float(emed),
                "success_rate": float(r["replan_success_rate"]),
                "invalid_rate": float(r["invalid_rate"]),
                "ratio_in_target_0p29_0p33": int(hit_ratio),
                "emed_not_worse_than_current": int(emed_not_worse),
                "pass_oracle_calibration": int(hit_ratio and emed_not_worse),
            }
        )
    return out


def _build_conclusion(summary_rows: Sequence[Dict[str, float]]) -> str:
    sm = {str(r["mode"]): r for r in summary_rows}
    current_hit = bool(sm.get("current", {}).get("pass_oracle_calibration", 0) == 1)
    others_hit = [
        k for k, v in sm.items() if k != "current" and int(v.get("pass_oracle_calibration", 0)) == 1
    ]
    if (not current_hit) and len(others_hit) > 0:
        return (
            "current 模式未通过，但 paper_simple/astar_path2 等模式可达标，"
            "说明当前 replanner 工程增强存在偏离原文的可能。"
        )

    if all(int(v.get("ratio_in_target_0p29_0p33", 0)) == 0 for v in sm.values()):
        return (
            "所有模式都未达到 0.29~0.33。按约束停止继续修改 replanner；"
            "问题可能在 human trajectory/map/reward aggregation，不要继续乱改 replanner。"
        )

    return "至少一个模式通过 oracle 校准，请优先选择 pass_oracle_calibration=1 的模式。"


def _write_csv(path: Path, rows: Sequence[Dict[str, object]]):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _parse_float_csv(s: str) -> List[float]:
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(float(x))
    return out


def _parse_mode_csv(s: str) -> List[str]:
    raw = str(s).strip().lower()
    if raw in ("config", "from_config"):
        return ["__CONFIG__"]
    out = []
    for x in str(s).split(","):
        x = x.strip()
        if not x:
            continue
        out.append(str(x))
    if not out:
        out = ["current", "no_canonical_tail", "astar_path2", "paper_simple"]
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Oracle calibration for replanner modes (without training).")
    default_workers = max(1, min(16, (os.cpu_count() or 2) // 2))
    p.add_argument("--config", type=str, default=str(ROOT / "config.yaml"))
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--seed", type=int, default=20260502)
    p.add_argument("--workers", type=int, default=default_workers)
    p.add_argument("--fixed-h", type=float, default=2.5)
    p.add_argument("--fixed-r", type=float, default=1.8)
    p.add_argument("--h-eval", type=int, default=-1, help="<=0 means use env.H_r")
    p.add_argument("--max-frames", type=int, default=-1, help="<=0 means full episode")
    p.add_argument(
        "--eps-scan",
        type=str,
        default="0.00,0.02,0.04,0.06,0.08,0.10,0.12",
    )
    p.add_argument(
        "--modes",
        type=str,
        default="current,no_canonical_tail,astar_path2,paper_simple",
    )
    p.add_argument("--bank-dir", type=str, default="")
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "diagnostics" / f"replanner_oracle_calib_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_git_diff(out_dir)

    with open(Path(args.config).resolve(), "r", encoding="utf-8") as f:
        base_cfg = yaml.safe_load(f)
    _set_global_seed(int(args.seed))

    bank_dir = Path(args.bank_dir).resolve() if str(args.bank_dir).strip() else _resolve_bank_dir(base_cfg)
    samples = _load_samples(bank_dir=bank_dir, take=int(args.samples), seed=int(args.seed))
    if len(samples) <= 0:
        raise RuntimeError(f"No samples loaded from bank_dir={bank_dir}")

    shared_env_module.replan_path = replanner_oracle.replan_path
    parsed_modes = _parse_mode_csv(args.modes)
    if parsed_modes == ["__CONFIG__"]:
        cfg_mode = str(base_cfg.get("env", {}).get("replanner_mode", "current"))
        modes = [replanner_oracle.resolve_replanner_mode(cfg_mode)]
    else:
        modes = [replanner_oracle.resolve_replanner_mode(m) for m in parsed_modes]
    eps_list = _parse_float_csv(args.eps_scan)
    max_frames = None if int(args.max_frames) <= 0 else int(args.max_frames)
    h_eval = int(args.h_eval)
    if h_eval <= 0:
        h_eval = int(base_cfg.get("env", {}).get("H_r", 100))

    print("=== replanner oracle calibration ===")
    print("config:", Path(args.config).resolve())
    print("bank_dir:", bank_dir)
    print("samples:", len(samples))
    print("modes:", modes)
    print("eps_scan:", eps_list)
    print("workers:", int(args.workers))
    print("fixed_h/fixed_r:", float(args.fixed_h), float(args.fixed_r))
    print("h_eval:", int(h_eval))
    print("output_dir:", out_dir)
    print("")

    pair_tasks: List[Tuple[str, float]] = [
        (str(mode), float(eps)) for mode in modes for eps in eps_list
    ]
    rows: List[Dict[str, float]] = []
    pair_workers = max(1, min(int(args.workers), len(pair_tasks)))
    if pair_workers <= 1:
        for mode, eps in pair_tasks:
            print(f"[start] mode={mode} eps={eps:.3f}", flush=True)
            row = _evaluate_mode_eps(
                samples=samples,
                base_cfg=base_cfg,
                mode=str(mode),
                eps_improve=float(eps),
                fixed_h=float(args.fixed_h),
                fixed_r=float(args.fixed_r),
                h_eval=int(h_eval),
                max_frames=max_frames,
                workers=1,
                seed=int(args.seed),
                log_progress=True,
            )
            rows.append(row)
            print(
                f"[done] mode={mode} eps={eps:.3f} | "
                f"ratio={row['oracle_replan_ratio']:.4f} | "
                f"eMED_after={row['eMED_after']:.4f} | "
                f"success={row['replan_success_rate']:.4f} | invalid={row['invalid_rate']:.4f}",
                flush=True,
            )
    else:
        print(
            f"[parallel] pair-level workers={pair_workers} for {len(pair_tasks)} tasks "
            f"(worker-local sample cache, samples={len(samples)})",
            flush=True,
        )
        for mode, eps in pair_tasks:
            print(f"[queue] mode={mode} eps={eps:.3f}", flush=True)
        with ProcessPoolExecutor(
            max_workers=pair_workers,
            initializer=_init_pair_worker_from_disk,
            initargs=(
                base_cfg,
                str(bank_dir),
                int(args.samples),
                int(args.seed),
                float(args.fixed_h),
                float(args.fixed_r),
                int(h_eval),
                max_frames,
            ),
        ) as ex:
            futs = {
                ex.submit(_evaluate_mode_eps_pair_worker, str(mode), float(eps)): (str(mode), float(eps))
                for mode, eps in pair_tasks
            }
            done_n = 0
            for fut in as_completed(futs):
                mode, eps = futs[fut]
                row = fut.result()
                rows.append(row)
                done_n += 1
                print(
                    f"[done {done_n}/{len(pair_tasks)}] mode={mode} eps={eps:.3f} | "
                    f"ratio={row['oracle_replan_ratio']:.4f} | "
                    f"eMED_after={row['eMED_after']:.4f} | "
                    f"success={row['replan_success_rate']:.4f} | invalid={row['invalid_rate']:.4f}",
                    flush=True,
                )

    mode_order = {m: i for i, m in enumerate(modes)}
    rows.sort(key=lambda r: (mode_order.get(str(r["mode"]), 10 ** 9), float(r["eps_improve"])))

    summary_rows = _build_mode_summary(rows)
    conclusion = _build_conclusion(summary_rows)

    # Required CSV includes mode column plus requested metrics.
    csv_rows = [
        {
            "mode": str(r["mode"]),
            "eps_improve": float(r["eps_improve"]),
            "oracle_replan_ratio": float(r["oracle_replan_ratio"]),
            "eMED_before": float(r["eMED_before"]),
            "eMED_after": float(r["eMED_after"]),
            "mean_angle_if_fixed_domain": float(r["mean_angle_if_fixed_domain"]),
            "replan_success_rate": float(r["replan_success_rate"]),
            "invalid_rate": float(r["invalid_rate"]),
            "decisions": int(r["decisions"]),
        }
        for r in rows
    ]
    _write_csv(out_dir / "oracle_calibration.csv", csv_rows)
    _write_csv(out_dir / "mode_summary.csv", summary_rows)
    _plot_curves(rows, out_dir)

    manifest = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().isoformat(),
        "repo_root": str(REPO_ROOT),
        "subtrain_root": str(ROOT),
        "config": str(Path(args.config).resolve()),
        "bank_dir": str(bank_dir),
        "samples": int(len(samples)),
        "seed": int(args.seed),
        "workers": int(args.workers),
        "fixed_h": float(args.fixed_h),
        "fixed_r": float(args.fixed_r),
        "h_eval": int(h_eval),
        "modes": modes,
        "eps_scan": eps_list,
        "max_frames": -1 if max_frames is None else int(max_frames),
        "conclusion": str(conclusion),
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "conclusion.txt").write_text(conclusion + "\n", encoding="utf-8")

    print("\n=== best summary ===")
    for r in summary_rows:
        print(
            "mode={mode}, best_eps={best_eps:.3f}, ratio={oracle_replan_ratio_at_best_eps:.4f}, "
            "eMED_after={eMED_after:.4f}, success={success_rate:.4f}, invalid={invalid_rate:.4f}".format(**r)
        )
    print("\nconclusion:", conclusion)
    print("saved:", out_dir)


if __name__ == "__main__":
    main()
