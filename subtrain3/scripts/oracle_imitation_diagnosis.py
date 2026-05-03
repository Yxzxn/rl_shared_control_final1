#!/usr/bin/env python3
"""
Oracle imitation diagnosis on the same maps/decision indices.

Outputs:
  - per_decision_compare.csv
  - per_map_metrics.csv
  - summary.csv
  - run_manifest.json
"""

import argparse
import copy
import csv
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.shared_env import SharedEnv
from model.network import SharedControlNet


def _find_latest_checkpoint(ckpt_dir: Path) -> Path:
    cands = sorted(ckpt_dir.glob("model_step_*.pth"))
    if not cands:
        raise FileNotFoundError(f"No checkpoint in {ckpt_dir}")

    def _step(p: Path) -> int:
        m = re.search(r"model_step_(\d+)\.pth$", p.name)
        return int(m.group(1)) if m else -1

    cands.sort(key=_step, reverse=True)
    return cands[0]


def _load_policy(config: dict, checkpoint: Path, device: torch.device) -> SharedControlNet:
    net = SharedControlNet(history_len=int(config["env"]["H_h"]), plan_len=int(config["env"]["H_r"])).to(device)
    state = torch.load(str(checkpoint), map_location=device)
    if isinstance(state, dict) and "net" in state:
        net.load_state_dict(state["net"])
    else:
        net.load_state_dict(state)
    net.eval()
    return net


def _load_oracle_decisions(csv_path: Path) -> Dict[int, Dict[int, Dict[str, float]]]:
    out: Dict[int, Dict[int, Dict[str, float]]] = {}
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            gid = int(r["global_idx"])
            didx = int(r["decision_idx"])
            out.setdefault(gid, {})[didx] = {
                "oracle_a": int(r["replan_flag"]),
                "oracle_h": float(r["chosen_h"]) if str(r["chosen_h"]).strip() != "" else np.nan,
                "oracle_r": float(r["chosen_r"]) if str(r["chosen_r"]).strip() != "" else np.nan,
                "oracle_angle_deg": float(r["chosen_angle_deg"]) if str(r["chosen_angle_deg"]).strip() != "" else np.nan,
                "oracle_improve": float(r["med_improve"]),
                "oracle_pre_med": float(r["pre_med"]),
                "oracle_best_med_after": float(r["best_med_after"]),
            }
    if not out:
        raise RuntimeError(f"Empty oracle decision trace: {csv_path}")
    return out


def _load_global_indices_from_oracle_map(oracle_map: Dict[int, Dict[int, Dict[str, float]]]) -> List[int]:
    gids = sorted(list(oracle_map.keys()))
    return gids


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
                gi = int(cursor + li)
                off = int(traj_offsets[li])
                ln = int(traj_lengths[li])
                tr = np.asarray(traj_concat[off : off + ln], dtype=np.float32)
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
    env.map_pool = [
        {
            "map": np.asarray(sample["map"], dtype=np.uint8).copy(),
            "inflated_map": np.asarray(sample["inflated_map"], dtype=np.uint8).copy(),
            "human_traj": np.asarray(sample["human_traj"], dtype=np.float32).copy(),
        }
    ]
    env._episodes_since_pool_reload = 0
    env._reset_map_pool_cycle()
    return env.reset()


def _policy_output(
    net: SharedControlNet,
    state_map: np.ndarray,
    state_vec: np.ndarray,
    device: torch.device,
    deterministic: bool = True,
) -> Dict[str, float]:
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        p_replan = float(probs[1].item())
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
    a = a_c.detach().cpu().numpy().astype(np.float32)
    h = float(np.clip(a[0], 0.5, 5.0))
    r = float(np.clip(a[1], 0.1, 3.5))
    return {
        "model_prob_replan": p_replan,
        "model_a": int(a_d),
        "model_h": h,
        "model_r": r,
    }


def _decision_interval(cfg: dict) -> int:
    t_dec = float(cfg["env"].get("T_decision", 0.5))
    dt = float(cfg["env"].get("delta_t", 0.1))
    return max(1, int(round(t_dec / max(dt, 1e-6))))


def _safe_mean(xs: List[float]) -> float:
    if len(xs) == 0:
        return 0.0
    return float(np.mean(np.asarray(xs, dtype=np.float32)))


def _safe_std(xs: List[float]) -> float:
    if len(xs) <= 1:
        return 0.0
    return float(np.std(np.asarray(xs, dtype=np.float32), ddof=1))


def parse_args():
    p = argparse.ArgumentParser(description="Oracle imitation diagnosis on same maps/decision indices.")
    p.add_argument(
        "--oracle-trace-csv",
        type=str,
        default=str(
            ROOT
            / "diagnostics"
            / "oracle_best_khr_trace_isolated_official_64x16_full_episode_20260503"
            / "per_decision_trace.csv"
        ),
    )
    p.add_argument(
        "--runtime-dir",
        type=str,
        default=str(
            ROOT
            / "experiments"
            / "line_cd_15m_reward_agg_formal_20260502_050603"
            / "line_c"
            / "runtime_copy"
        ),
    )
    p.add_argument(
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "data" / "map_bank_20k"),
    )
    p.add_argument("--checkpoint", type=str, default="", help="empty => latest in runtime checkpoints")
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument(
        "--output-dir",
        type=str,
        default=str(ROOT / "diagnostics" / f"oracle_imitation_diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    oracle_trace = Path(args.oracle_trace_csv).resolve()
    runtime_dir = Path(args.runtime_dir).resolve()
    bank_dir = Path(args.map_bank_dir).resolve()
    config_path = runtime_dir / "config.yaml"
    ckpt_dir = runtime_dir / "checkpoints"

    if not oracle_trace.exists():
        raise FileNotFoundError(oracle_trace)
    if not runtime_dir.exists():
        raise FileNotFoundError(runtime_dir)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not ckpt_dir.exists():
        raise FileNotFoundError(ckpt_dir)
    if not bank_dir.exists():
        raise FileNotFoundError(bank_dir)

    if str(args.checkpoint).strip():
        ckpt = Path(args.checkpoint).resolve()
    else:
        ckpt = _find_latest_checkpoint(ckpt_dir)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("env", {})
    cfg["env"]["map_pool_size"] = 0
    cfg["env"]["use_disk_map_bank"] = False
    cfg["env"]["follow_human_traj_motion"] = True
    cfg["env"]["enforce_intention_constraint_on_first_segment"] = True

    device = torch.device("cpu")
    net = _load_policy(cfg, ckpt, device=device)

    oracle_map = _load_oracle_decisions(oracle_trace)
    gids = _load_global_indices_from_oracle_map(oracle_map)
    samples = _load_samples_by_global_indices(bank_dir, gids)

    env = SharedEnv(cfg)
    di = _decision_interval(cfg)

    compare_rows: List[Dict[str, object]] = []
    per_map_rows: List[Dict[str, object]] = []

    recall_all: List[float] = []
    false_all: List[float] = []
    h_err_all: List[float] = []
    r_err_all: List[float] = []

    for gid in gids:
        sample = samples[gid]
        state_map, state_vec = _inject_sample_and_reset(env, sample)
        done = False
        didx = 0
        oracle_steps = oracle_map.get(gid, {})
        model_steps: Dict[int, Dict[str, float]] = {}

        while (not done) and (didx <= max(oracle_steps.keys())):
            model_out = _policy_output(
                net=net,
                state_map=state_map,
                state_vec=state_vec,
                device=device,
                deterministic=bool(args.deterministic),
            )
            model_steps[didx] = model_out

            h = float(model_out["model_h"])
            r = float(model_out["model_r"])
            a_d = int(model_out["model_a"])
            for inner_t in range(di):
                step_a_d = a_d if inner_t == 0 else 0
                state_map, state_vec, _, done, _ = env.step(step_a_d, h, r)
                if done:
                    break
            didx += 1

        common_steps = sorted(set(oracle_steps.keys()) & set(model_steps.keys()))
        tp = 0
        fn = 0
        fp = 0
        tn = 0
        h_abs: List[float] = []
        r_abs: List[float] = []

        for k in common_steps:
            o = oracle_steps[k]
            m = model_steps[k]
            oa = int(o["oracle_a"])
            ma = int(m["model_a"])
            if oa == 1 and ma == 1:
                tp += 1
            elif oa == 1 and ma == 0:
                fn += 1
            elif oa == 0 and ma == 1:
                fp += 1
            else:
                tn += 1

            h_err = np.nan
            r_err = np.nan
            if oa == 1 and (not np.isnan(o["oracle_h"])) and (not np.isnan(o["oracle_r"])):
                h_err = float(abs(float(m["model_h"]) - float(o["oracle_h"])))
                r_err = float(abs(float(m["model_r"]) - float(o["oracle_r"])))
                h_abs.append(h_err)
                r_abs.append(r_err)

            compare_rows.append(
                {
                    "global_idx": int(gid),
                    "decision_idx": int(k),
                    "oracle_a": int(oa),
                    "oracle_h": float(o["oracle_h"]) if not np.isnan(o["oracle_h"]) else "",
                    "oracle_r": float(o["oracle_r"]) if not np.isnan(o["oracle_r"]) else "",
                    "oracle_improve": float(o["oracle_improve"]),
                    "model_prob_replan": float(m["model_prob_replan"]),
                    "model_a": int(ma),
                    "model_h": float(m["model_h"]),
                    "model_r": float(m["model_r"]),
                    "abs_err_h_if_oracle_replan": float(h_err) if not np.isnan(h_err) else "",
                    "abs_err_r_if_oracle_replan": float(r_err) if not np.isnan(r_err) else "",
                }
            )

        recall = float(tp / max(1, tp + fn))
        false_trigger = float(fp / max(1, fp + tn))
        h_mae = _safe_mean(h_abs)
        r_mae = _safe_mean(r_abs)

        recall_all.append(recall)
        false_all.append(false_trigger)
        h_err_all.extend(h_abs)
        r_err_all.extend(r_abs)

        per_map_rows.append(
            {
                "global_idx": int(gid),
                "common_decisions": int(len(common_steps)),
                "tp": int(tp),
                "fn": int(fn),
                "fp": int(fp),
                "tn": int(tn),
                "oracle_replan_recall": float(recall),
                "oracle_nonreplan_false_trigger_rate": float(false_trigger),
                "abs_err_h_mae_if_oracle_replan": float(h_mae),
                "abs_err_r_mae_if_oracle_replan": float(r_mae),
            }
        )

    compare_rows.sort(key=lambda x: (int(x["global_idx"]), int(x["decision_idx"])))
    per_map_rows.sort(key=lambda x: int(x["global_idx"]))

    with open(out_dir / "per_decision_compare.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(compare_rows[0].keys()))
        w.writeheader()
        w.writerows(compare_rows)

    with open(out_dir / "per_map_metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_map_rows[0].keys()))
        w.writeheader()
        w.writerows(per_map_rows)

    summary = {
        "n_maps": int(len(per_map_rows)),
        "n_decisions_compared": int(len(compare_rows)),
        "oracle_replan_recall_mean": _safe_mean(recall_all),
        "oracle_replan_recall_std": _safe_std(recall_all),
        "oracle_nonreplan_false_trigger_rate_mean": _safe_mean(false_all),
        "oracle_nonreplan_false_trigger_rate_std": _safe_std(false_all),
        "abs_err_h_mae_if_oracle_replan_global": _safe_mean(h_err_all),
        "abs_err_h_std_if_oracle_replan_global": _safe_std(h_err_all),
        "abs_err_r_mae_if_oracle_replan_global": _safe_mean(r_err_all),
        "abs_err_r_std_if_oracle_replan_global": _safe_std(r_err_all),
        "checkpoint_used": str(ckpt),
        "config_used": str(config_path),
        "oracle_trace_csv": str(oracle_trace),
        "map_bank_dir": str(bank_dir),
        "deterministic": int(bool(args.deterministic)),
    }

    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)

    manifest = {
        "argv": sys.argv,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().isoformat(),
        "output_dir": str(out_dir),
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("saved:", out_dir / "summary.csv")
    print("saved:", out_dir / "per_map_metrics.csv")
    print("saved:", out_dir / "per_decision_compare.csv")
    print(summary)


if __name__ == "__main__":
    main()

