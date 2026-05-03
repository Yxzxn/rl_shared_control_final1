#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import signal
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import matplotlib.pyplot as plt
import pandas as pd
import yaml


def now_str():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dirs(run_dir: Path):
    mon = run_dir / "monitor"
    res = run_dir / "results"
    mon.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)
    return mon, res


def load_state(state_path: Path):
    if not state_path.exists():
        return {
            "last_step": None,
            "stale_count": 0,
            "severe_count": 0,
            "restart_count": 0,
            "last_action": "init",
            "last_update": now_str(),
        }
    with open(state_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_state(state_path: Path, state: dict):
    state["last_update"] = now_str()
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def read_log(log_path: Path):
    if not log_path.exists():
        return None
    try:
        return pd.read_csv(log_path)
    except Exception:
        return None


def compute_metrics(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    tail = min(5, len(df))
    out = {
        "rows": int(len(df)),
        "step_last": int(df["step"].iloc[-1]),
    }
    keys = [
        "reward",
        "MED",
        "replan_ratio",
        "trigger_rate",
        "invalid_trigger_rate",
        "angle",
        "avg_reward_per_step",
    ]
    for k in keys:
        out[f"{k}_last"] = float(df[k].iloc[-1])
        out[f"{k}_tail5"] = float(df[k].tail(tail).mean())
    return out


def render_curves(df: pd.DataFrame, out_path: Path):
    if df is None or df.empty:
        return
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    axes = axes.flatten()
    items = [
        ("reward", "Reward"),
        ("MED", "MED"),
        ("replan_ratio", "Replan Ratio"),
        ("invalid_trigger_rate", "Invalid Trigger Rate"),
        ("angle", "Angle (2phi deg)"),
        ("avg_reward_per_step", "Reward/Step"),
    ]
    steps = df["step"].values
    for ax, (k, title) in zip(axes, items):
        ax.plot(steps, df[k].values, linewidth=1.4)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def append_history(history_path: Path, payload: dict):
    write_header = not history_path.exists()
    with open(history_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(payload.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(payload)


def find_train_pids(run_dir: Path):
    try:
        out = subprocess.check_output(["pgrep", "-f", "python train.py"], text=True)
    except subprocess.CalledProcessError:
        return []
    pids = []
    for line in out.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid = int(line)
        except Exception:
            continue
        cwd_link = Path(f"/proc/{pid}/cwd")
        try:
            cwd = Path(os.readlink(cwd_link))
        except Exception:
            continue
        if cwd.resolve() == run_dir.resolve():
            pids.append(pid)
    return sorted(set(pids))


def terminate_pids(pids):
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(3)
    for pid in pids:
        try:
            os.kill(pid, 0)
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def tune_config_for_recovery(config_path: Path, metrics: dict, backup_dir: Path):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = backup_dir / f"config_backup_{ts}.yaml"
    with open(backup, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    train = cfg["train"]
    rr = float(metrics.get("replan_ratio_tail5", 0.2))
    inv = float(metrics.get("invalid_trigger_rate_tail5", 0.1))
    eps_start = float(train.get("replan_eps_start", 0.06))
    eps_end = float(train.get("replan_eps_end", 0.01))
    eps_max = float(train.get("replan_eps_max", max(eps_start, 0.06)))

    if rr > 0.32 or inv > 0.20:
        eps_start = max(0.01, eps_start * 0.75)
        eps_end = max(0.005, eps_end * 0.8)
    elif rr < 0.10:
        eps_start = min(eps_max, eps_start + 0.02)
        eps_end = min(eps_start, eps_end + 0.01)

    train["replan_eps_start"] = float(round(eps_start, 5))
    train["replan_eps_end"] = float(round(eps_end, 5))
    train["resume_from_checkpoint"] = True

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return str(backup), {"replan_eps_start": train["replan_eps_start"], "replan_eps_end": train["replan_eps_end"]}


def launch_train(run_dir: Path, monitor_dir: Path):
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = monitor_dir / f"restart_{ts}.log"
    cmd = ["conda", "run", "-n", "rl_shared", "python", "train.py"]
    f = open(log_path, "a", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=str(run_dir), stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    return p.pid, str(log_path)


def classify(metrics: dict):
    rr = metrics["replan_ratio_tail5"]
    med = metrics["MED_tail5"]
    inv = metrics["invalid_trigger_rate_tail5"]
    ang = metrics["angle_tail5"]
    severe = (med > 7.0) or (inv > 0.30) or (rr < 0.05) or (rr > 0.45)
    warning = (med > 6.2) or (inv > 0.20) or (rr < 0.10) or (rr > 0.32) or (ang > 80.0)
    return severe, warning


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Training run directory")
    ap.add_argument("--interval-sec", type=int, default=900, help="Monitoring interval")
    ap.add_argument("--stale-limit", type=int, default=2, help="Intervals without step progress before recovery")
    ap.add_argument("--severe-limit", type=int, default=2, help="Consecutive severe intervals before recovery")
    ap.add_argument("--max-restarts", type=int, default=3, help="Maximum automated restarts")
    ap.add_argument("--once", action="store_true", help="Run one cycle and exit")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    monitor_dir, results_dir = ensure_dirs(run_dir)
    log_path = run_dir / "logs" / "train_log.csv"
    cfg_path = run_dir / "config.yaml"
    state_path = monitor_dir / "watchdog_state.json"
    hist_path = monitor_dir / "watchdog_history.csv"
    report_path = monitor_dir / "latest_report.txt"
    curve_path = results_dir / "watchdog_training_curves.png"

    state = load_state(state_path)

    while True:
        df = read_log(log_path)
        metrics = compute_metrics(df)
        ts = now_str()

        action = "none"
        detail = ""

        if metrics is None:
            payload = {"ts": ts, "status": "no_log"}
            append_history(hist_path, payload)
            report_path.write_text(f"[{ts}] no log detected yet\n", encoding="utf-8")
            state["last_action"] = "no_log"
            save_state(state_path, state)
        else:
            render_curves(df, curve_path)
            last_step = metrics["step_last"]
            prev_step = state.get("last_step")
            if prev_step is not None and last_step <= prev_step:
                state["stale_count"] = int(state.get("stale_count", 0)) + 1
            else:
                state["stale_count"] = 0
            state["last_step"] = last_step

            severe, warning = classify(metrics)
            if severe:
                state["severe_count"] = int(state.get("severe_count", 0)) + 1
            else:
                state["severe_count"] = 0

            if warning:
                action = "warning"
            if state["stale_count"] >= args.stale_limit or state["severe_count"] >= args.severe_limit:
                if int(state.get("restart_count", 0)) < args.max_restarts:
                    pids = find_train_pids(run_dir)
                    terminate_pids(pids)
                    backup, tuned = tune_config_for_recovery(cfg_path, metrics, monitor_dir)
                    new_pid, restart_log = launch_train(run_dir, monitor_dir)
                    state["restart_count"] = int(state.get("restart_count", 0)) + 1
                    state["stale_count"] = 0
                    state["severe_count"] = 0
                    action = "restart"
                    detail = (
                        f"restarted pid={new_pid}; prev_pids={pids}; "
                        f"backup={backup}; tuned={tuned}; restart_log={restart_log}"
                    )
                else:
                    action = "max_restart_reached"

            payload = {
                "ts": ts,
                "status": action,
                "step_last": metrics["step_last"],
                "reward_tail5": round(metrics["reward_tail5"], 6),
                "MED_tail5": round(metrics["MED_tail5"], 6),
                "replan_ratio_tail5": round(metrics["replan_ratio_tail5"], 6),
                "trigger_rate_tail5": round(metrics["trigger_rate_tail5"], 6),
                "invalid_trigger_rate_tail5": round(metrics["invalid_trigger_rate_tail5"], 6),
                "angle_tail5": round(metrics["angle_tail5"], 6),
                "avg_reward_per_step_tail5": round(metrics["avg_reward_per_step_tail5"], 6),
                "stale_count": int(state.get("stale_count", 0)),
                "severe_count": int(state.get("severe_count", 0)),
                "restart_count": int(state.get("restart_count", 0)),
                "detail": detail,
            }
            append_history(hist_path, payload)

            report_lines = [
                f"[{ts}] status={action}",
                f"step={metrics['step_last']} | reward_tail5={metrics['reward_tail5']:.4f} | MED_tail5={metrics['MED_tail5']:.4f}",
                f"RR_tail5={metrics['replan_ratio_tail5']:.4f} | invalid_tail5={metrics['invalid_trigger_rate_tail5']:.4f} | angle_tail5={metrics['angle_tail5']:.2f}",
                f"avg_reward_per_step_tail5={metrics['avg_reward_per_step_tail5']:.4f}",
                f"stale_count={state.get('stale_count', 0)} | severe_count={state.get('severe_count', 0)} | restart_count={state.get('restart_count', 0)}",
            ]
            if detail:
                report_lines.append(detail)
            report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
            state["last_action"] = action
            save_state(state_path, state)

        if args.once:
            break
        time.sleep(max(5, int(args.interval_sec)))


if __name__ == "__main__":
    main()
