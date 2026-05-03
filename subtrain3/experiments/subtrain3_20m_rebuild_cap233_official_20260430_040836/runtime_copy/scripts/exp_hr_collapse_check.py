#!/usr/bin/env python3
import argparse
import copy
import csv
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _copy_tree(run_dir: Path):
    keep = ["env", "planner", "model", "utils", "train.py", "config.yaml"]
    for name in keep:
        src = ROOT / name
        dst = run_dir / name
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _prepare_run(
    run_dir: Path,
    start_step: int,
    end_step: int,
    checkpoint_path: Path,
    save_interval: int,
):
    cfg_path = run_dir / "config.yaml"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    cfg["train"]["resume_from_checkpoint"] = True
    cfg["train"]["resume_max_step"] = int(start_step)
    cfg["train"]["total_steps"] = int(end_step)
    cfg["train"]["save_interval"] = int(save_interval)
    cfg["train"]["rebuild_map_bank_before_train"] = False
    cfg["env"]["use_disk_map_bank"] = True
    # Use absolute path to avoid cwd ambiguity in isolated run.
    cfg["env"]["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())

    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint_path, ckpt_dir / checkpoint_path.name)


def _read_rows(log_csv: Path):
    if not log_csv.exists():
        return []
    try:
        with log_csv.open("r", encoding="utf-8") as f:
            return list(csv.DictReader(f))
    except Exception:
        return []


def _detect_collapse(
    rows,
    window: int,
    h_mu_max: float,
    r_mu_max: float,
):
    if len(rows) < window:
        return False, None
    for i in range(0, len(rows) - window + 1):
        ok = True
        for j in range(i, i + window):
            r = rows[j]
            try:
                h_mu = float(r.get("mu_h_mean", "nan"))
                r_mu = float(r.get("mu_r_mean", "nan"))
            except Exception:
                ok = False
                break
            if not (h_mu <= h_mu_max and r_mu <= r_mu_max):
                ok = False
                break
        if ok:
            step = int(float(rows[i].get("step", 0)))
            return True, step
    return False, None


def _tail_mean(rows, key: str, tail_n: int = 20):
    if not rows:
        return None
    seg = rows[-min(len(rows), int(max(1, tail_n))) :]
    vals = []
    for r in seg:
        try:
            vals.append(float(r.get(key, "nan")))
        except Exception:
            pass
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def _last_step(rows):
    if not rows:
        return 0
    try:
        return int(float(rows[-1].get("step", 0)))
    except Exception:
        return 0


def run_experiment(
    start_step: int,
    end_step: int,
    checkpoint: Path,
    save_interval: int,
    window: int,
    h_mu_max: float,
    r_mu_max: float,
    poll_sec: float,
):
    run_dir = ROOT / "experiments" / f"hr_collapse_check_{_ts()}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _copy_tree(run_dir)
    _prepare_run(
        run_dir=run_dir,
        start_step=start_step,
        end_step=end_step,
        checkpoint_path=checkpoint,
        save_interval=save_interval,
    )

    cmd = [sys.executable, "-u", "train.py"]
    proc = subprocess.Popen(
        cmd,
        cwd=str(run_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    log_csv = run_dir / "logs" / "train_log.csv"
    collapsed = False
    collapse_step = None
    t_last_check = 0.0

    try:
        for line in proc.stdout:
            print(line, end="")
            now = time.time()
            if (now - t_last_check) < float(max(0.2, poll_sec)):
                continue
            t_last_check = now
            rows = _read_rows(log_csv)
            collapsed, collapse_step = _detect_collapse(
                rows=rows,
                window=window,
                h_mu_max=h_mu_max,
                r_mu_max=r_mu_max,
            )
            if collapsed:
                print(
                    f"\n[EXP] Collapse detected at step={collapse_step} "
                    f"(window={window}, h_mu<={h_mu_max}, r_mu<={r_mu_max})."
                )
                proc.send_signal(signal.SIGTERM)
                break
    finally:
        try:
            ret = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            ret = proc.wait(timeout=10)

    rows = _read_rows(log_csv)
    last_step = _last_step(rows)
    reached_target = (last_step >= int(end_step))
    collapsed, collapse_step = _detect_collapse(
        rows=rows,
        window=window,
        h_mu_max=h_mu_max,
        r_mu_max=r_mu_max,
    )
    verdict = "pass" if (reached_target and (not collapsed)) else "fail"
    summary = {
        "verdict": verdict,
        "start_step": int(start_step),
        "target_end_step": int(end_step),
        "last_step": int(last_step),
        "reached_target": bool(reached_target),
        "collapsed": bool(collapsed),
        "collapse_step": (None if collapse_step is None else int(collapse_step)),
        "criterion": {
            "window_rows": int(window),
            "h_mu_max": float(h_mu_max),
            "r_mu_max": float(r_mu_max),
        },
        "tail20": {
            "mu_h_mean": _tail_mean(rows, "mu_h_mean", tail_n=20),
            "mu_r_mean": _tail_mean(rows, "mu_r_mean", tail_n=20),
            "h_trig_mean": _tail_mean(rows, "h_trig_mean", tail_n=20),
            "r_trig_mean": _tail_mean(rows, "r_trig_mean", tail_n=20),
            "replan_ratio": _tail_mean(rows, "replan_ratio", tail_n=20),
            "sampled_replan_ratio": _tail_mean(rows, "sampled_replan_ratio", tail_n=20),
            "can_replan_ratio": _tail_mean(rows, "can_replan_ratio", tail_n=20),
            "trigger_given_can": _tail_mean(rows, "trigger_given_can", tail_n=20),
            "invalid_trigger_rate": _tail_mean(rows, "invalid_trigger_rate", tail_n=20),
        },
        "train_exit_code": int(ret),
        "run_dir": str(run_dir),
        "train_log_csv": str(log_csv),
    }
    out_json = run_dir / "experiment_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\n=== EXP SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[EXP] summary saved: {out_json}")
    return summary


def main():
    p = argparse.ArgumentParser(
        description="Run continuation training across collapse zone and auto-judge h/r collapse."
    )
    p.add_argument("--start-step", type=int, default=5000000)
    p.add_argument("--end-step", type=int, default=7000000)
    p.add_argument(
        "--checkpoint",
        type=str,
        default=str(ROOT / "checkpoints" / "model_step_5000000.pth"),
    )
    p.add_argument("--save-interval", type=int, default=250000)
    p.add_argument("--collapse-window", type=int, default=20)
    p.add_argument("--h-mu-max", type=float, default=0.55)
    p.add_argument("--r-mu-max", type=float, default=0.12)
    p.add_argument("--poll-sec", type=float, default=10.0)
    args = p.parse_args()

    ckpt = Path(args.checkpoint).resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    run_experiment(
        start_step=int(args.start_step),
        end_step=int(args.end_step),
        checkpoint=ckpt,
        save_interval=int(args.save_interval),
        window=int(args.collapse_window),
        h_mu_max=float(args.h_mu_max),
        r_mu_max=float(args.r_mu_max),
        poll_sec=float(args.poll_sec),
    )


if __name__ == "__main__":
    main()
