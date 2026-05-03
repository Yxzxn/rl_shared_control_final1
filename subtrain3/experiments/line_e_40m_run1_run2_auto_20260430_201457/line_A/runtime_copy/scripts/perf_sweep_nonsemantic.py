#!/usr/bin/env python3
"""
Non-semantic performance sweep for subtrain2 training.

This script never edits the real subtrain2 source tree. Each trial runs inside an
isolated copied runtime and only changes outer-loop execution parameters that should
not change training semantics, such as:

- train.num_envs
- train.torch_num_threads
- train.use_subproc_envs
- train.subproc_start_method

It performs a short run for each trial, collects:
- runtime wall time
- final logged throughput(env/dec)
- final train_log.csv row metrics

Use this to pick a more hardware-efficient launch configuration before starting a
long experiment, without touching the main codebase.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import yaml


ROOT = Path(__file__).resolve().parent.parent
COPY_ITEMS = [
    "train.py",
    "config.yaml",
    "env",
    "planner",
    "model",
    "utils",
]

THROUGHPUT_RE = re.compile(r"Throughput\(env/dec\): ([0-9.]+)/([0-9.]+) step/s")


def _copy_runtime_tree(dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = ROOT / item
        out = dst / item
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _read_last_row(csv_path: Path) -> Dict[str, str]:
    if not csv_path.exists():
        return {}
    with open(csv_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def _extract_last_throughput(stdout_path: Path) -> Dict[str, str]:
    if not stdout_path.exists():
        return {"env_sps": "", "dec_sps": ""}
    text = stdout_path.read_text(encoding="utf-8", errors="replace")
    matches = THROUGHPUT_RE.findall(text)
    if not matches:
        return {"env_sps": "", "dec_sps": ""}
    env_sps, dec_sps = matches[-1]
    return {"env_sps": env_sps, "dec_sps": dec_sps}


def _prepare_cfg(
    cfg: dict,
    total_steps: int,
    save_interval: int,
    num_envs: int,
    torch_num_threads: int,
    use_subproc_envs: bool,
    subproc_start_method: str,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train_cfg = cfg["train"]
    env_cfg = cfg["env"]

    train_cfg["total_steps"] = int(total_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["resume_max_step"] = 0
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    train_cfg["save_interval"] = int(save_interval)
    train_cfg["num_envs"] = int(num_envs)
    train_cfg["auto_num_envs"] = False
    train_cfg["torch_num_threads"] = int(torch_num_threads)
    train_cfg["use_subproc_envs"] = bool(use_subproc_envs)
    train_cfg["subproc_start_method"] = str(subproc_start_method)

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path) -> tuple[int, float]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            [python_exec, "-u", "train.py"],
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        code = int(proc.wait())
    elapsed = time.perf_counter() - start
    return code, elapsed


def _parse_trial(spec: str) -> Dict[str, object]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    data: Dict[str, object] = {
        "num_envs": None,
        "torch_num_threads": None,
        "use_subproc_envs": True,
        "subproc_start_method": "fork",
        "label": None,
    }
    for part in parts:
        if "=" not in part:
            raise ValueError(f"Bad trial item: {part}")
        k, v = [x.strip() for x in part.split("=", 1)]
        if k == "num_envs":
            data[k] = int(v)
        elif k == "torch_num_threads":
            data[k] = int(v)
        elif k == "use_subproc_envs":
            data[k] = v.lower() in {"1", "true", "yes", "y"}
        elif k == "subproc_start_method":
            data[k] = v
        elif k == "label":
            data[k] = v
        else:
            raise ValueError(f"Unsupported trial key: {k}")
    if data["num_envs"] is None or data["torch_num_threads"] is None:
        raise ValueError(f"Trial must specify num_envs and torch_num_threads: {spec}")
    if data["label"] is None:
        data["label"] = (
            f"env{data['num_envs']}_thr{data['torch_num_threads']}_"
            f"{'subproc' if data['use_subproc_envs'] else 'single'}_{data['subproc_start_method']}"
        )
    return data


def _default_trials() -> List[Dict[str, object]]:
    specs = [
        "label=baseline,num_envs=18,torch_num_threads=1,use_subproc_envs=true,subproc_start_method=fork",
        "label=env20_thr1,num_envs=20,torch_num_threads=1,use_subproc_envs=true,subproc_start_method=fork",
        "label=env24_thr1,num_envs=24,torch_num_threads=1,use_subproc_envs=true,subproc_start_method=fork",
        "label=env20_thr2,num_envs=20,torch_num_threads=2,use_subproc_envs=true,subproc_start_method=fork",
        "label=env24_thr2,num_envs=24,torch_num_threads=2,use_subproc_envs=true,subproc_start_method=fork",
    ]
    return [_parse_trial(x) for x in specs]


def _write_summary(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Non-semantic performance sweep in isolated runtime copies.")
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--total-steps", type=int, default=12000)
    p.add_argument("--save-interval", type=int, default=12000)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument(
        "--trial",
        action="append",
        default=[],
        help="Trial spec like: num_envs=24,torch_num_threads=1,use_subproc_envs=true,subproc_start_method=fork,label=mytrial",
    )
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = (
        Path(args.output_root).resolve()
        if args.output_root
        else (ROOT / "experiments" / f"perf_sweep_{ts}").resolve()
    )
    output_root.mkdir(parents=True, exist_ok=True)

    trials = [_parse_trial(x) for x in args.trial] if args.trial else _default_trials()
    if args.dry_run:
        for t in trials:
            print(t)
        print(f"output_root={output_root}")
        return 0

    summary_rows: List[Dict[str, str]] = []
    for idx, trial in enumerate(trials, start=1):
        label = str(trial["label"])
        run_root = output_root / label
        runtime_dir = run_root / "runtime_copy"
        _copy_runtime_tree(runtime_dir)

        cfg_path = runtime_dir / "config.yaml"
        cfg = _load_cfg(cfg_path)
        _prepare_cfg(
            cfg,
            total_steps=args.total_steps,
            save_interval=args.save_interval,
            num_envs=int(trial["num_envs"]),
            torch_num_threads=int(trial["torch_num_threads"]),
            use_subproc_envs=bool(trial["use_subproc_envs"]),
            subproc_start_method=str(trial["subproc_start_method"]),
        )
        _save_cfg(cfg_path, cfg)

        stdout_path = runtime_dir / "logs" / "train.stdout.log"
        print(f"[{idx}/{len(trials)}] Running {label} ...", flush=True)
        exit_code, elapsed = _run_train(runtime_dir, args.python_exec, stdout_path)
        last_row = _read_last_row(runtime_dir / "logs" / "train_log.csv")
        thr = _extract_last_throughput(stdout_path)

        summary_rows.append(
            {
                "label": label,
                "exit_code": str(exit_code),
                "elapsed_sec": f"{elapsed:.3f}",
                "num_envs": str(trial["num_envs"]),
                "torch_num_threads": str(trial["torch_num_threads"]),
                "use_subproc_envs": str(int(bool(trial["use_subproc_envs"]))),
                "subproc_start_method": str(trial["subproc_start_method"]),
                "step_last": last_row.get("step", ""),
                "env_sps": thr.get("env_sps", ""),
                "dec_sps": thr.get("dec_sps", ""),
                "reward_last": last_row.get("avg_reward_per_step", ""),
                "replan_ratio_last": last_row.get("replan_ratio", ""),
                "mu_h_mean_last": last_row.get("mu_h_mean", ""),
                "mu_r_mean_last": last_row.get("mu_r_mean", ""),
                "std_h_mean_last": last_row.get("std_h_mean", ""),
                "std_r_mean_last": last_row.get("std_r_mean", ""),
                "approx_kl_d_last": last_row.get("approx_kl_d", ""),
                "approx_kl_c_last": last_row.get("approx_kl_c", ""),
                "update_early_stop_last": last_row.get("update_early_stop", ""),
            }
        )

    _write_summary(output_root / "perf_summary.csv", summary_rows)
    print(f"summary_csv={output_root / 'perf_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
