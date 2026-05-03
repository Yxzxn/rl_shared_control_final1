#!/usr/bin/env python3
"""
Run a single isolated 20M training experiment based on the current subtrain2 B-line,
with the following experiment-only changes:

- reward tweak branch settings:
  - reward.w1 = 3.0
  - reward.beta = 0.5
- gate enabled:
  - env.human_involvement_gate_enabled = true
- gate semantics adjusted only inside the copied runtime:
  - intervention_buffer keeps tracking the latest H_h points regardless of gate state
  - gate only controls whether replanning is allowed
  - replanning is allowed only when:
      1) simulated human intervention is active, and
      2) intervention_buffer has already accumulated H_h points

This script never edits the real subtrain2 source tree. All code/config changes are
applied only inside a copied runtime directory under the experiment output folder.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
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


def _patch_gate_only_controls_replan(shared_env_path: Path) -> None:
    with open(shared_env_path, "r", encoding="utf-8") as f:
        text = f.read()

    old_update = """    def _update_intervention_buffer(self, human_involved):
        \"\"\"Update gamma_h only when human intervention is active, else clear.\"\"\"
        if not bool(human_involved):
            self.intervention_buffer = []
            self._intervention_last_pos = None
            self._intervention_travel_accum = 0.0
            return
        curr = self.robot_pos.copy()
        if len(self.intervention_buffer) == 0:
            self.intervention_buffer = [curr]
            self._intervention_last_pos = curr.copy()
            self._intervention_travel_accum = 0.0
            return

        # Sample by traveled arc-length (paper: every robot travels more than Delta d),
        # rather than chord distance to last buffered point.
        if self._intervention_last_pos is None:
            self._intervention_last_pos = curr.copy()
        ds = float(np.linalg.norm(curr - self._intervention_last_pos))
        self._intervention_last_pos = curr.copy()
        if ds > 0.0:
            self._intervention_travel_accum += ds

        if self._intervention_travel_accum >= float(self.res):
            self.intervention_buffer.append(curr)
            self._intervention_travel_accum = float(np.mod(self._intervention_travel_accum, float(self.res)))
            # Keep gamma_h length aligned with H_h as in Algorithm 1 settings.
            if len(self.intervention_buffer) > self.H_h:
                self.intervention_buffer = self.intervention_buffer[-self.H_h :]
"""
    new_update = """    def _update_intervention_buffer(self, human_involved):
        \"\"\"Experiment-only: keep gamma_h as a rolling H_h-point history regardless of gate state.\"\"\"
        curr = self.robot_pos.copy()
        if len(self.intervention_buffer) == 0:
            self.intervention_buffer = [curr]
            self._intervention_last_pos = curr.copy()
            self._intervention_travel_accum = 0.0
            return

        # Sample by traveled arc-length (paper: every robot travels more than Delta d),
        # rather than chord distance to last buffered point. Gate does not clear gamma_h;
        # it only determines whether replanning can use the already-buffered history.
        if self._intervention_last_pos is None:
            self._intervention_last_pos = curr.copy()
        ds = float(np.linalg.norm(curr - self._intervention_last_pos))
        self._intervention_last_pos = curr.copy()
        if ds > 0.0:
            self._intervention_travel_accum += ds

        if self._intervention_travel_accum >= float(self.res):
            self.intervention_buffer.append(curr)
            self._intervention_travel_accum = float(np.mod(self._intervention_travel_accum, float(self.res)))
            if len(self.intervention_buffer) > self.H_h:
                self.intervention_buffer = self.intervention_buffer[-self.H_h :]
"""
    old_can = "        can_replan = len(self.intervention_buffer) >= self.H_h\n"
    new_can = (
        "        # Experiment-only gate semantics: gate only controls permission to\n"
        "        # execute replanning; gamma_h is maintained independently as a rolling\n"
        "        # H_h-point history.\n"
        "        can_replan = bool(human_involved_pre) and (len(self.intervention_buffer) >= self.H_h)\n"
    )
    if old_update not in text:
        raise RuntimeError("Failed to locate _update_intervention_buffer in copied shared_env.py")
    if old_can not in text:
        raise RuntimeError("Failed to locate can_replan line in copied shared_env.py")
    text = text.replace(old_update, new_update, 1)
    text = text.replace(old_can, new_can, 1)

    with open(shared_env_path, "w", encoding="utf-8") as f:
        f.write(text)


def _prepare_cfg(
    cfg: dict,
    total_steps: int,
    save_interval: int,
    num_envs: int | None,
    torch_num_threads: int | None,
) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    cfg.setdefault("reward", {})

    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    reward_cfg = cfg["reward"]

    train_cfg["total_steps"] = int(total_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["resume_max_step"] = 0
    train_cfg["log_csv_path"] = "logs/train_log.csv"
    train_cfg["checkpoint_dir"] = "checkpoints"
    if save_interval > 0:
        train_cfg["save_interval"] = int(save_interval)
    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False
    if torch_num_threads is not None:
        train_cfg["torch_num_threads"] = int(torch_num_threads)

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())
    env_cfg["human_involvement_gate_enabled"] = True

    reward_cfg["w1"] = 3.0
    reward_cfg["beta"] = 0.5


def _run_train(runtime_dir: Path, python_exec: str, stdout_path: Path) -> int:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            [python_exec, "-u", "train.py"],
            cwd=str(runtime_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        return int(proc.wait())


def _read_last_row(csv_path: Path) -> Dict[str, str]:
    if not csv_path.exists():
        return {}
    with open(csv_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        rows = list(csv.DictReader(f))
    return rows[-1] if rows else {}


def _write_summary(path: Path, cfg: dict, last_row: Dict[str, str], exit_code: int) -> None:
    rows: List[Dict[str, str]] = [
        {
            "exit_code": str(exit_code),
            "total_steps": str(cfg["train"].get("total_steps", "")),
            "num_envs": str(cfg["train"].get("num_envs", "")),
            "reward_w1": str(cfg["reward"].get("w1", "")),
            "reward_beta": str(cfg["reward"].get("beta", "")),
            "gate_enabled": str(int(bool(cfg["env"].get("human_involvement_gate_enabled", False)))),
            "buffer_policy": "rolling_hh_independent_of_gate",
            "replan_gate_policy": "human_involved_and_buffer_full",
            "step_last": last_row.get("step", ""),
            "reward_last": last_row.get("avg_reward_per_step", ""),
            "replan_ratio_last": last_row.get("replan_ratio", ""),
            "can_replan_ratio_last": last_row.get("can_replan_ratio", ""),
            "trigger_given_can_last": last_row.get("trigger_given_can", ""),
            "invalid_trigger_rate_last": last_row.get("invalid_trigger_rate", ""),
            "mu_h_mean_last": last_row.get("mu_h_mean", ""),
            "mu_r_mean_last": last_row.get("mu_r_mean", ""),
            "std_h_mean_last": last_row.get("std_h_mean", ""),
            "std_r_mean_last": last_row.get("std_r_mean", ""),
            "angle_trig_last": last_row.get("angle_trig", ""),
            "approx_kl_d_last": last_row.get("approx_kl_d", ""),
            "approx_kl_c_last": last_row.get("approx_kl_c", ""),
            "update_early_stop_last": last_row.get("update_early_stop", ""),
        }
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Isolated 20M reward-tweak(beta=0.5)+gate-only-replan experiment runner."
    )
    p.add_argument("--total-steps", type=int, default=20_000_000)
    p.add_argument("--save-interval", type=int, default=500_000)
    p.add_argument("--num-envs", type=int, default=16)
    p.add_argument("--torch-num-threads", type=int, default=2)
    p.add_argument("--python-exec", type=str, default=sys.executable)
    p.add_argument("--output-root", type=str, default="")
    p.add_argument("--dry-run", action="store_true")
    return p


def main() -> int:
    args = _build_parser().parse_args()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_root:
        output_root = Path(args.output_root).resolve()
    else:
        output_root = (ROOT / "experiments" / f"reward_tweak_beta05_immediate_gate_{ts}").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    runtime_dir = output_root / "runtime_copy"
    _copy_runtime_tree(runtime_dir)

    cfg_path = runtime_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    _prepare_cfg(
        cfg,
        total_steps=args.total_steps,
        save_interval=args.save_interval,
        num_envs=args.num_envs,
        torch_num_threads=args.torch_num_threads,
    )
    _save_cfg(cfg_path, cfg)

    shared_env_copy = runtime_dir / "env" / "shared_env.py"
    _patch_gate_only_controls_replan(shared_env_copy)

    if args.dry_run:
        print(f"output_root={output_root}")
        print(f"runtime_dir={runtime_dir}")
        print(f"config_path={cfg_path}")
        print(f"patched_env={shared_env_copy}")
        return 0

    stdout_path = runtime_dir / "logs" / "train.stdout.log"
    exit_code = _run_train(runtime_dir, python_exec=args.python_exec, stdout_path=stdout_path)
    last_row = _read_last_row(runtime_dir / "logs" / "train_log.csv")
    _write_summary(output_root / "summary.csv", cfg, last_row, exit_code)

    print(f"output_root={output_root}")
    print(f"runtime_dir={runtime_dir}")
    print(f"stdout_log={stdout_path}")
    print(f"summary_csv={output_root / 'summary.csv'}")
    print(f"exit_code={exit_code}")
    return 0 if exit_code == 0 else exit_code


if __name__ == "__main__":
    raise SystemExit(main())
