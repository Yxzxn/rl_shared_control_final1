#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DEFAULT = "/home/fin/miniconda3/envs/rl_shared/bin/python"
C_RUNTIME_DEFAULT = (
    ROOT
    / "experiments"
    / "line_cd_15m_reward_agg_formal_20260502_050603"
    / "line_c"
    / "runtime_copy"
)
ORACLE_TRACE_DEFAULT = (
    ROOT
    / "diagnostics"
    / "oracle_best_khr_trace_isolated_official_64x16_full_episode_20260503"
    / "per_decision_trace.csv"
)
COPY_ITEMS = ["train.py", "config.yaml", "env", "planner", "model", "utils", "scripts", "data"]


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


def _last_step(csv_path: Path) -> int:
    if not csv_path.exists():
        return -1
    last = None
    with open(csv_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.DictReader(f)
        for row in r:
            last = row
    if last is None:
        return -1
    try:
        return int(float(last.get("step", -1)))
    except Exception:
        return -1


def _run(cmd: List[str], cwd: Path, env: Dict[str, str] | None = None, log_path: Path | None = None) -> int:
    if log_path is None:
        print("[cmd]", " ".join(cmd), flush=True)
        return int(subprocess.run(cmd, cwd=str(cwd), env=env, check=True).returncode)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[cmd]", " ".join(cmd), "| log:", str(log_path), flush=True)
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
        return int(p.wait())


def _copy_runtime(dst_runtime: Path):
    dst_runtime.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = ROOT / item
        if not src.exists():
            raise FileNotFoundError(f"missing source item: {src}")
        dst = dst_runtime / item
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def _read_cuda_banner(log_path: Path) -> bool:
    if not log_path.exists():
        return False
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    return ("Device: cuda" in txt) or ("Device: cuda:0" in txt)


def _csv_has_fields(path: Path, fields: List[str]) -> Tuple[bool, List[str]]:
    if not path.exists():
        return False, fields
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        r = csv.reader(f)
        header = next(r, [])
    miss = [k for k in fields if k not in header]
    return len(miss) == 0, miss


def _prepare_c_resume(c_runtime: Path, total_steps: int, resume_step: int) -> dict:
    cfg_path = c_runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    t = cfg.setdefault("train", {})
    log_path = c_runtime / str(t.get("log_csv_path", "logs/train_log.csv"))
    ckpt_path = c_runtime / str(t.get("checkpoint_dir", "checkpoints")) / f"model_step_{int(resume_step)}.pth"

    if not log_path.exists():
        raise RuntimeError(f"C line log missing: {log_path}")
    if not ckpt_path.exists():
        raise RuntimeError(f"C line resume checkpoint missing: {ckpt_path}")

    last = _last_step(log_path)
    if last < 0:
        raise RuntimeError(f"C line log has no valid step rows: {log_path}")

    print("[C-Preflight] resume_checkpoint:", ckpt_path)
    print("[C-Preflight] log_path:", log_path)
    print("[C-Preflight] log_last_step:", last)
    print("[C-Preflight] total_steps(target):", int(total_steps))

    # Strict safety gates.
    if last < int(0.9 * resume_step):
        raise RuntimeError(
            f"C line last_step too small ({last}) for requested resume_step={resume_step}; abort to avoid bad resume."
        )

    t["resume_from_checkpoint"] = True
    t["resume_max_step"] = int(resume_step)
    t["total_steps"] = int(total_steps)
    if "max_train_steps" in t:
        t["max_train_steps"] = int(total_steps)
    if "total_env_steps" in t:
        t["total_env_steps"] = int(total_steps)

    _save_cfg(cfg_path, cfg)

    # Post-check: reject dangerous states before run.
    cfg2 = _load_cfg(cfg_path)
    t2 = cfg2["train"]
    if not bool(t2.get("resume_from_checkpoint", False)):
        raise RuntimeError("C line config would re-init model (resume_from_checkpoint=False).")
    if int(t2.get("resume_max_step", 0)) != int(resume_step):
        raise RuntimeError("C line resume_max_step mismatch after update.")
    if int(t2.get("total_steps", 0)) != int(total_steps):
        raise RuntimeError("C line total_steps mismatch after update.")

    return {
        "cfg_path": str(cfg_path),
        "log_path": str(log_path),
        "resume_checkpoint": str(ckpt_path),
        "last_step": int(last),
        "total_steps": int(total_steps),
    }


def _build_oracle_dataset(python_bin: str, runtime: Path, map_bank_dir: Path, trace_csv: Path, out_npz: Path) -> None:
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_bin,
        "-u",
        "scripts/build_oracle_bc_dataset.py",
        "--config",
        str(runtime / "config.yaml"),
        "--map-bank",
        str(map_bank_dir),
        "--oracle-trace",
        str(trace_csv),
        "--output",
        str(out_npz),
        "--max-samples",
        "120000",
    ]
    rc = _run(cmd, cwd=runtime)
    if rc != 0 or (not out_npz.exists()):
        raise RuntimeError(f"oracle BC dataset build failed rc={rc}: {out_npz}")


def _prepare_d_runtime(
    d_runtime: Path,
    *,
    d_total_steps: int,
    map_bank_dir: Path,
    oracle_trace_csv: Path,
    python_bin: str,
) -> dict:
    _copy_runtime(d_runtime)

    cfg_path = d_runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    t = cfg.setdefault("train", {})
    e = cfg.setdefault("env", {})
    r = cfg.setdefault("reward", {})

    # D from scratch.
    t["resume_from_checkpoint"] = False
    t["resume_max_step"] = 0
    t["total_steps"] = int(d_total_steps)
    if "max_train_steps" in t:
        t["max_train_steps"] = int(d_total_steps)
    if "total_env_steps" in t:
        t["total_env_steps"] = int(d_total_steps)
    t["log_csv_path"] = "logs/train_log_line_d_oracle.csv"
    t["checkpoint_dir"] = "checkpoints"

    # Keep original C-line structure (no AB/split encoder route).
    t["split_update_enabled"] = False
    t["split_actor_encoders"] = False

    # Oracle BC config.
    oracle_npz = d_runtime / "data" / "oracle" / "oracle_bc_dataset.npz"
    t["oracle_bc_enabled"] = True
    t["oracle_bc_d_coef_start"] = 0.20
    t["oracle_bc_d_coef_end"] = 0.03
    t["oracle_bc_c_coef_start"] = 0.10
    t["oracle_bc_c_coef_end"] = 0.02
    t["oracle_bc_decay_steps"] = 5_000_000
    t["oracle_bc_dataset_npz"] = str(oracle_npz)
    t["oracle_bc_batch_size"] = int(max(256, int(t.get("mini_batch_size", 1024))))

    # Trigger cost (extra small penalty, does not replace base reward terms).
    r["trigger_cost_enabled"] = True
    r["trigger_cost_alpha"] = 0.035

    # Low-value adjacent replan penalty: enable with small coefficients.
    r["low_value_replan_penalty_enabled"] = True
    r["low_value_replan_head_points"] = 20
    r["low_value_replan_d0"] = 0.30
    r["low_value_replan_alpha_base"] = 0.05
    r["low_value_replan_alpha_extra"] = 0.03

    # Keep map generation / human traj / replanning untouched; only point to bank.
    e["use_disk_map_bank"] = True
    e["disk_map_bank_dir"] = str(map_bank_dir)

    _save_cfg(cfg_path, cfg)

    # Build offline oracle BC dataset using existing oracle trace.
    _build_oracle_dataset(
        python_bin=python_bin,
        runtime=d_runtime,
        map_bank_dir=map_bank_dir,
        trace_csv=oracle_trace_csv,
        out_npz=oracle_npz,
    )

    return {
        "cfg_path": str(cfg_path),
        "oracle_npz": str(oracle_npz),
        "total_steps": int(d_total_steps),
    }


def _smoke_d(python_bin: str, d_runtime: Path, smoke_steps: int = 24576) -> dict:
    cfg_path = d_runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    bak = json.loads(json.dumps(cfg))

    cfg["train"]["total_steps"] = int(smoke_steps)
    cfg["train"]["save_interval"] = int(max(smoke_steps, 1024))
    cfg["train"]["log_csv_path"] = "logs/train_log_line_d_oracle_smoke.csv"
    cfg["train"]["resume_from_checkpoint"] = False
    cfg["train"]["resume_max_step"] = 0
    _save_cfg(cfg_path, cfg)

    log_path = d_runtime.parent / "validation" / "smoke_line_d_oracle.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    rc = _run([python_bin, "-u", "train.py"], cwd=d_runtime, env=env, log_path=log_path)

    smoke_csv = d_runtime / "logs" / "train_log_line_d_oracle_smoke.csv"
    rows = 0
    if smoke_csv.exists():
        with open(smoke_csv, "r", encoding="utf-8", newline="", errors="replace") as f:
            rows = sum(1 for _ in csv.DictReader(f))

    must_cols = [
        "oracle_recall",
        "oracle_false_positive_rate",
        "oracle_precision",
        "bc_loss_d",
        "bc_loss_c",
        "trigger_cost_mean",
        "low_value_replan_penalty_mean",
        "exec_sample_count",
        "exec_sample_ratio",
        "skip_update_c_batch_count",
    ]
    has_cols, miss_cols = _csv_has_fields(smoke_csv, must_cols)

    _save_cfg(cfg_path, bak)

    if rc != 0:
        raise RuntimeError(f"D smoke failed rc={rc} log={log_path}")
    if rows <= 0:
        raise RuntimeError("D smoke produced zero train_log rows")
    if not _read_cuda_banner(log_path):
        raise RuntimeError("D smoke missing CUDA banner")
    if not has_cols:
        raise RuntimeError(f"D smoke log missing required columns: {miss_cols}")

    return {
        "rc": int(rc),
        "rows": int(rows),
        "smoke_log": str(log_path),
        "smoke_csv": str(smoke_csv),
    }


def _launch_background(python_bin: str, runtime: Path, session_name: str):
    cmd = f"cd {runtime} && {python_bin} -u train.py"
    rc = subprocess.run(["tmux", "new-session", "-d", "-s", session_name, cmd]).returncode
    if rc != 0:
        raise RuntimeError(f"failed to start tmux session: {session_name}")


def main():
    ap = argparse.ArgumentParser(description="C: 15M->25M resume + D: oracle-aux from scratch (isolated).")
    ap.add_argument("--c-runtime", type=str, default=str(C_RUNTIME_DEFAULT))
    ap.add_argument("--c-total-steps", type=int, default=25_000_000)
    ap.add_argument("--c-resume-step", type=int, default=15_000_000)
    ap.add_argument("--d-total-steps", type=int, default=20_000_000)
    ap.add_argument("--python-bin", type=str, default=PYTHON_DEFAULT)
    ap.add_argument("--oracle-trace", type=str, default=str(ORACLE_TRACE_DEFAULT))
    ap.add_argument("--output-root", type=str, default=str(ROOT / "experiments"))
    ap.add_argument("--name", type=str, default="line_cd_c25_d_oracle_formal")
    ap.add_argument("--smoke", action="store_true", default=True)
    ap.add_argument("--no-smoke", dest="smoke", action="store_false")
    ap.add_argument("--start-c", action="store_true", default=False)
    ap.add_argument("--start-d", action="store_true", default=False)
    args = ap.parse_args()

    c_runtime = Path(args.c_runtime).resolve()
    if not c_runtime.exists():
        raise FileNotFoundError(c_runtime)

    # -------- C line strict preflight/update --------
    c_info = _prepare_c_resume(
        c_runtime=c_runtime,
        total_steps=int(args.c_total_steps),
        resume_step=int(args.c_resume_step),
    )

    c_cfg = _load_cfg(c_runtime / "config.yaml")
    map_bank_dir = Path(c_cfg.get("env", {}).get("disk_map_bank_dir", "")).resolve()
    if not map_bank_dir.exists():
        raise RuntimeError(f"C line map bank missing: {map_bank_dir}")

    # -------- D line isolated runtime --------
    exp_root = Path(args.output_root).resolve() / f"{args.name}_{_ts()}"
    d_runtime = exp_root / "line_d" / "runtime_copy"
    d_info = _prepare_d_runtime(
        d_runtime=d_runtime,
        d_total_steps=int(args.d_total_steps),
        map_bank_dir=map_bank_dir,
        oracle_trace_csv=Path(args.oracle_trace).resolve(),
        python_bin=args.python_bin,
    )

    smoke_info = None
    if args.smoke:
        smoke_info = _smoke_d(args.python_bin, d_runtime)

    # Launchers are opt-in, never forced.
    sessions = {}
    if args.start_c:
        sess = f"c25_resume_{_ts()}"
        _launch_background(args.python_bin, c_runtime, sess)
        sessions["c"] = sess
    if args.start_d:
        sess = f"d_oracle_{_ts()}"
        _launch_background(args.python_bin, d_runtime, sess)
        sessions["d"] = sess

    # Required startup prints for D line.
    d_cfg = _load_cfg(d_runtime / "config.yaml")
    print("[D-Launch-Info] hppo.py path:", d_runtime / "model" / "hppo.py")
    print("[D-Launch-Info] network.py path:", d_runtime / "model" / "network.py")
    print("[D-Launch-Info] oracle_bc_enabled:", bool(d_cfg["train"].get("oracle_bc_enabled", False)))
    print("[D-Launch-Info] trigger_cost_enabled:", bool(d_cfg["reward"].get("trigger_cost_enabled", False)))
    print(
        "[D-Launch-Info] low_value_replan_penalty_enabled:",
        bool(d_cfg["reward"].get("low_value_replan_penalty_enabled", False)),
    )
    print("[D-Launch-Info] total_steps:", int(d_cfg["train"].get("total_steps", 0)))
    print("[D-Launch-Info] checkpoint_dir:", d_runtime / str(d_cfg["train"].get("checkpoint_dir", "checkpoints")))
    print("[D-Launch-Info] log_path:", d_runtime / str(d_cfg["train"].get("log_csv_path", "logs/train_log.csv")))

    manifest = {
        "experiment_root": str(exp_root),
        "c_line": c_info,
        "d_line": d_info,
        "smoke": smoke_info,
        "sessions": sessions,
    }
    exp_root.mkdir(parents=True, exist_ok=True)
    with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("[OK] Prepared C/D formal experiment.")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
