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
from typing import Dict, List

import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON_DEFAULT = "/home/fin/miniconda3/envs/rl_shared/bin/python"
COPY_ITEMS = ["train.py", "config.yaml", "env", "planner", "model", "utils", "scripts"]
DEFAULT_MAP_BANK = (
    ROOT
    / "experiments"
    / "line_e_16to20_lenfilter_cap233_full20m_official_20260430_042827"
    / "runtime_copy"
    / "data"
    / "map_bank_20k"
)


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str] | None = None,
    log_path: Path | None = None,
) -> int:
    if log_path is None:
        print("[cmd]", " ".join(cmd), flush=True)
        return int(subprocess.run(cmd, cwd=str(cwd), env=env, check=True).returncode)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[cmd]", " ".join(cmd), "| log:", str(log_path), flush=True)
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return int(p.wait())


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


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


def _link_map_bank(runtime: Path, src_map_bank: Path):
    dst = runtime / "data" / "map_bank_20k"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_symlink() or dst.is_file():
            dst.unlink(missing_ok=True)
        else:
            shutil.rmtree(dst, ignore_errors=True)
    os.symlink(str(src_map_bank.resolve()), str(dst), target_is_directory=True)


def _prepare_line_cfg(
    runtime: Path,
    *,
    line_name: str,
    total_steps: int,
    save_interval: int,
    reward_mode: str,
):
    cfg_path = runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    t = cfg["train"]
    e = cfg["env"]

    t["resume_from_checkpoint"] = False
    t["resume_max_step"] = 0
    t["rebuild_map_bank_before_train"] = False
    t["total_steps"] = int(total_steps)
    t["save_interval"] = int(save_interval)
    t["checkpoint_dir"] = "checkpoints"
    t["log_csv_path"] = f"logs/train_log_line_{line_name.lower()}_15m.csv"

    # Ensure isolated line uses disk map bank from runtime symlink.
    e["use_disk_map_bank"] = True
    e["disk_map_bank_dir"] = str((runtime / "data" / "map_bank_20k").resolve())

    # C/D only differ at decision reward aggregation mode.
    # C: reconstruct (legacy)
    # D: mean over inner-steps
    e["decision_reward_aggregate_mode"] = str(reward_mode)

    _save_cfg(cfg_path, cfg)


def _gpu_guard(python_bin: str, runtime: Path):
    rc = subprocess.run(
        [
            python_bin,
            "-c",
            "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 2)",
        ],
        cwd=str(runtime),
    ).returncode
    if int(rc) != 0:
        raise RuntimeError("GPU check failed: torch.cuda.is_available() == False")


def _csv_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        return sum(1 for _ in csv.DictReader(f))


def _smoke_validate(
    *,
    runtime: Path,
    python_bin: str,
    line_name: str,
    smoke_steps: int,
    require_gpu: bool,
) -> dict:
    cfg_path = runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    bak = json.loads(json.dumps(cfg))

    cfg["train"]["total_steps"] = int(smoke_steps)
    cfg["train"]["save_interval"] = int(max(smoke_steps, 1024))
    cfg["train"]["log_csv_path"] = f"logs/train_log_line_{line_name.lower()}_smoke.csv"
    cfg["train"]["resume_from_checkpoint"] = False
    cfg["train"]["resume_max_step"] = 0
    _save_cfg(cfg_path, cfg)

    run_log = runtime.parent / "validation" / f"smoke_line_{line_name.lower()}.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if require_gpu:
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    rc = _run([python_bin, "-u", "train.py"], cwd=runtime, env=env, log_path=run_log)

    txt = run_log.read_text(encoding="utf-8", errors="replace") if run_log.exists() else ""
    has_cuda = ("Device: cuda" in txt) or ("Device: cuda:0" in txt)
    smoke_csv = runtime / "logs" / f"train_log_line_{line_name.lower()}_smoke.csv"
    rows = _csv_rows(smoke_csv)

    _save_cfg(cfg_path, bak)
    return {
        "rc": int(rc),
        "has_cuda_banner": bool(has_cuda),
        "smoke_rows": int(rows),
        "smoke_log": str(run_log),
        "smoke_csv": str(smoke_csv),
    }


def _run_full_line(runtime: Path, python_bin: str, line_name: str):
    log_path = runtime.parent / "logs" / f"train_stdout_line_{line_name.lower()}.log"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
    return _run([python_bin, "-u", "train.py"], cwd=runtime, env=env, log_path=log_path)


def main():
    ap = argparse.ArgumentParser(
        description="Isolated C/D 15M runner: D only changes rollout_decision reward aggregation."
    )
    ap.add_argument(
        "--output-root",
        type=str,
        default=str(ROOT / "experiments"),
    )
    ap.add_argument(
        "--name",
        type=str,
        default="line_cd_15m_reward_agg",
    )
    ap.add_argument(
        "--python-bin",
        type=str,
        default=PYTHON_DEFAULT,
    )
    ap.add_argument(
        "--map-bank",
        type=str,
        default=str(DEFAULT_MAP_BANK),
    )
    ap.add_argument("--total-steps", type=int, default=15_000_000)
    ap.add_argument("--save-interval", type=int, default=500_000)
    # Need at least one PPO update row (decision interval=5, batch_size~4096 => ~20480 env-steps).
    ap.add_argument("--smoke-steps", type=int, default=24576)
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--skip-full-run", action="store_true")
    ap.add_argument("--require-gpu", action="store_true", default=True)
    ap.add_argument("--no-require-gpu", dest="require_gpu", action="store_false")
    args = ap.parse_args()

    map_bank = Path(args.map_bank).resolve()
    if not map_bank.exists():
        raise FileNotFoundError(f"map bank not found: {map_bank}")

    exp_root = Path(args.output_root).resolve() / f"{args.name}_{_ts()}"
    exp_root.mkdir(parents=True, exist_ok=True)

    manifest = {
        "experiment_root": str(exp_root),
        "source_root": str(ROOT),
        "map_bank": str(map_bank),
        "total_steps": int(args.total_steps),
        "save_interval": int(args.save_interval),
        "lines": {},
    }

    for line_name, mode in (("C", "reconstruct"), ("D", "mean")):
        line_dir = exp_root / f"line_{line_name.lower()}"
        runtime = line_dir / "runtime_copy"
        _copy_runtime(runtime)
        _link_map_bank(runtime, map_bank)
        _prepare_line_cfg(
            runtime,
            line_name=line_name,
            total_steps=int(args.total_steps),
            save_interval=int(args.save_interval),
            reward_mode=mode,
        )
        manifest["lines"][line_name] = {
            "runtime": str(runtime),
            "reward_mode": mode,
            "status": "prepared",
        }

    if args.require_gpu:
        # One guard is enough because both lines share same runtime dependencies.
        _gpu_guard(args.python_bin, Path(manifest["lines"]["C"]["runtime"]))

    if not args.skip_smoke:
        for line_name in ("C", "D"):
            runtime = Path(manifest["lines"][line_name]["runtime"])
            smoke = _smoke_validate(
                runtime=runtime,
                python_bin=args.python_bin,
                line_name=line_name,
                smoke_steps=int(args.smoke_steps),
                require_gpu=bool(args.require_gpu),
            )
            manifest["lines"][line_name]["smoke"] = smoke
            if smoke["rc"] != 0:
                manifest["lines"][line_name]["status"] = "smoke_failed"
                with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                raise RuntimeError(f"smoke failed on line {line_name}: {smoke}")
            if int(smoke["smoke_rows"]) <= 0:
                manifest["lines"][line_name]["status"] = "smoke_failed_no_log_rows"
                with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                raise RuntimeError(
                    f"line {line_name} smoke produced no train_log rows; increase --smoke-steps"
                )
            if args.require_gpu and (not smoke["has_cuda_banner"]):
                manifest["lines"][line_name]["status"] = "smoke_failed_gpu_banner_missing"
                with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                raise RuntimeError(
                    f"line {line_name} smoke log did not show CUDA banner; aborting"
                )
            manifest["lines"][line_name]["status"] = "smoke_passed"

    if not args.skip_full_run:
        # Auto run C then D sequentially, no manual intervention.
        for line_name in ("C", "D"):
            runtime = Path(manifest["lines"][line_name]["runtime"])
            rc = _run_full_line(runtime, args.python_bin, line_name)
            manifest["lines"][line_name]["full_run_rc"] = int(rc)
            manifest["lines"][line_name]["status"] = "finished" if rc == 0 else "failed"
            if rc != 0:
                with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                raise RuntimeError(f"line {line_name} full run failed, rc={rc}")

    manifest["status"] = "done"
    with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("[DONE] C/D isolated experiment ready.")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
