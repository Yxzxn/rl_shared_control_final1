#!/usr/bin/env python3
import argparse
import copy
import csv
import json
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import yaml

FIELDS_TO_CHECK = [
    "prob_replan_mean",
    "logit_gap_mean",
    "adv_mean_a0",
    "adv_mean_a1",
    "ratio_d_mean",
    "old_logp_d_mean",
    "new_logp_d_mean",
]

LINE_INTENT = {
    "A": "固定低离散熵",
    "B": "冻结连续头(continuous_mu/logstd LR=0)",
    "C": "A+B 组合诊断",
    "D": "离散KL收紧(target_kl_d=0.015)",
    "E": "离散KL强收紧(target_kl_d=0.010)",
    "F": "离散头低学习率(discrete_lr=base*0.3)",
    "G": "shared policy encoder低学习率(shared_policy_lr=base*0.3)",
    "H": "冻结shared policy encoder",
    "I": "离散头action-wise advantage centering",
}


def run_cmd(cmd, cwd=None, log_path=None, env=None):
    if log_path is None:
        return subprocess.run(cmd, cwd=cwd, env=env, check=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        rc = proc.wait()
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)


def copy_runtime(src_runtime: Path, dst_runtime: Path):
    ignore = shutil.ignore_patterns(
        "__pycache__",
        ".pytest_cache",
        "logs",
        "checkpoints",
        "checkpoints_*",
        "*.pyc",
    )
    shutil.copytree(src_runtime, dst_runtime, ignore=ignore)


def load_yaml(p: Path):
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj, p: Path):
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


def extract_step(ckpt_path: Path) -> int:
    name = ckpt_path.name
    part = name.replace("model_step_", "").replace(".pth", "")
    return int(part)


def copy_seed_checkpoint(base_ckpt: Path, dst_ckpt_dir: Path):
    dst_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_ckpt_dir / f"model_step_{extract_step(base_ckpt)}.pth"
    shutil.copy2(base_ckpt, dst)


def apply_common(cfg, resume_step, total_steps, log_csv, ckpt_dir):
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    t["rebuild_map_bank_before_train"] = False
    t["resume_from_checkpoint"] = True
    t["resume_max_step"] = int(resume_step)
    t["total_steps"] = int(total_steps)
    t["save_interval"] = int(t.get("save_interval", 500000))
    t["log_csv_path"] = str(log_csv)
    t["checkpoint_dir"] = str(ckpt_dir)
    return cfg


def apply_line_variant(cfg, line_name):
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    base_lr = float(t.get("lr", 1e-4))

    if line_name in ("A", "C"):
        t["entropy_adapt_enabled"] = False
        t["anti_collapse_enabled"] = False
        t["entropy_coef_d_fixed"] = 0.001
        t["entropy_coef_d"] = 0.001

    if line_name in ("B", "C"):
        t["continuous_mu_lr"] = 0.0
        t["continuous_logstd_lr"] = 0.0

    if line_name == "D":
        t["target_kl_d"] = 0.015

    if line_name == "E":
        t["target_kl_d"] = 0.010

    if line_name == "F":
        t["discrete_lr"] = base_lr * 0.3

    if line_name == "G":
        t["shared_policy_lr"] = base_lr * 0.3

    if line_name == "H":
        t["freeze_shared_policy_encoder"] = True

    if line_name == "I":
        t["discrete_action_adv_centering"] = True

    return cfg


def check_csv(csv_path: Path):
    if not csv_path.exists():
        return False, {"error": "csv_not_found"}
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    if len(rows) == 0:
        return False, {"error": "csv_empty"}

    summary = {"rows": len(rows)}
    ok = True
    for k in FIELDS_TO_CHECK:
        vals = []
        bad = 0
        for r in rows:
            try:
                v = float(r[k])
            except Exception:
                bad += 1
                continue
            if math.isnan(v) or math.isinf(v):
                bad += 1
                continue
            vals.append(v)
        if len(vals) == 0:
            ok = False
            summary[k] = {"valid": 0, "nan_or_inf": bad, "nonzero": 0}
            continue
        nz = sum(1 for v in vals if abs(v) > 1e-12)
        if nz == 0:
            ok = False
        summary[k] = {
            "valid": len(vals),
            "nan_or_inf": bad,
            "nonzero": nz,
            "min": min(vals),
            "max": max(vals),
            "mean": sum(vals) / len(vals),
        }
    return ok, summary


def line_run_plan(line_name: str, args, base_ckpt: Path):
    # Default: from common base checkpoint/resume step.
    plan = {
        "checkpoint": base_ckpt,
        "resume_step": int(args.resume_step),
        "total_steps": int(args.total_steps),
        "log_csv": Path("logs") / f"train_log_line_{line_name.lower()}.csv",
    }
    # A can optionally continue from a 6M checkpoint without overwriting old logs.
    if line_name == "A" and args.line_a_resume_checkpoint.strip():
        plan["checkpoint"] = Path(args.line_a_resume_checkpoint).resolve()
        plan["resume_step"] = int(args.line_a_resume_step)
        plan["total_steps"] = int(args.line_a_total_steps)
        plan["log_csv"] = Path("logs") / "train_log_line_a_resume.csv"
    return plan


def prepare_line(src_runtime: Path, exp_root: Path, line_name: str, base_cfg, run_plan):
    line_dir = exp_root / f"line_{line_name}"
    runtime_dir = line_dir / "runtime_copy"
    if line_dir.exists():
        shutil.rmtree(line_dir)
    line_dir.mkdir(parents=True, exist_ok=True)

    copy_runtime(src_runtime, runtime_dir)
    cfg = apply_common(
        base_cfg,
        resume_step=run_plan["resume_step"],
        total_steps=run_plan["total_steps"],
        log_csv=run_plan["log_csv"],
        ckpt_dir=Path("checkpoints"),
    )
    cfg = apply_line_variant(cfg, line_name)
    dump_yaml(cfg, runtime_dir / "config.yaml")

    note = {
        "line": line_name,
        "intent": LINE_INTENT[line_name],
        "fields": FIELDS_TO_CHECK,
        "resume_step": int(run_plan["resume_step"]),
        "total_steps": int(run_plan["total_steps"]),
        "seed_checkpoint": str(run_plan["checkpoint"]),
    }
    with open(line_dir / "README.json", "w", encoding="utf-8") as f:
        json.dump(note, f, ensure_ascii=False, indent=2)

    return line_dir, runtime_dir


def run_precheck(runtime_dir: Path, python_bin: str, resume_step: int, precheck_updates: int, report_path: Path):
    cfg_path = runtime_dir / "config.yaml"
    cfg = load_yaml(cfg_path)
    cfg_pre = copy.deepcopy(cfg)
    decision_interval = max(
        1, int(round(float(cfg_pre["env"]["T_decision"]) / max(float(cfg_pre["env"]["delta_t"]), 1e-9)))
    )
    batch_size = int(cfg_pre["train"].get("batch_size", 4096))
    steps_per_update = batch_size * decision_interval
    cfg_pre["train"]["total_steps"] = int(resume_step + precheck_updates * steps_per_update + 512)
    cfg_pre["train"]["save_interval"] = int(10**9)
    cfg_pre["train"]["log_csv_path"] = "logs/train_log_precheck.csv"
    dump_yaml(cfg_pre, cfg_path)

    try:
        precheck_log = runtime_dir.parent / "logs" / "precheck_stdout.log"
        run_cmd([python_bin, "-u", "train.py"], cwd=str(runtime_dir), log_path=precheck_log)

        ok, summary = check_csv(runtime_dir / "logs" / "train_log_precheck.csv")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return ok, summary
    finally:
        dump_yaml(cfg, cfg_path)


def run_full(runtime_dir: Path, python_bin: str):
    run_log = runtime_dir.parent / "logs" / "train_stdout.log"
    run_cmd([python_bin, "-u", "train.py"], cwd=str(runtime_dir), log_path=run_log)


def main():
    ap = argparse.ArgumentParser(description="Isolated multi-line diagnostic runner from same 5M checkpoint")
    ap.add_argument("--source-runtime", type=str,
                    default="/home/fin/rl_shared_control_final1/subtrain3/experiments/discrete_diag_logging_20260428_183634/runtime_copy")
    ap.add_argument("--base-checkpoint", type=str,
                    default="/home/fin/rl_shared_control_final1/subtrain3/experiments/discrete_diag_logging_20260428_183634/runtime_copy/checkpoints_8m_diag/model_step_5000000.pth")
    ap.add_argument("--output-root", type=str, default="")
    ap.add_argument("--python-bin", type=str,
                    default="/home/fin/miniconda3/envs/rl_shared/bin/python")
    ap.add_argument("--resume-step", type=int, default=5000000)
    ap.add_argument("--total-steps", type=int, default=7000000)
    ap.add_argument("--precheck-updates", type=int, default=3)
    ap.add_argument("--skip-precheck", action="store_true")
    ap.add_argument("--run-order", type=str, default="A,D,E,F,G,H,I")
    ap.add_argument("--line-a-resume-checkpoint", type=str,
                    default="")
    ap.add_argument("--line-a-resume-step", type=int, default=6000000)
    ap.add_argument("--line-a-total-steps", type=int, default=7000000)
    args = ap.parse_args()

    src_runtime = Path(args.source_runtime).resolve()
    base_ckpt = Path(args.base_checkpoint).resolve()
    if not src_runtime.exists():
        raise FileNotFoundError(f"source runtime not found: {src_runtime}")
    if not base_ckpt.exists():
        raise FileNotFoundError(f"base checkpoint not found: {base_ckpt}")

    if args.line_a_resume_checkpoint.strip():
        a_ckpt = Path(args.line_a_resume_checkpoint).resolve()
        if not a_ckpt.exists():
            raise FileNotFoundError(f"line A resume checkpoint not found: {a_ckpt}")

    if args.output_root.strip():
        exp_root = Path(args.output_root).resolve()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_root = Path(f"/home/fin/rl_shared_control_final1/subtrain3/experiments/discrete_diag_multi_from5m_{ts}").resolve()
    exp_root.mkdir(parents=True, exist_ok=True)

    base_cfg = load_yaml(src_runtime / "config.yaml")

    run_order = [x.strip().upper() for x in args.run_order.split(",") if x.strip()]
    valid = set(LINE_INTENT.keys())
    if any(x not in valid for x in run_order):
        raise ValueError(f"run_order must be subset of {sorted(valid)}")

    manifest = {
        "source_runtime": str(src_runtime),
        "base_checkpoint": str(base_ckpt),
        "resume_step": args.resume_step,
        "total_steps": args.total_steps,
        "precheck_updates": args.precheck_updates,
        "run_order": run_order,
        "lines": {},
    }

    print(f"[INFO] experiment root: {exp_root}")
    print(f"[INFO] source runtime: {src_runtime}")
    print(f"[INFO] base checkpoint: {base_ckpt}")

    # Prepare and precheck.
    for line in run_order:
        plan = line_run_plan(line, args, base_ckpt)
        print(f"[SETUP] line {line}")
        line_dir, runtime_dir = prepare_line(
            src_runtime=src_runtime,
            exp_root=exp_root,
            line_name=line,
            base_cfg=base_cfg,
            run_plan=plan,
        )
        copy_seed_checkpoint(plan["checkpoint"], runtime_dir / "checkpoints")

        line_entry = {
            "line_dir": str(line_dir),
            "runtime_dir": str(runtime_dir),
            "status": "prepared",
            "resume_step": int(plan["resume_step"]),
            "total_steps": int(plan["total_steps"]),
            "seed_checkpoint": str(plan["checkpoint"]),
        }

        if not args.skip_precheck:
            print(f"[PRECHECK] line {line} ...")
            ok, summary = run_precheck(
                runtime_dir=runtime_dir,
                python_bin=args.python_bin,
                resume_step=int(plan["resume_step"]),
                precheck_updates=args.precheck_updates,
                report_path=line_dir / "logs" / "precheck_report.json",
            )
            line_entry["precheck_ok"] = bool(ok)
            line_entry["precheck_summary"] = summary
            if not ok:
                line_entry["status"] = "precheck_failed"
                manifest["lines"][line] = line_entry
                with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
                    json.dump(manifest, f, ensure_ascii=False, indent=2)
                raise RuntimeError(f"Precheck failed on line {line}. See {line_dir / 'logs' / 'precheck_report.json'}")
            print(f"[PRECHECK] line {line} passed")

        manifest["lines"][line] = line_entry

    with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Full runs (sequential): no manual intervention.
    for line in run_order:
        runtime_dir = Path(manifest["lines"][line]["runtime_dir"])
        rs = int(manifest["lines"][line]["resume_step"])
        ts = int(manifest["lines"][line]["total_steps"])
        print(f"[RUN] line {line} full training {rs}->{ts}")
        run_full(runtime_dir=runtime_dir, python_bin=args.python_bin)
        manifest["lines"][line]["status"] = "finished"
        with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"[DONE] line {line}")

    manifest["status"] = "all_finished"
    manifest["finished_at"] = datetime.now().isoformat()
    with open(exp_root / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print("[ALL DONE] multi-line diagnostics finished.")
    print(f"[PATH] {exp_root}")


if __name__ == "__main__":
    main()
