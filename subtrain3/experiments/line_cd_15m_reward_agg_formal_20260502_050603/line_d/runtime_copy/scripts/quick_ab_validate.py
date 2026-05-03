#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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


def _to_float(value):
    try:
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _safe_mean(values):
    xs = [x for x in values if x is not None]
    if not xs:
        return None
    return sum(xs) / float(len(xs))


def _fmt(value, digits=6):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _copy_runtime_tree(dst: Path):
    for item in COPY_ITEMS:
        src = ROOT / item
        out = dst / item
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _load_cfg(cfg_path: Path):
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(cfg_path: Path, cfg):
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _apply_quick_run_defaults(cfg, total_steps, num_envs):
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    t = cfg["train"]
    e = cfg["env"]

    t["total_steps"] = int(total_steps)
    t["resume_from_checkpoint"] = False
    # Prevent periodic checkpoint noise in quick validation runs.
    t["save_interval"] = int(max(int(total_steps) + 1000000, 2000000))
    t["num_envs"] = int(num_envs)
    t["auto_num_envs"] = False

    e["use_disk_map_bank"] = True
    e["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _apply_variant_ablation(cfg):
    cfg.setdefault("train", {})
    t = cfg["train"]

    # Variant B: relax extra stabilizers so reward objective dominates.
    t["kl_precheck_enabled"] = False
    t["kl_guard_enabled"] = False
    t["kl_rollback_enabled"] = False

    t["entropy_adapt_enabled"] = False
    t["anti_collapse_enabled"] = False

    t["entropy_coef_d_fixed"] = float(t.get("entropy_coef_d_fixed", t.get("entropy_coef_d", 0.04)))
    t["entropy_coef_c_fixed"] = float(t.get("entropy_coef_c_fixed", t.get("entropy_coef_c", 0.006)))


def _read_train_log(log_path: Path):
    rows = []
    if not log_path.exists():
        return rows
    with open(log_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({str(k).replace("\ufeff", "").replace("\r", ""): v for k, v in row.items()})
    return rows


def _window_stats(rows, n_last):
    if not rows:
        return {}
    tail_n = max(1, min(int(n_last), len(rows)))
    tail = rows[-tail_n:]

    keys = [
        "replan_ratio",
        "angle_trig",
        "trigger_given_can",
        "h_trig_mean",
        "r_trig_mean",
        "approx_kl",
        "approx_kl_d",
        "approx_kl_c",
        "update_early_stop",
        "kl_rollback_hits",
    ]
    out = {}
    for k in keys:
        out[k] = _safe_mean([_to_float(r.get(k)) for r in tail])
    out["rows_total"] = len(rows)
    out["rows_window"] = tail_n
    out["step_first"] = _to_float(rows[0].get("step"))
    out["step_last"] = _to_float(rows[-1].get("step"))
    return out


def _run_variant(label, variant_mode, run_root, total_steps, num_envs, window_n):
    run_dir = run_root / f"variant_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _copy_runtime_tree(run_dir)

    cfg_path = run_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    _apply_quick_run_defaults(cfg, total_steps=total_steps, num_envs=num_envs)
    if variant_mode == "ablation":
        _apply_variant_ablation(cfg)
    _save_cfg(cfg_path, cfg)

    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = logs_dir / "quick_ab_stdout.log"

    cmd = [sys.executable, "-u", "train.py"]
    env = os.environ.copy()

    exit_code = None
    with open(stdout_path, "w", encoding="utf-8") as out_f:
        # Use direct file redirection instead of PIPE reading. With forked
        # workers, inherited pipe FDs can delay EOF and make the parent hang.
        proc = subprocess.Popen(
            cmd,
            cwd=str(run_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        exit_code = proc.wait()

    train_log = run_dir / "logs" / "train_log.csv"
    rows = _read_train_log(train_log)
    stats = _window_stats(rows, n_last=window_n)

    result = {
        "variant": label,
        "mode": variant_mode,
        "status": "ok" if exit_code == 0 else "fail",
        "exit_code": exit_code,
        "run_dir": str(run_dir),
        "stdout_log": str(stdout_path),
        "train_log": str(train_log),
        "rows_total": stats.get("rows_total"),
        "rows_window": stats.get("rows_window"),
        "step_first": stats.get("step_first"),
        "step_last": stats.get("step_last"),
        "replan_ratio": stats.get("replan_ratio"),
        "angle_trig": stats.get("angle_trig"),
        "trigger_given_can": stats.get("trigger_given_can"),
        "h_trig_mean": stats.get("h_trig_mean"),
        "r_trig_mean": stats.get("r_trig_mean"),
        "approx_kl": stats.get("approx_kl"),
        "approx_kl_d": stats.get("approx_kl_d"),
        "approx_kl_c": stats.get("approx_kl_c"),
        "update_early_stop": stats.get("update_early_stop"),
        "kl_rollback_hits": stats.get("kl_rollback_hits"),
    }
    return result


def _write_summary_csv(rows, output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "mode",
        "status",
        "exit_code",
        "rows_total",
        "rows_window",
        "step_first",
        "step_last",
        "replan_ratio",
        "angle_trig",
        "trigger_given_can",
        "h_trig_mean",
        "r_trig_mean",
        "approx_kl",
        "approx_kl_d",
        "approx_kl_c",
        "update_early_stop",
        "kl_rollback_hits",
        "run_dir",
        "stdout_log",
        "train_log",
    ]
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            formatted = {}
            for key in fields:
                val = row.get(key)
                if key in {"variant", "mode", "status", "run_dir", "stdout_log", "train_log"}:
                    formatted[key] = _fmt(val, digits=6)
                else:
                    formatted[key] = _fmt(val, digits=6)
            w.writerow(formatted)


def _write_diff_csv(rows, output_csv: Path):
    if len(rows) < 2:
        return
    a, b = rows[0], rows[1]
    metrics = [
        "replan_ratio",
        "angle_trig",
        "trigger_given_can",
        "h_trig_mean",
        "r_trig_mean",
        "approx_kl",
        "approx_kl_d",
        "approx_kl_c",
        "update_early_stop",
        "kl_rollback_hits",
    ]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["metric", "A_current", "B_ablation", "B_minus_A"],
        )
        w.writeheader()
        for m in metrics:
            va = _to_float(a.get(m))
            vb = _to_float(b.get(m))
            diff = (vb - va) if (va is not None and vb is not None) else None
            w.writerow(
                {
                    "metric": m,
                    "A_current": _fmt(va),
                    "B_ablation": _fmt(vb),
                    "B_minus_A": _fmt(diff),
                }
            )


def main():
    parser = argparse.ArgumentParser(
        description="Quick A/B validation in isolated temp runs (no pollution to formal logs/checkpoints)."
    )
    parser.add_argument("--total-steps", type=int, default=120000, help="Training steps per variant.")
    parser.add_argument("--num-envs", type=int, default=12, help="Num envs per quick run.")
    parser.add_argument("--window-n", type=int, default=10, help="Tail window rows for summary metrics.")
    parser.add_argument(
        "--work-root",
        type=Path,
        default=None,
        help="Optional explicit temp work root. Default is auto-created in /tmp.",
    )
    args = parser.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.work_root is None:
        auto_root = tempfile.mkdtemp(prefix=f"subtrain2_quick_ab_{ts}_", dir="/tmp")
        work_root = Path(auto_root)
    else:
        work_root = args.work_root.resolve()
        work_root.mkdir(parents=True, exist_ok=True)

    print(f"work_root={work_root}")
    print("isolation_note=all training artifacts stay under work_root; formal subtrain2 logs/checkpoints are untouched")

    results = []
    results.append(
        _run_variant(
            label="A_current",
            variant_mode="current",
            run_root=work_root,
            total_steps=int(args.total_steps),
            num_envs=int(args.num_envs),
            window_n=int(args.window_n),
        )
    )
    results.append(
        _run_variant(
            label="B_ablation",
            variant_mode="ablation",
            run_root=work_root,
            total_steps=int(args.total_steps),
            num_envs=int(args.num_envs),
            window_n=int(args.window_n),
        )
    )

    diag_dir = ROOT / "diagnostics"
    summary_csv = diag_dir / f"quick_ab_validate_summary_{ts}.csv"
    diff_csv = diag_dir / f"quick_ab_validate_diff_{ts}.csv"
    _write_summary_csv(results, summary_csv)
    _write_diff_csv(results, diff_csv)

    print(f"summary_csv={summary_csv}")
    print(f"diff_csv={diff_csv}")
    for row in results:
        print(
            "variant={variant} status={status} exit={exit_code} rows={rows_total} "
            "step_last={step_last} replan={replan} angle={angle} "
            "early_stop={early_stop} rollback={rollback}".format(
                variant=row["variant"],
                status=row["status"],
                exit_code=row["exit_code"],
                rows_total=row["rows_total"],
                step_last=_fmt(_to_float(row["step_last"])),
                replan=_fmt(_to_float(row["replan_ratio"])),
                angle=_fmt(_to_float(row["angle_trig"])),
                early_stop=_fmt(_to_float(row["update_early_stop"])),
                rollback=_fmt(_to_float(row["kl_rollback_hits"])),
            )
        )


if __name__ == "__main__":
    main()
