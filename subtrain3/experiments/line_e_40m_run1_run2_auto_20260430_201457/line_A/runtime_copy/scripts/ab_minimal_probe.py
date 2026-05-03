#!/usr/bin/env python3
"""
Run minimal A/B validation in isolated runtime copies (no pollution to main training code/logs).

A line:
  - kl_precheck_enabled = false
  - kl_rollback_enabled = false
  - target_kl         = 0.05
  - target_kl_d       = 0.04
  - target_kl_c       = 0.08

B line (on top of A):
  - entropy_adapt_enabled = false
  - anti_collapse_enabled = false
  - entropy_coef_d_fixed  = 0.035
  - entropy_coef_c_fixed  = 0.0055

Outputs CSV summary for key metrics:
  replan_ratio, mu_r_mean, std_r_mean, angle_trig, approx_kl_c, update_early_stop
plus parsed EntD/EntC from stdout (without modifying training logger code).
"""

import argparse
import csv
import datetime as dt
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
CORE_METRICS = [
    "replan_ratio",
    "mu_r_mean",
    "std_r_mean",
    "angle_trig",
    "approx_kl_c",
    "update_early_stop",
]
ENT_PATTERN = re.compile(r"EntD/EntC:\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")


def _to_float(value) -> Optional[float]:
    try:
        if value is None:
            return None
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _fmt(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    xs = [x for x in values if x is not None]
    if not xs:
        return None
    return sum(xs) / float(len(xs))


def _copy_runtime_tree(dst: Path) -> None:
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


def _read_train_log(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    if not path.exists():
        return rows
    with open(path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({str(k).replace("\ufeff", "").replace("\r", ""): v for k, v in row.items()})
    return rows


def _extract_entropy_coef_trace(stdout_log: Path) -> List[Tuple[float, float]]:
    pairs: List[Tuple[float, float]] = []
    if not stdout_log.exists():
        return pairs
    with open(stdout_log, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = ENT_PATTERN.search(line)
            if m is None:
                continue
            d = _to_float(m.group(1))
            c = _to_float(m.group(2))
            if d is None or c is None:
                continue
            pairs.append((float(d), float(c)))
    return pairs


def _compute_stats(rows: List[Dict[str, str]], window_n: int) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {}
    out["rows_total"] = float(len(rows))
    if not rows:
        out["step_first"] = None
        out["step_last"] = None
        for k in CORE_METRICS:
            out[f"{k}_last"] = None
            out[f"{k}_tail_mean"] = None
        return out

    tail_n = max(1, min(int(window_n), len(rows)))
    tail = rows[-tail_n:]
    out["rows_window"] = float(tail_n)
    out["step_first"] = _to_float(rows[0].get("step"))
    out["step_last"] = _to_float(rows[-1].get("step"))
    for k in CORE_METRICS:
        out[f"{k}_last"] = _to_float(rows[-1].get(k))
        out[f"{k}_tail_mean"] = _safe_mean([_to_float(r.get(k)) for r in tail])
    return out


def _apply_common_cfg(cfg: dict, total_steps: int, num_envs: Optional[int]) -> None:
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})
    train_cfg = cfg["train"]
    env_cfg = cfg["env"]

    train_cfg["total_steps"] = int(total_steps)
    train_cfg["resume_from_checkpoint"] = False
    train_cfg["save_interval"] = int(max(int(total_steps) + 1000000, 2000000))

    if num_envs is not None:
        train_cfg["num_envs"] = int(num_envs)
        train_cfg["auto_num_envs"] = False

    env_cfg["use_disk_map_bank"] = True
    env_cfg["disk_map_bank_dir"] = str((ROOT / "data" / "map_bank_20k").resolve())


def _apply_variant_a(cfg: dict) -> None:
    cfg.setdefault("train", {})
    t = cfg["train"]
    t["kl_precheck_enabled"] = False
    t["kl_rollback_enabled"] = False
    t["target_kl"] = 0.05
    t["target_kl_d"] = 0.04
    t["target_kl_c"] = 0.08


def _apply_variant_b(cfg: dict) -> None:
    cfg.setdefault("train", {})
    t = cfg["train"]
    # Build B on top of A as requested.
    _apply_variant_a(cfg)
    t["entropy_adapt_enabled"] = False
    t["anti_collapse_enabled"] = False
    t["entropy_coef_d_fixed"] = 0.035
    t["entropy_coef_c_fixed"] = 0.0055
    # Keep fixed and runtime entropy coefficients aligned for clarity.
    t["entropy_coef_d"] = 0.035
    t["entropy_coef_c"] = 0.0055


def _terminate_pid(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGTERM)
    except Exception:
        return
    time.sleep(1.0)
    try:
        os.kill(pid, 0)
    except Exception:
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except Exception:
        pass


def _stop_current_training(verbose: bool = True) -> None:
    # Best effort: stop known service first.
    service_cmds = [
        ["systemctl", "--user", "stop", "subtrain2-train.service"],
        ["systemctl", "--user", "reset-failed", "subtrain2-train.service"],
    ]
    for cmd in service_cmds:
        try:
            subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass

    # Then kill any stray subtrain2 train.py processes.
    try:
        out = subprocess.check_output(["pgrep", "-f", "python.*subtrain2/train.py"], text=True)
    except subprocess.CalledProcessError:
        out = ""
    me = os.getpid()
    pids = []
    for line in out.strip().splitlines():
        pid = _to_float(line.strip().split()[0] if line.strip() else None)
        if pid is None:
            continue
        ipid = int(pid)
        if ipid == me:
            continue
        pids.append(ipid)
    for pid in sorted(set(pids)):
        _terminate_pid(pid)
    if verbose:
        print(f"stop_current_training: terminated {len(set(pids))} stray train pid(s)")


def _run_variant(
    variant_name: str,
    apply_fn,
    run_root: Path,
    total_steps: int,
    num_envs: Optional[int],
    window_n: int,
    python_exec: str,
) -> Dict[str, object]:
    run_dir = run_root / f"variant_{variant_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    _copy_runtime_tree(run_dir)

    cfg_path = run_dir / "config.yaml"
    cfg = _load_cfg(cfg_path)
    _apply_common_cfg(cfg, total_steps=total_steps, num_envs=num_envs)
    apply_fn(cfg)
    _save_cfg(cfg_path, cfg)

    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    stdout_log = logs_dir / "ab_probe_stdout.log"

    cmd = [python_exec, "-u", "train.py"]
    t0 = time.time()
    with open(stdout_log, "w", encoding="utf-8") as out_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(run_dir),
            stdout=out_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        exit_code = proc.wait()
    duration_sec = time.time() - t0

    train_log = run_dir / "logs" / "train_log.csv"
    rows = _read_train_log(train_log)
    stats = _compute_stats(rows, window_n=window_n)
    ent_pairs = _extract_entropy_coef_trace(stdout_log)
    ent_d_last = ent_pairs[-1][0] if ent_pairs else None
    ent_c_last = ent_pairs[-1][1] if ent_pairs else None
    ent_d_mean = _safe_mean([p[0] for p in ent_pairs]) if ent_pairs else None
    ent_c_mean = _safe_mean([p[1] for p in ent_pairs]) if ent_pairs else None

    row: Dict[str, object] = {
        "variant": variant_name,
        "status": "ok" if exit_code == 0 else "fail",
        "exit_code": int(exit_code),
        "duration_sec": float(duration_sec),
        "run_dir": str(run_dir),
        "stdout_log": str(stdout_log),
        "train_log": str(train_log),
        "rows_total": stats.get("rows_total"),
        "rows_window": stats.get("rows_window"),
        "step_first": stats.get("step_first"),
        "step_last": stats.get("step_last"),
        "entropy_coef_d_last": ent_d_last,
        "entropy_coef_c_last": ent_c_last,
        "entropy_coef_d_mean": ent_d_mean,
        "entropy_coef_c_mean": ent_c_mean,
    }
    for k in CORE_METRICS:
        row[f"{k}_last"] = stats.get(f"{k}_last")
        row[f"{k}_tail_mean"] = stats.get(f"{k}_tail_mean")
    return row


def _write_summary_csv(rows: List[Dict[str, object]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "status",
        "exit_code",
        "duration_sec",
        "rows_total",
        "rows_window",
        "step_first",
        "step_last",
    ]
    for k in CORE_METRICS:
        fields.append(f"{k}_last")
        fields.append(f"{k}_tail_mean")
    fields += [
        "entropy_coef_d_last",
        "entropy_coef_c_last",
        "entropy_coef_d_mean",
        "entropy_coef_c_mean",
        "run_dir",
        "stdout_log",
        "train_log",
    ]
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            out = {}
            for k in fields:
                out[k] = _fmt(row.get(k), digits=6)
            writer.writerow(out)


def _write_diff_csv(rows: List[Dict[str, object]], output_csv: Path) -> None:
    if len(rows) < 2:
        return
    a = rows[0]
    b = rows[1]
    metrics = CORE_METRICS + ["entropy_coef_d_last", "entropy_coef_c_last"]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "A", "B", "B_minus_A"])
        writer.writeheader()
        for m in metrics:
            va = _to_float(a.get(f"{m}_tail_mean")) if m in CORE_METRICS else _to_float(a.get(m))
            vb = _to_float(b.get(f"{m}_tail_mean")) if m in CORE_METRICS else _to_float(b.get(m))
            diff = (vb - va) if (va is not None and vb is not None) else None
            writer.writerow(
                {
                    "metric": m,
                    "A": _fmt(va),
                    "B": _fmt(vb),
                    "B_minus_A": _fmt(diff),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run minimal A/B KL+entropy probe in isolated runtime copies.")
    parser.add_argument("--total-steps", type=int, default=2500000, help="Training steps per variant (suggest 2M~3M).")
    parser.add_argument("--window-n", type=int, default=20, help="Tail window rows for tail_mean metrics.")
    parser.add_argument("--num-envs", type=int, default=None, help="Override num_envs for both runs.")
    parser.add_argument("--python-exec", type=str, default=sys.executable, help="Python executable for train.py.")
    parser.add_argument(
        "--work-root",
        type=Path,
        default=None,
        help="Runtime root dir for isolated runs. Default: auto /tmp folder.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=None,
        help="Output CSV path. Default: subtrain2/diagnostics/ab_minimal_probe_summary_<ts>.csv",
    )
    parser.add_argument(
        "--diff-csv",
        type=Path,
        default=None,
        help="Output diff CSV path. Default: subtrain2/diagnostics/ab_minimal_probe_diff_<ts>.csv",
    )
    parser.add_argument(
        "--no-stop-current",
        action="store_true",
        help="Do not stop current subtrain2 training before running A/B.",
    )
    args = parser.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.work_root is None:
        work_root = Path(tempfile.mkdtemp(prefix=f"subtrain2_ab_minimal_{ts}_", dir="/tmp"))
    else:
        work_root = args.work_root.resolve()
        work_root.mkdir(parents=True, exist_ok=True)

    diagnostics_dir = ROOT / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = (
        args.summary_csv.resolve()
        if args.summary_csv is not None
        else diagnostics_dir / f"ab_minimal_probe_summary_{ts}.csv"
    )
    diff_csv = (
        args.diff_csv.resolve()
        if args.diff_csv is not None
        else diagnostics_dir / f"ab_minimal_probe_diff_{ts}.csv"
    )

    print(f"work_root={work_root}")
    print("isolation_note=all artifacts are written under work_root; main subtrain2 logs/checkpoints stay untouched")

    if not args.no_stop_current:
        _stop_current_training(verbose=True)
    else:
        print("stop_current_training=skipped (--no-stop-current)")

    rows: List[Dict[str, object]] = []
    rows.append(
        _run_variant(
            variant_name="A_kl_relaxed",
            apply_fn=_apply_variant_a,
            run_root=work_root,
            total_steps=int(args.total_steps),
            num_envs=args.num_envs,
            window_n=int(args.window_n),
            python_exec=args.python_exec,
        )
    )
    rows.append(
        _run_variant(
            variant_name="B_paperlike_entropy_fixed",
            apply_fn=_apply_variant_b,
            run_root=work_root,
            total_steps=int(args.total_steps),
            num_envs=args.num_envs,
            window_n=int(args.window_n),
            python_exec=args.python_exec,
        )
    )

    _write_summary_csv(rows, summary_csv)
    _write_diff_csv(rows, diff_csv)

    print(f"summary_csv={summary_csv}")
    print(f"diff_csv={diff_csv}")
    for row in rows:
        print(
            "variant={variant} status={status} exit={exit_code} step_last={step_last} "
            "replan_tail={replan_tail} mu_r_tail={mu_r_tail} std_r_tail={std_r_tail} "
            "angle_tail={angle_tail} klc_tail={klc_tail} early_tail={early_tail} "
            "entcoef_last={entd}/{entc}".format(
                variant=row.get("variant"),
                status=row.get("status"),
                exit_code=row.get("exit_code"),
                step_last=_fmt(_to_float(row.get("step_last"))),
                replan_tail=_fmt(_to_float(row.get("replan_ratio_tail_mean"))),
                mu_r_tail=_fmt(_to_float(row.get("mu_r_mean_tail_mean"))),
                std_r_tail=_fmt(_to_float(row.get("std_r_mean_tail_mean"))),
                angle_tail=_fmt(_to_float(row.get("angle_trig_tail_mean"))),
                klc_tail=_fmt(_to_float(row.get("approx_kl_c_tail_mean"))),
                early_tail=_fmt(_to_float(row.get("update_early_stop_tail_mean"))),
                entd=_fmt(_to_float(row.get("entropy_coef_d_last"))),
                entc=_fmt(_to_float(row.get("entropy_coef_c_last"))),
            )
        )


if __name__ == "__main__":
    main()
