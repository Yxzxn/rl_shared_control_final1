#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import math
import re
import statistics
from pathlib import Path

import yaml


PAPER_CONFIG_TARGETS = [
    ("reward.eta", ("reward", "eta"), 1.0, 1e-9),
    ("reward.lambda_val", ("reward", "lambda_val"), 0.98, 1e-9),
    ("reward.w1", ("reward", "w1"), 2.0, 1e-9),
    ("reward.w2", ("reward", "w2"), 10.0, 1e-9),
    ("reward.beta", ("reward", "beta"), 0.5, 1e-9),
    ("env.H_r", ("env", "H_r"), 100.0, 0.0),
    ("env.H_h", ("env", "H_h"), 20.0, 0.0),
    ("env.T_decision", ("env", "T_decision"), 0.5, 1e-9),
    ("env.delta_t", ("env", "delta_t"), 0.1, 1e-9),
    ("train.total_steps", ("train", "total_steps"), 20000000.0, 0.0),
]

PAPER_TABLE_TARGETS = {
    "f_mean": 0.20,
    "f_tol": 0.03,
    "angle_mean": 56.22,
    "angle_std": 6.64,
}


def _to_float(value):
    try:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        text = str(value).strip()
        if text == "":
            return None
        return float(text)
    except Exception:
        return None


def _safe_mean(values):
    xs = [x for x in values if x is not None and math.isfinite(x)]
    if not xs:
        return None
    return float(statistics.fmean(xs))


def _fmt(value, digits=6):
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.{digits}f}"
    return str(value)


def _cfg_get(cfg, path):
    cur = cfg
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _normalize_row_keys(row):
    cleaned = {}
    for k, v in row.items():
        if k is None:
            continue
        kk = str(k).replace("\ufeff", "").replace("\r", "").strip()
        cleaned[kk] = v.strip() if isinstance(v, str) else v
    return cleaned


def _read_train_log(log_path):
    rows = []
    if not log_path.exists():
        return rows
    with open(log_path, "r", encoding="utf-8", newline="", errors="replace") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = _normalize_row_keys(raw)
            rows.append(row)
    return rows


def _window_stats(rows, start_idx, end_idx):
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
        "sampled_replan_ratio",
        "can_replan_ratio",
        "update_epochs_ran",
        "std_h_mean",
        "std_r_mean",
        "entropy_c",
        "mu_h_mean",
        "mu_r_mean",
    ]
    segment = rows[start_idx:end_idx]
    out = {}
    for name in metrics:
        out[name] = _safe_mean([_to_float(r.get(name)) for r in segment])
    step_start = _to_float(segment[0].get("step")) if segment else None
    step_end = _to_float(segment[-1].get("step")) if segment else None
    out["rows"] = len(segment)
    out["step_start"] = step_start
    out["step_end"] = step_end
    return out


def _count_klc_dominance(rows):
    total = 0
    gt = 0
    for r in rows:
        kd = _to_float(r.get("approx_kl_d"))
        kc = _to_float(r.get("approx_kl_c"))
        if kd is None or kc is None:
            continue
        total += 1
        if kc > kd:
            gt += 1
    ratio = (gt / total) if total > 0 else None
    return total, gt, ratio


def _parse_bg_log(bg_log_path):
    out = {
        "device_sessions": 0,
        "replan_metric_headers": 0,
        "target_kl_pairs": [],
        "entropy_mode_lines": 0,
    }
    if not bg_log_path.exists():
        return out
    text = bg_log_path.read_text(encoding="utf-8", errors="replace")
    out["device_sessions"] = len(re.findall(r"🧠 Device:", text))
    out["replan_metric_headers"] = len(re.findall(r"Replan metric\(train\)", text))
    out["entropy_mode_lines"] = len(re.findall(r"Entropy mode\(train\)", text))
    pairs = re.findall(r"target_kl\(d/c\)=([0-9.]+)/([0-9.]+)", text)
    uniq = sorted(set((float(a), float(b)) for a, b in pairs))
    out["target_kl_pairs"] = uniq
    return out


def _append_row(rows, category, metric, value=None, reference=None, diff=None, status="info", note=""):
    rows.append(
        {
            "category": category,
            "metric": metric,
            "value": _fmt(value),
            "reference": _fmt(reference),
            "diff": _fmt(diff),
            "status": status,
            "note": note,
        }
    )


def build_report(config_path, train_log_path, bg_log_path, latest_n, first_n):
    rows = []

    cfg = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    _append_row(rows, "input", "config_path", str(config_path), status="info")
    _append_row(rows, "input", "train_log_path", str(train_log_path), status="info")
    _append_row(rows, "input", "bg_log_path", str(bg_log_path), status="info")

    _append_row(rows, "input", "config_exists", config_path.exists(), status="ok" if config_path.exists() else "fail")
    _append_row(
        rows,
        "input",
        "train_log_exists",
        train_log_path.exists(),
        status="ok" if train_log_path.exists() else "fail",
    )
    _append_row(rows, "input", "bg_log_exists", bg_log_path.exists(), status="ok" if bg_log_path.exists() else "warn")

    for name, path, target, tol in PAPER_CONFIG_TARGETS:
        val = _to_float(_cfg_get(cfg, path))
        if val is None:
            _append_row(
                rows,
                "config_vs_paper",
                name,
                value="",
                reference=target,
                diff="",
                status="fail",
                note="missing config field",
            )
            continue
        d = val - target
        ok = abs(d) <= float(tol)
        _append_row(
            rows,
            "config_vs_paper",
            name,
            value=val,
            reference=target,
            diff=d,
            status="ok" if ok else "warn",
            note=f"tol={tol}",
        )

    advanced_flags = [
        ("train.entropy_adapt_enabled", ("train", "entropy_adapt_enabled")),
        ("train.anti_collapse_enabled", ("train", "anti_collapse_enabled")),
        ("train.kl_precheck_enabled", ("train", "kl_precheck_enabled")),
        ("train.kl_guard_enabled", ("train", "kl_guard_enabled")),
        ("train.kl_rollback_enabled", ("train", "kl_rollback_enabled")),
        ("train.value_norm", ("train", "value_norm")),
    ]
    enabled_count = 0
    for name, path in advanced_flags:
        raw = _cfg_get(cfg, path)
        enabled = bool(raw) if raw is not None else False
        enabled_count += int(enabled)
        _append_row(
            rows,
            "stabilizer_flags",
            name,
            value=enabled,
            status="info",
            note="true means extra training stabilizer is active",
        )
    _append_row(
        rows,
        "stabilizer_flags",
        "enabled_count",
        value=enabled_count,
        status="warn" if enabled_count >= 3 else "info",
        note="count over selected stabilizer booleans",
    )

    train_rows = _read_train_log(train_log_path)
    _append_row(rows, "log_basic", "train_log_row_count", len(train_rows), status="ok" if train_rows else "fail")

    if train_rows:
        n = len(train_rows)
        last = _window_stats(train_rows, max(0, n - latest_n), n)
        first = _window_stats(train_rows, 0, min(first_n, n))

        _append_row(rows, "window_last", "rows", last["rows"], status="info")
        _append_row(rows, "window_last", "step_start", last["step_start"], status="info")
        _append_row(rows, "window_last", "step_end", last["step_end"], status="info")

        key_metrics = [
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
            "sampled_replan_ratio",
            "can_replan_ratio",
            "update_epochs_ran",
            "std_h_mean",
            "std_r_mean",
            "entropy_c",
            "mu_h_mean",
            "mu_r_mean",
        ]
        for k in key_metrics:
            _append_row(rows, "window_last", k, last.get(k), status="info")

        _append_row(rows, "window_first", "rows", first["rows"], status="info")
        _append_row(rows, "window_first", "step_start", first["step_start"], status="info")
        _append_row(rows, "window_first", "step_end", first["step_end"], status="info")
        for k in ["replan_ratio", "angle_trig", "trigger_given_can", "h_trig_mean", "r_trig_mean"]:
            _append_row(rows, "window_first", k, first.get(k), status="info")

        rr_delta = None
        angle_delta = None
        if first.get("replan_ratio") is not None and last.get("replan_ratio") is not None:
            rr_delta = last["replan_ratio"] - first["replan_ratio"]
        if first.get("angle_trig") is not None and last.get("angle_trig") is not None:
            angle_delta = last["angle_trig"] - first["angle_trig"]
        _append_row(rows, "trend", "replan_ratio_delta_last_minus_first", rr_delta, status="info")
        _append_row(rows, "trend", "angle_trig_delta_last_minus_first", angle_delta, status="info")

        total_kl, gt_kl, kl_dom_ratio = _count_klc_dominance(train_rows)
        _append_row(rows, "kl_dominance", "rows_with_valid_kl", total_kl, status="info")
        _append_row(rows, "kl_dominance", "rows_where_kl_c_gt_kl_d", gt_kl, status="info")
        _append_row(
            rows,
            "kl_dominance",
            "ratio_kl_c_gt_kl_d",
            kl_dom_ratio,
            status="warn" if (kl_dom_ratio is not None and kl_dom_ratio > 0.9) else "ok",
        )

        # Compare last-window behavior to paper Table I (beta=0.5) reference.
        f_ref = PAPER_TABLE_TARGETS["f_mean"]
        f_tol = PAPER_TABLE_TARGETS["f_tol"]
        f_cur = last.get("replan_ratio")
        f_diff = (f_cur - f_ref) if (f_cur is not None) else None
        f_ok = (f_cur is not None) and (abs(f_diff) <= f_tol)
        _append_row(
            rows,
            "paper_table_compare",
            "replan_ratio_vs_paper_beta0.5",
            value=f_cur,
            reference=f_ref,
            diff=f_diff,
            status="ok" if f_ok else "warn",
            note=f"paper expected range [{f_ref - f_tol:.2f}, {f_ref + f_tol:.2f}]",
        )

        angle_ref = PAPER_TABLE_TARGETS["angle_mean"]
        angle_std = PAPER_TABLE_TARGETS["angle_std"]
        angle_cur = last.get("angle_trig")
        angle_diff = (angle_cur - angle_ref) if (angle_cur is not None) else None
        angle_ok = (angle_cur is not None) and (abs(angle_diff) <= angle_std)
        _append_row(
            rows,
            "paper_table_compare",
            "angle_trig_vs_paper_beta0.5",
            value=angle_cur,
            reference=angle_ref,
            diff=angle_diff,
            status="ok" if angle_ok else "warn",
            note=f"paper expected range [{angle_ref - angle_std:.2f}, {angle_ref + angle_std:.2f}]",
        )

        # Lightweight automatic anomaly flags (no long monitoring).
        es = last.get("update_early_stop")
        rb = last.get("kl_rollback_hits")
        std_h = last.get("std_h_mean")
        std_r = last.get("std_r_mean")
        _append_row(
            rows,
            "auto_flag",
            "high_early_stop_rate",
            value=es,
            reference=0.35,
            diff=(es - 0.35) if es is not None else None,
            status="warn" if (es is not None and es > 0.35) else "ok",
            note="threshold=0.35",
        )
        _append_row(
            rows,
            "auto_flag",
            "high_rollback_rate",
            value=rb,
            reference=0.03,
            diff=(rb - 0.03) if rb is not None else None,
            status="warn" if (rb is not None and rb > 0.03) else "ok",
            note="threshold=0.03",
        )
        collapse_like = (std_h is not None and std_r is not None and std_h < 0.12 and std_r < 0.04)
        _append_row(
            rows,
            "auto_flag",
            "continuous_action_variance_low",
            value=collapse_like,
            status="warn" if collapse_like else "ok",
            note=f"std_h={_fmt(std_h)} std_r={_fmt(std_r)}",
        )
        rr_rise = (rr_delta is not None and rr_delta > 0.10)
        _append_row(
            rows,
            "auto_flag",
            "replan_ratio_rise_vs_early_window",
            value=rr_rise,
            status="warn" if rr_rise else "ok",
            note=f"delta={_fmt(rr_delta)} threshold=0.10",
        )
        angle_drop = (angle_delta is not None and angle_delta < -20.0)
        _append_row(
            rows,
            "auto_flag",
            "angle_trig_drop_vs_early_window",
            value=angle_drop,
            status="warn" if angle_drop else "ok",
            note=f"delta={_fmt(angle_delta)} threshold=-20.0",
        )

    bg_info = _parse_bg_log(bg_log_path)
    _append_row(rows, "bg_log", "device_sessions", bg_info["device_sessions"], status="info")
    _append_row(rows, "bg_log", "replan_metric_headers", bg_info["replan_metric_headers"], status="info")
    _append_row(rows, "bg_log", "entropy_mode_lines", bg_info["entropy_mode_lines"], status="info")
    _append_row(
        rows,
        "bg_log",
        "target_kl_pairs_in_log",
        value=";".join([f"{a:.4f}/{b:.4f}" for a, b in bg_info["target_kl_pairs"]]),
        status="info",
    )
    if bg_info["device_sessions"] > 1:
        _append_row(
            rows,
            "auto_flag",
            "multiple_train_sessions_in_bg_log",
            value=True,
            status="warn",
            note="train_gpu_bg.log contains multiple sessions; avoid mixed-window interpretation",
        )
    else:
        _append_row(rows, "auto_flag", "multiple_train_sessions_in_bg_log", value=False, status="ok")

    return rows


def write_csv(rows, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["category", "metric", "value", "reference", "diff", "status", "note"]
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Quick one-shot probe for paper-vs-training deviation. Outputs a diagnostic CSV."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "config.yaml",
        help="Path to subtrain2 config.yaml",
    )
    parser.add_argument(
        "--train-log",
        type=Path,
        default=root / "logs" / "train_log.csv",
        help="Path to train_log.csv",
    )
    parser.add_argument(
        "--bg-log",
        type=Path,
        default=root / "logs" / "train_gpu_bg.log",
        help="Path to train_gpu_bg.log",
    )
    parser.add_argument(
        "--latest-n",
        type=int,
        default=200,
        help="Last N rows window used for current-state statistics",
    )
    parser.add_argument(
        "--first-n",
        type=int,
        default=200,
        help="First N rows window used for early-phase comparison",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path. If omitted, write to diagnostics/auto_param_probe_<ts>.csv",
    )
    args = parser.parse_args()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output
    if output_path is None:
        output_path = root / "diagnostics" / f"auto_param_probe_{ts}.csv"

    rows = build_report(
        config_path=args.config,
        train_log_path=args.train_log,
        bg_log_path=args.bg_log,
        latest_n=max(1, int(args.latest_n)),
        first_n=max(1, int(args.first_n)),
    )
    write_csv(rows, output_path)
    print(f"rows={len(rows)}")
    print(f"output_csv={output_path}")


if __name__ == "__main__":
    main()
