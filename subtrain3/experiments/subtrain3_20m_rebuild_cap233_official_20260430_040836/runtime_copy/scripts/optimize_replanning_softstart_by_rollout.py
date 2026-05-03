import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndimage

ROOT = Path(__file__).resolve().parents[1]
REPLAN_FILE = ROOT / "planner" / "replanning.py"
ROLLOUT_SCRIPT = ROOT / "scripts" / "model_policy_rollout_batch.py"


def _replace_constant(src: str, name: str, value) -> str:
    if isinstance(value, float):
        rhs = f"{value:.6g}"
    else:
        rhs = str(value)
    pat = re.compile(rf"^({re.escape(name)}\s*=\s*).*$", re.MULTILINE)
    if not pat.search(src):
        raise RuntimeError(f"constant not found: {name}")
    return pat.sub(lambda m: f"{m.group(1)}{rhs}", src)


def _write_constants(template: str, cfg: dict) -> None:
    txt = template
    txt = _replace_constant(txt, "_PATH2_SOFT_START_MIN_SCALE", cfg["min_scale"])
    txt = _replace_constant(txt, "_PATH2_SOFT_START_POWER", cfg["power"])
    txt = _replace_constant(txt, "_PATH2_SOFT_START_POINTS", cfg["points"])
    txt = _replace_constant(txt, "_PATH2_SOFT_START_RADIUS_CELLS", cfg["start_radius"])
    REPLAN_FILE.write_text(txt, encoding="utf-8")


def _world_to_grid(xy: np.ndarray, n: int, resolution: float) -> np.ndarray:
    half = (n * float(resolution)) / 2.0
    g = np.rint((xy + half) / float(resolution)).astype(np.int32)
    g[:, 0] = np.clip(g[:, 0], 0, n - 1)
    g[:, 1] = np.clip(g[:, 1], 0, n - 1)
    return g


def _path_turn_stats(path: np.ndarray):
    if path.shape[0] < 3:
        return 0.0, 0.0
    v1 = path[1:-1] - path[:-2]
    v2 = path[2:] - path[1:-1]
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    valid = (n1 > 1e-8) & (n2 > 1e-8)
    if not np.any(valid):
        return 0.0, 0.0
    c = np.sum(v1[valid] * v2[valid], axis=1) / (n1[valid] * n2[valid])
    c = np.clip(c, -1.0, 1.0)
    ang = np.degrees(np.arccos(c))
    sharp_rate = float(np.mean(ang > 120.0)) if ang.size > 0 else 0.0
    p95 = float(np.percentile(ang, 95.0)) if ang.size > 0 else 0.0
    return sharp_rate, p95


def _analyze_arrays(npz_path: Path, resolution: float = 0.05):
    d = np.load(npz_path)
    grid = np.asarray(d["map"], dtype=np.uint8)
    free = (grid == 0).astype(np.uint8)
    clear = ndimage.distance_transform_edt(free).astype(np.float32) * float(resolution)

    stack = np.asarray(d["replan_path_stack"], dtype=np.float32)
    lens = np.asarray(d["replan_path_len"], dtype=np.int32)

    clear_vals = []
    sharp_vals = []
    p95_vals = []
    for i, ln in enumerate(lens):
        ln = int(ln)
        if ln < 6:
            continue
        path = stack[i, :ln, :]
        s = int(max(1, round(0.15 * ln)))
        e = int(max(s + 1, round(0.85 * ln)))
        seg = path[s:e]
        if seg.shape[0] < 2:
            continue
        g = _world_to_grid(seg, grid.shape[0], resolution)
        c = clear[g[:, 0], g[:, 1]]
        clear_vals.append(float(np.mean(c)))

        sharp_rate, p95 = _path_turn_stats(seg)
        sharp_vals.append(sharp_rate)
        p95_vals.append(p95)

    return {
        "mid_clearance": float(np.mean(clear_vals)) if clear_vals else 0.0,
        "sharp_turn_rate": float(np.mean(sharp_vals)) if sharp_vals else 0.0,
        "turn_p95_deg": float(np.mean(p95_vals)) if p95_vals else 0.0,
    }


def _read_summary(summary_csv: Path):
    rows = []
    with summary_csv.open("r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    if not rows:
        raise RuntimeError(f"empty summary: {summary_csv}")

    med = float(np.mean([float(r["mean_med"]) for r in rows]))
    trig = float(np.mean([float(r["trigger_rate"]) for r in rows]))
    rew = float(np.mean([float(r["mean_reward"]) for r in rows]))

    arrays_stats = []
    for r in rows:
        npz = Path(r["arrays_npz"])
        if npz.exists():
            arrays_stats.append(_analyze_arrays(npz))

    if arrays_stats:
        mid_clear = float(np.mean([a["mid_clearance"] for a in arrays_stats]))
        sharp_rate = float(np.mean([a["sharp_turn_rate"] for a in arrays_stats]))
        turn_p95 = float(np.mean([a["turn_p95_deg"] for a in arrays_stats]))
    else:
        mid_clear = 0.0
        sharp_rate = 0.0
        turn_p95 = 0.0

    return {
        "mean_med": med,
        "trigger_rate": trig,
        "mean_reward": rew,
        "mid_clearance": mid_clear,
        "sharp_turn_rate": sharp_rate,
        "turn_p95_deg": turn_p95,
    }


def _objective(stats: dict) -> float:
    # Metric-priority: MED first, trigger-rate second; geometry as tie-breaker.
    return (
        1.00 * float(stats["mean_med"])
        + 0.45 * float(stats["trigger_rate"])
        - 0.02 * float(stats["mid_clearance"])
        + 0.0015 * float(stats["turn_p95_deg"])
    )


def main():
    ap = argparse.ArgumentParser(description="Tune replanning soft-start constants by rollout metrics.")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--output-root", type=str, default=str(ROOT / "diagnostics" / f"replan_softstart_tune_{int(time.time())}"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[20260421, 20260422, 20260423, 20260424, 20260425])
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    template = REPLAN_FILE.read_text(encoding="utf-8")

    variants = [
        {"name": "s074_p120_r1", "min_scale": 0.74, "power": 1.20, "points": 20, "start_radius": 1},
        {"name": "s078_p135_r1", "min_scale": 0.78, "power": 1.35, "points": 20, "start_radius": 1},
        {"name": "s082_p135_r1", "min_scale": 0.82, "power": 1.35, "points": 20, "start_radius": 1},
        {"name": "s086_p150_r1", "min_scale": 0.86, "power": 1.50, "points": 20, "start_radius": 1},
        {"name": "s082_p135_r2", "min_scale": 0.82, "power": 1.35, "points": 20, "start_radius": 2},
    ]

    recs = []
    try:
        for v in variants:
            _write_constants(template, v)

            out_dir = output_root / v["name"]
            out_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable,
                str(ROLLOUT_SCRIPT),
                "--checkpoint",
                str(Path(args.checkpoint).resolve()),
                "--output-dir",
                str(out_dir),
                "--seeds",
                *[str(s) for s in args.seeds],
            ]
            if args.max_frames is not None:
                cmd.extend(["--max-frames", str(int(args.max_frames))])

            print("[RUN]", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True, cwd=str(ROOT))

            stats = _read_summary(out_dir / "summary.csv")
            obj = _objective(stats)
            rec = {
                "variant": v["name"],
                "min_scale": v["min_scale"],
                "power": v["power"],
                "points": v["points"],
                "start_radius": v["start_radius"],
                **stats,
                "objective": obj,
            }
            recs.append(rec)
            print("[METRIC]", rec, flush=True)

    finally:
        # Restore template first. Best config is written explicitly below.
        REPLAN_FILE.write_text(template, encoding="utf-8")

    recs.sort(key=lambda x: x["objective"])
    best = recs[0]

    # Apply best constants to production file.
    _write_constants(template, best)

    csv_path = output_root / "tune_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    best_path = output_root / "best_selected.csv"
    with best_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(best.keys()))
        w.writeheader()
        w.writerow(best)

    print(f"tune_summary_csv={csv_path}")
    print(f"best_csv={best_path}")
    print(f"best_variant={best['variant']}")


if __name__ == "__main__":
    main()
