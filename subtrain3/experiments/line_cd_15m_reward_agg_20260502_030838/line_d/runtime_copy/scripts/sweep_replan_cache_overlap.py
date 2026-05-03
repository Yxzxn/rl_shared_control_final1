import argparse
import csv
import glob
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPLAN = ROOT / "planner" / "replanning.py"
ROLLOUT = ROOT / "scripts" / "model_policy_rollout_batch.py"

BASE_V4_MED = 0.8822689414024353
BASE_V4_TRIG = 0.15861552411838914


def set_const(text: str, name: str, val) -> str:
    pat = re.compile(rf"^({re.escape(name)}\s*=\s*).*$", re.MULTILINE)
    if not pat.search(text):
        raise RuntimeError(f"missing constant: {name}")
    rhs = f"{val:.6g}" if isinstance(val, float) else str(val)
    return pat.sub(lambda m: f"{m.group(1)}{rhs}", text)


def turn_stats(path):
    if len(path) < 3:
        return (0.0, 0.0)
    p = np.asarray(path, float)
    v1 = p[1:-1] - p[:-2]
    v2 = p[2:] - p[1:-1]
    n1 = np.linalg.norm(v1, axis=1)
    n2 = np.linalg.norm(v2, axis=1)
    m = (n1 > 1e-9) & (n2 > 1e-9)
    if not np.any(m):
        return (0.0, 0.0)
    c = np.sum(v1[m] * v2[m], axis=1) / (n1[m] * n2[m])
    c = np.clip(c, -1.0, 1.0)
    a = np.degrees(np.arccos(c))
    return float(np.percentile(a, 95)), float(np.mean(a > 120.0))


def sym(a, b):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    A = np.asarray(a)
    B = np.asarray(b)
    da = np.min(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), axis=1) ** 0.5
    db = np.min(((B[:, None, :] - A[None, :, :]) ** 2).sum(-1), axis=1) ** 0.5
    return float((da.mean() + db.mean()) * 0.5)


def analyze(root: Path):
    with (root / "summary.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    med = float(np.mean([float(r["mean_med"]) for r in rows]))
    trig = float(np.mean([float(r["trigger_rate"]) for r in rows]))
    rew = float(np.mean([float(r["mean_reward"]) for r in rows]))

    alls = []
    lasts = []
    t95 = []
    sharp = []
    for npz in sorted(glob.glob(str(root / "map_seed_*" / "arrays.npz"))):
        d = np.load(npz)
        st = d["replan_path_stack"]
        ln = d["replan_path_len"]
        tails = []
        last = []
        for i, l in enumerate(ln):
            l = int(l)
            p = st[i, :l, :]
            tails.append(p[20:] if l > 22 else p)
            last.append(p[-min(60, l):])
            a95, sh = turn_stats(tails[-1])
            t95.append(a95)
            sharp.append(sh)
        for i in range(len(tails)):
            for j in range(i + 1, len(tails)):
                alls.append(sym(tails[i], tails[j]))
                lasts.append(sym(last[i], last[j]))

    pair_all = float(np.mean(alls)) if alls else 0.0
    pair_last = float(np.mean(lasts)) if lasts else 0.0
    turn95 = float(np.mean(t95)) if t95 else 0.0
    sharp120 = float(np.mean(sharp)) if sharp else 0.0

    pass_gate = (med <= BASE_V4_MED) and (trig <= BASE_V4_TRIG)
    obj = pair_all + 0.8 * pair_last + 0.03 * max(0.0, turn95 - 11.0)
    if not pass_gate:
        obj += 10.0

    return {
        "mean_reward": rew,
        "mean_med": med,
        "trigger_rate": trig,
        "pair_all": pair_all,
        "pair_last60": pair_last,
        "turn95": turn95,
        "sharp120": sharp120,
        "pass_v4_gate": int(pass_gate),
        "objective": obj,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    variants = [
        {"name": "v19_ref", "_PATH2_HEAD_KEEP_POINTS": 16, "_PATH2_CENTER_MERGE_CLEAR_THRESH": 0.50, "_REPLAN_CACHE_HEAD_SKIP": 20, "_REPLAN_CACHE_CLEAR_THRESH": 0.45, "_REPLAN_CACHE_MERGE_MAX_DIST_M": 0.35, "_REPLAN_CACHE_MAX_STRETCH": 1.01},
        {"name": "merge045", "_PATH2_HEAD_KEEP_POINTS": 16, "_PATH2_CENTER_MERGE_CLEAR_THRESH": 0.50, "_REPLAN_CACHE_HEAD_SKIP": 20, "_REPLAN_CACHE_CLEAR_THRESH": 0.45, "_REPLAN_CACHE_MERGE_MAX_DIST_M": 0.45, "_REPLAN_CACHE_MAX_STRETCH": 1.01},
        {"name": "merge045_h16", "_PATH2_HEAD_KEEP_POINTS": 16, "_PATH2_CENTER_MERGE_CLEAR_THRESH": 0.50, "_REPLAN_CACHE_HEAD_SKIP": 16, "_REPLAN_CACHE_CLEAR_THRESH": 0.45, "_REPLAN_CACHE_MERGE_MAX_DIST_M": 0.45, "_REPLAN_CACHE_MAX_STRETCH": 1.01},
        {"name": "merge040_h16", "_PATH2_HEAD_KEEP_POINTS": 16, "_PATH2_CENTER_MERGE_CLEAR_THRESH": 0.50, "_REPLAN_CACHE_HEAD_SKIP": 16, "_REPLAN_CACHE_CLEAR_THRESH": 0.45, "_REPLAN_CACHE_MERGE_MAX_DIST_M": 0.40, "_REPLAN_CACHE_MAX_STRETCH": 1.01},
        {"name": "merge040_h16_stretch1005", "_PATH2_HEAD_KEEP_POINTS": 16, "_PATH2_CENTER_MERGE_CLEAR_THRESH": 0.50, "_REPLAN_CACHE_HEAD_SKIP": 16, "_REPLAN_CACHE_CLEAR_THRESH": 0.45, "_REPLAN_CACHE_MERGE_MAX_DIST_M": 0.40, "_REPLAN_CACHE_MAX_STRETCH": 1.005},
    ]

    txt0 = REPLAN.read_text(encoding="utf-8")
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = []
    try:
        for v in variants:
            txt = txt0
            for k, val in v.items():
                if k == "name":
                    continue
                txt = set_const(txt, k, val)
            REPLAN.write_text(txt, encoding="utf-8")

            out = out_root / v["name"]
            cmd = [
                sys.executable,
                str(ROLLOUT),
                "--checkpoint",
                str(Path(args.checkpoint).resolve()),
                "--output-dir",
                str(out.resolve()),
                "--deterministic",
            ]
            print("[RUN]", v["name"], flush=True)
            subprocess.run(cmd, cwd=str(ROOT), check=True)
            rec = {"variant": v["name"], **analyze(out)}
            rows.append(rec)
            print("[METRIC]", rec, flush=True)
    finally:
        REPLAN.write_text(txt0, encoding="utf-8")

    rows.sort(key=lambda x: x["objective"])
    with (out_root / "sweep_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with (out_root / "best.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerow(rows[0])
    print("best", rows[0])


if __name__ == "__main__":
    main()
