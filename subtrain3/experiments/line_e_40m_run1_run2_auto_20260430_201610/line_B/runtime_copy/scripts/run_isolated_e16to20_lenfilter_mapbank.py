#!/usr/bin/env python3
"""
Isolated experiment utility:
- Clone 16->20M E-line runtime code into a new experiment folder (without touching main chain)
- Reconfigure map-bank generation params to cap ~= 2.3375 target regime
- Build a 20k map bank with fast LENGTH-BASED filtering (no per-map eMED on full bank)

Design goals from user request:
- Keep obstacle generation mechanism unchanged (reuse build_map_bank.py)
- Do NOT compute eMED map-by-map during 20k building
- Estimate a rough length window that corresponds to eMED in [1.0, 1.6]
- Filter out maps likely corresponding to eMED < 1.0 or > 1.6
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PYTHON = "/home/fin/miniconda3/envs/rl_shared/bin/python"

SRC_EXP = ROOT / "experiments" / "line_e_16to20_kl0010_c003_official_20260429_233453" / "runtime_copy"
COPY_ITEMS = ["train.py", "config.yaml", "env", "planner", "model", "utils", "scripts"]

DEFAULT_CALIB_CSV = (
    ROOT
    / "diagnostics"
    / "topology_calibrated_133_20260430_000310"
    / "final_calibrated"
    / "per_map_metrics_final.csv"
)


@dataclass
class LenGate:
    min_len: float
    max_len: float
    keep_rate_est: float
    contamination_est: float
    from_rows: int


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd: List[str], cwd: Path):
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _run_train(
    runtime: Path,
    total_steps: int,
    resume_from_checkpoint: bool,
    rebuild_before_train: bool,
    require_gpu: bool,
):
    cfg_path = runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    cfg["train"]["total_steps"] = int(total_steps)
    cfg["train"]["resume_from_checkpoint"] = bool(resume_from_checkpoint)
    cfg["train"]["rebuild_map_bank_before_train"] = bool(rebuild_before_train)
    cfg["env"]["use_disk_map_bank"] = True
    cfg["env"]["disk_map_bank_dir"] = str(runtime / "data" / "map_bank_20k")
    _save_cfg(cfg_path, cfg)

    if bool(require_gpu):
        probe = subprocess.run(
            [
                PYTHON,
                "-c",
                "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 2)",
            ],
            cwd=str(runtime),
        )
        if int(probe.returncode) != 0:
            raise RuntimeError(
                "GPU check failed: torch.cuda.is_available() == False; "
                "stop training to avoid CPU fallback."
            )

    _run([PYTHON, "-u", str(runtime / "train.py")], runtime)


def _run_dynamic_validation(runtime: Path, output_root: Path, max_steps: int):
    out_dir = output_root / "dynamic_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    strict_script = runtime / "scripts" / "strict_io_validation.py"
    unified_script = runtime / "scripts" / "unified_env_validation.py"
    if not strict_script.exists() or not unified_script.exists():
        raise FileNotFoundError(
            "runtime_copy/scripts validation scripts missing; cannot perform isolated full-chain validation."
        )
    _run(
        [
            PYTHON,
            str(strict_script),
        ],
        runtime,
    )
    _run(
        [
            PYTHON,
            str(unified_script),
            "--output-dir",
            str(out_dir),
            "--max-steps",
            str(int(max_steps)),
            "--action-mode",
            "mixed_replan_diag",
        ],
        runtime,
    )


def _copy_runtime(dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        src = SRC_EXP / item
        if (not src.exists()) and item == "scripts":
            src = ROOT / "scripts"
        out = dst / item
        if not src.exists():
            raise FileNotFoundError(f"missing source item: {src}")
        if src.is_dir():
            shutil.copytree(src, out)
        else:
            shutil.copy2(src, out)


def _prepare_reuse_mapbank(runtime: Path, reuse_mapbank_dir: Path):
    dst = runtime / "data" / "map_bank_20k"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and (not dst.is_symlink()):
            shutil.rmtree(dst, ignore_errors=True)
        else:
            dst.unlink(missing_ok=True)
    os.symlink(str(reuse_mapbank_dir), str(dst), target_is_directory=True)
    meta = dst / "metadata.json"
    if not meta.exists():
        raise FileNotFoundError(f"reuse map bank missing metadata: {meta}")


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


def _polyline_len(tr: np.ndarray) -> float:
    tr = np.asarray(tr, dtype=np.float32)
    if tr.ndim != 2 or tr.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(tr, axis=0), axis=1).sum())


def _iter_shard_samples(shard_path: Path):
    z = np.load(shard_path, allow_pickle=False)
    maps = z["maps"]
    inf = z["inflated_maps"]
    cat = z["human_traj_concat"]
    off = z["human_traj_offsets"]
    ln = z["human_traj_lengths"]
    n = int(maps.shape[0])
    for i in range(n):
        s = int(off[i])
        l = int(ln[i])
        tr = np.asarray(cat[s : s + l], dtype=np.float32)
        yield {
            "map": np.asarray(maps[i], dtype=np.uint8),
            "inflated_map": np.asarray(inf[i], dtype=np.uint8),
            "human_traj": tr,
            "human_len": _polyline_len(tr),
        }


def _save_out_shard(samples: List[Dict], out_path: Path) -> int:
    if len(samples) == 0:
        np.savez_compressed(
            out_path,
            maps=np.zeros((0, 1, 1), dtype=np.uint8),
            inflated_maps=np.zeros((0, 1, 1), dtype=np.uint8),
            human_traj_concat=np.zeros((0, 2), dtype=np.float32),
            human_traj_offsets=np.zeros((0,), dtype=np.int64),
            human_traj_lengths=np.zeros((0,), dtype=np.int64),
        )
        return 0

    maps = np.stack([s["map"] for s in samples], axis=0).astype(np.uint8, copy=False)
    inf = np.stack([s["inflated_map"] for s in samples], axis=0).astype(np.uint8, copy=False)
    trajs = [np.asarray(s["human_traj"], dtype=np.float32) for s in samples]
    lens = np.asarray([len(t) for t in trajs], dtype=np.int64)
    offs = np.zeros((len(lens),), dtype=np.int64)
    if len(lens) > 1:
        offs[1:] = np.cumsum(lens[:-1], dtype=np.int64)
    cat = np.vstack(trajs).astype(np.float32, copy=False) if int(np.sum(lens)) > 0 else np.zeros((0, 2), dtype=np.float32)

    np.savez_compressed(
        out_path,
        maps=maps,
        inflated_maps=inf,
        human_traj_concat=cat,
        human_traj_offsets=offs,
        human_traj_lengths=lens,
    )
    return int(maps.shape[0])


def _load_calib_rows(csv_path: Path) -> List[Dict[str, float]]:
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            if "emed" not in r or "human_len" not in r:
                continue
            try:
                rows.append({
                    "emed": float(r["emed"]),
                    "human_len": float(r["human_len"]),
                })
            except Exception:
                continue
    if not rows:
        raise RuntimeError(f"no usable rows in calibration csv: {csv_path}")
    return rows


def _fit_len_gate(rows: List[Dict[str, float]], keep_target: float = 0.62) -> LenGate:
    em = np.asarray([r["emed"] for r in rows], dtype=np.float64)
    ln = np.asarray([r["human_len"] for r in rows], dtype=np.float64)
    y = ((em >= 1.0) & (em <= 1.6)).astype(np.int32)  # in-range label

    qs = np.linspace(0.05, 0.95, 46)
    cand_l = np.quantile(ln, qs)
    best = None

    for i in range(0, len(cand_l)):
        for j in range(i + 2, len(cand_l)):
            lmin = float(cand_l[i])
            lmax = float(cand_l[j])
            pred = ((ln >= lmin) & (ln <= lmax))
            keep = float(np.mean(pred))
            if keep < 0.35 or keep > 0.90:
                continue
            if pred.sum() <= 0:
                continue
            # contamination among kept = fraction out-of-range within kept
            contam = float(np.mean((y[pred] == 0)))
            # objective: prioritize low contamination, then keep-rate close to target
            score = contam + 0.30 * abs(keep - float(keep_target))
            if (best is None) or (score < best[0]):
                best = (score, lmin, lmax, keep, contam)

    if best is None:
        # Fallback to robust central window
        lmin = float(np.quantile(ln, 0.20))
        lmax = float(np.quantile(ln, 0.85))
        pred = ((ln >= lmin) & (ln <= lmax))
        keep = float(np.mean(pred))
        contam = float(np.mean((y[pred] == 0))) if pred.sum() > 0 else 1.0
        return LenGate(lmin, lmax, keep, contam, len(rows))

    _, lmin, lmax, keep, contam = best
    return LenGate(float(lmin), float(lmax), float(keep), float(contam), len(rows))


def _write_metadata(out_dir: Path, *, target_total: int, shard_size: int, seed: int, elapsed: float, gate: LenGate, accepted: int, generated: int, rejected_low: int, rejected_high: int, cfg: dict):
    shards = []
    for sp in sorted(out_dir.glob("shard_*.npz")):
        try:
            z = np.load(sp, allow_pickle=False)
            cnt = int(z["maps"].shape[0])
        except Exception:
            cnt = 0
        shards.append({"file": sp.name, "count": cnt})

    meta = {
        "version": 2,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "total_maps": int(accepted),
        "target_total_maps": int(target_total),
        "shard_size": int(shard_size),
        "num_shards": int(len(shards)),
        "elapsed_sec": float(elapsed),
        "seed": int(seed),
        "length_gate": {
            "min_len_m": float(gate.min_len),
            "max_len_m": float(gate.max_len),
            "keep_rate_est": float(gate.keep_rate_est),
            "contamination_est": float(gate.contamination_est),
            "calib_rows": int(gate.from_rows),
        },
        "filter_stats": {
            "generated_total": int(generated),
            "accepted_total": int(accepted),
            "rejected_low_len": int(rejected_low),
            "rejected_high_len": int(rejected_high),
            "accept_rate": float(accepted / max(1, generated)),
        },
        "config": cfg,
        "shards": shards,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def _build_lenfiltered_bank(
    cfg_path: Path,
    output_dir: Path,
    target_total: int,
    shard_size: int,
    workers: int,
    seed: int,
    gate: LenGate,
    raw_round_maps: int = 8000,
):
    runtime_root = cfg_path.parent
    runtime_build_script = runtime_root / "scripts" / "build_map_bank.py"
    if runtime_build_script.exists():
        build_script = runtime_build_script
    else:
        # Fallback for safety; normally runtime_copy always contains scripts/build_map_bank.py
        build_script = ROOT / "scripts" / "build_map_bank.py"

    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = output_dir.parent / f"_tmp_raw_{_ts()}"
    tmp_root.mkdir(parents=True, exist_ok=True)

    accepted = 0
    generated = 0
    rejected_low = 0
    rejected_high = 0
    out_shard_idx = 0
    out_buf: List[Dict] = []

    round_idx = 0
    try:
        while accepted < int(target_total):
            round_idx += 1
            remaining = int(target_total - accepted)
            want_round = int(max(raw_round_maps, int(remaining / max(gate.keep_rate_est, 0.15) * 1.10)))
            min_round = int(max(64, shard_size, workers * 4))
            want_round = int(min(max(want_round, min_round), 24000))

            raw_dir = tmp_root / f"raw_round_{round_idx:03d}"
            raw_dir.mkdir(parents=True, exist_ok=True)

            _run(
                [
                    PYTHON,
                    str(build_script),
                    "--config", str(cfg_path),
                    "--output-dir", str(raw_dir),
                    "--total-maps", str(want_round),
                    "--shard-size", str(shard_size),
                    "--workers", str(workers),
                    "--seed", str(int(seed + 100003 * round_idx)),
                ],
                ROOT,
            )

            for sp in sorted(raw_dir.glob("shard_*.npz")):
                for smp in _iter_shard_samples(sp):
                    if accepted >= int(target_total):
                        break
                    generated += 1
                    L = float(smp["human_len"])
                    if L < gate.min_len:
                        rejected_low += 1
                        continue
                    if L > gate.max_len:
                        rejected_high += 1
                        continue
                    out_buf.append(
                        {
                            "map": smp["map"],
                            "inflated_map": smp["inflated_map"],
                            "human_traj": smp["human_traj"],
                        }
                    )
                    accepted += 1
                    if len(out_buf) >= int(shard_size):
                        out_path = output_dir / f"shard_{out_shard_idx:05d}.npz"
                        _save_out_shard(out_buf, out_path)
                        out_shard_idx += 1
                        out_buf = []
                if accepted >= int(target_total):
                    break

            # clean round raw data to save disk
            shutil.rmtree(raw_dir, ignore_errors=True)
            print(
                f"[round {round_idx}] generated={generated} accepted={accepted}/{target_total} "
                f"accept_rate={accepted/max(1,generated):.3f} rej_low={rejected_low} rej_high={rejected_high}",
                flush=True,
            )

        if out_buf:
            out_path = output_dir / f"shard_{out_shard_idx:05d}.npz"
            _save_out_shard(out_buf, out_path)
            out_shard_idx += 1
            out_buf = []

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return {
        "generated": int(generated),
        "accepted": int(accepted),
        "rejected_low": int(rejected_low),
        "rejected_high": int(rejected_high),
        "num_shards": int(out_shard_idx),
    }


def main():
    ap = argparse.ArgumentParser(description="Isolated E16->20 runtime clone + cap=2.3375 len-filtered 20k map-bank builder")
    ap.add_argument("--source-runtime", type=str, default=str(SRC_EXP))
    ap.add_argument("--output-exp-root", type=str, default=str(ROOT / "experiments"))
    ap.add_argument("--name", type=str, default="line_e_16to20_lenfilter_cap233")
    ap.add_argument("--cap", type=float, default=2.3375104475)
    ap.add_argument("--target-maps", type=int, default=20000)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20260430)
    ap.add_argument("--raw-round-maps", type=int, default=8000)
    ap.add_argument("--calib-csv", type=str, default=str(DEFAULT_CALIB_CSV))
    ap.add_argument("--dry-run", action="store_true", default=False)
    ap.add_argument("--skip-build-mapbank", action="store_true", default=False)
    ap.add_argument("--reuse-mapbank-dir", type=str, default="")
    ap.add_argument("--do-train", action="store_true", default=False)
    ap.add_argument("--do-validate", action="store_true", default=False)
    ap.add_argument("--train-total-steps", type=int, default=20000000)
    ap.add_argument("--train-resume-from-checkpoint", action="store_true", default=False)
    ap.add_argument("--train-rebuild-before-train", action="store_true", default=False)
    ap.add_argument("--require-gpu", dest="require_gpu", action="store_true", default=True)
    ap.add_argument("--no-require-gpu", dest="require_gpu", action="store_false")
    ap.add_argument("--allow-cpu-fallback", action="store_true", default=False)
    ap.add_argument("--validate-max-steps", type=int, default=80)
    args = ap.parse_args()

    src_runtime = Path(args.source_runtime).resolve()
    if not src_runtime.exists():
        raise FileNotFoundError(f"source runtime missing: {src_runtime}")

    exp_dir = Path(args.output_exp_root).resolve() / f"{args.name}_{_ts()}"
    runtime = exp_dir / "runtime_copy"
    runtime.mkdir(parents=True, exist_ok=True)

    print(f"[info] cloning runtime from: {src_runtime}")
    for item in COPY_ITEMS:
        s = src_runtime / item
        if (not s.exists()) and item == "scripts":
            s = ROOT / "scripts"
        if not s.exists():
            raise FileNotFoundError(f"source missing {s}")
        d = runtime / item
        if s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)

    cfg_path = runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    cfg.setdefault("train", {})
    cfg.setdefault("env", {})

    # Keep isolated and deterministic for this experiment package.
    out_bank = runtime / "data" / "map_bank_20k"
    cfg["env"]["use_disk_map_bank"] = True
    cfg["env"]["disk_map_bank_dir"] = str(out_bank)

    # Requested map-generation regime (target around eMED 1.3)
    cfg["env"]["human_traj_mode"] = "paper"
    cfg["env"]["map_pool_require_diverse_routes"] = True
    cfg["env"]["human_paper_path_len_ratio_cap"] = float(args.cap)
    cfg["env"]["human_paper_force_via_level"] = int(cfg["env"].get("human_paper_force_via_level", 5))
    cfg["env"]["human_paper_sigma_scale"] = float(cfg["env"].get("human_paper_sigma_scale", 0.35))
    cfg["env"]["human_paper_fair_iters"] = int(cfg["env"].get("human_paper_fair_iters", 12))
    cfg["env"]["human_paper_fair_alpha"] = float(cfg["env"].get("human_paper_fair_alpha", 0.06))

    # Keep training switches explicit in YAML for auditability.
    cfg["train"]["total_steps"] = int(args.train_total_steps)
    cfg["train"]["resume_from_checkpoint"] = bool(args.train_resume_from_checkpoint)
    cfg["train"]["rebuild_map_bank_before_train"] = bool(args.train_rebuild_before_train)
    cfg["train"]["map_bank_total_maps"] = int(args.target_maps)
    cfg["train"]["map_bank_shard_size"] = int(args.shard_size)
    cfg["train"]["map_bank_workers"] = int(args.workers)
    cfg["train"]["map_bank_output_dir"] = str(out_bank)

    _save_cfg(cfg_path, cfg)

    calib_csv = Path(args.calib_csv).resolve()
    if not calib_csv.exists():
        raise FileNotFoundError(f"calibration csv not found: {calib_csv}")

    rows = _load_calib_rows(calib_csv)
    em_arr = np.asarray([r["emed"] for r in rows], dtype=np.float64)
    ln_arr = np.asarray([r["human_len"] for r in rows], dtype=np.float64)
    m_low = em_arr < 1.0
    m_high = em_arr > 1.6
    m_mid = (~m_low) & (~m_high)

    def _bucket(mask: np.ndarray):
        if int(np.sum(mask)) <= 0:
            return {
                "count": 0,
                "len_mean_m": 0.0,
                "len_p10_m": 0.0,
                "len_p50_m": 0.0,
                "len_p90_m": 0.0,
            }
        v = ln_arr[mask]
        return {
            "count": int(v.size),
            "len_mean_m": float(np.mean(v)),
            "len_p10_m": float(np.quantile(v, 0.10)),
            "len_p50_m": float(np.quantile(v, 0.50)),
            "len_p90_m": float(np.quantile(v, 0.90)),
        }

    bucket_low = _bucket(m_low)
    bucket_mid = _bucket(m_mid)
    bucket_high = _bucket(m_high)
    gate = _fit_len_gate(rows)

    print(
        f"[gate] inferred length window from calibration: "
        f"[{gate.min_len:.3f}, {gate.max_len:.3f}] m "
        f"keep_est={gate.keep_rate_est:.3f} contam_est={gate.contamination_est:.3f}",
        flush=True,
    )
    print(
        "[gate] bucket length stats: "
        f"eMED<1.0 n={bucket_low['count']} p10/p50/p90="
        f"{bucket_low['len_p10_m']:.3f}/{bucket_low['len_p50_m']:.3f}/{bucket_low['len_p90_m']:.3f} | "
        f"1.0<=eMED<=1.6 n={bucket_mid['count']} p10/p50/p90="
        f"{bucket_mid['len_p10_m']:.3f}/{bucket_mid['len_p50_m']:.3f}/{bucket_mid['len_p90_m']:.3f} | "
        f"eMED>1.6 n={bucket_high['count']} p10/p50/p90="
        f"{bucket_high['len_p10_m']:.3f}/{bucket_high['len_p50_m']:.3f}/{bucket_high['len_p90_m']:.3f}",
        flush=True,
    )

    if args.dry_run:
        rep = {
            "source_runtime": str(src_runtime),
            "runtime_copy": str(runtime),
            "cap": float(args.cap),
            "gate": {
                "min_len_m": gate.min_len,
                "max_len_m": gate.max_len,
                "keep_rate_est": gate.keep_rate_est,
                "contamination_est": gate.contamination_est,
                "from_rows": gate.from_rows,
            },
            "bucket_len_stats": {
                "emed_lt_1p0": bucket_low,
                "emed_between_1p0_1p6": bucket_mid,
                "emed_gt_1p6": bucket_high,
            },
            "note": "dry-run only, no map bank built",
        }
        with open(exp_dir / "dry_run_report.json", "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print(f"[done] dry-run report: {exp_dir / 'dry_run_report.json'}")
        return

    build_stats = {
        "generated": 0,
        "accepted": 0,
        "rejected_low": 0,
        "rejected_high": 0,
        "num_shards": 0,
    }
    elapsed = 0.0
    if not bool(args.skip_build_mapbank):
        t0 = dt.datetime.now().timestamp()
        build_stats = _build_lenfiltered_bank(
            cfg_path=cfg_path,
            output_dir=out_bank,
            target_total=int(args.target_maps),
            shard_size=int(args.shard_size),
            workers=int(args.workers),
            seed=int(args.seed),
            gate=gate,
            raw_round_maps=int(args.raw_round_maps),
        )
        elapsed = dt.datetime.now().timestamp() - t0

        _write_metadata(
            out_dir=out_bank,
            target_total=int(args.target_maps),
            shard_size=int(args.shard_size),
            seed=int(args.seed),
            elapsed=float(elapsed),
            gate=gate,
            accepted=int(build_stats["accepted"]),
            generated=int(build_stats["generated"]),
            rejected_low=int(build_stats["rejected_low"]),
            rejected_high=int(build_stats["rejected_high"]),
            cfg=cfg,
        )
    else:
        print("[info] skip map-bank build by --skip-build-mapbank", flush=True)
        reuse_mapbank_dir = str(args.reuse_mapbank_dir).strip()
        if reuse_mapbank_dir:
            src_bank = Path(reuse_mapbank_dir).resolve()
            if not src_bank.exists():
                raise FileNotFoundError(f"--reuse-mapbank-dir not found: {src_bank}")
            _prepare_reuse_mapbank(runtime=runtime, reuse_mapbank_dir=src_bank)
            print(f"[info] reuse map bank linked: {runtime / 'data' / 'map_bank_20k'} -> {src_bank}", flush=True)

    if bool(args.do_train):
        print(
            f"[train] start | total_steps={int(args.train_total_steps)} "
            f"resume={bool(args.train_resume_from_checkpoint)} "
            f"rebuild_before_train={bool(args.train_rebuild_before_train)}",
            flush=True,
        )
        _run_train(
            runtime=runtime,
            total_steps=int(args.train_total_steps),
            resume_from_checkpoint=bool(args.train_resume_from_checkpoint),
            rebuild_before_train=bool(args.train_rebuild_before_train),
            require_gpu=(bool(args.require_gpu) and (not bool(args.allow_cpu_fallback))),
        )
        print("[train] done", flush=True)

    if bool(args.do_validate):
        print(f"[validate] start | max_steps={int(args.validate_max_steps)}", flush=True)
        _run_dynamic_validation(
            runtime=runtime,
            output_root=exp_dir,
            max_steps=int(args.validate_max_steps),
        )
        print("[validate] done", flush=True)

    report = {
        "experiment_dir": str(exp_dir),
        "runtime_copy": str(runtime),
        "map_bank_dir": str(out_bank),
        "cap": float(args.cap),
        "target_maps": int(args.target_maps),
        "build_stats": build_stats,
        "length_gate": {
            "min_len_m": float(gate.min_len),
            "max_len_m": float(gate.max_len),
            "keep_rate_est": float(gate.keep_rate_est),
            "contamination_est": float(gate.contamination_est),
            "from_rows": int(gate.from_rows),
        },
        "bucket_len_stats": {
            "emed_lt_1p0": bucket_low,
            "emed_between_1p0_1p6": bucket_mid,
            "emed_gt_1p6": bucket_high,
        },
        "elapsed_sec": float(elapsed),
        "pipeline": {
            "built_map_bank": bool(not args.skip_build_mapbank),
            "trained": bool(args.do_train),
            "validated": bool(args.do_validate),
            "train_total_steps": int(args.train_total_steps),
            "train_resume_from_checkpoint": bool(args.train_resume_from_checkpoint),
            "train_rebuild_before_train": bool(args.train_rebuild_before_train),
            "validate_max_steps": int(args.validate_max_steps),
        },
    }
    with open(exp_dir / "lenfilter_build_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
