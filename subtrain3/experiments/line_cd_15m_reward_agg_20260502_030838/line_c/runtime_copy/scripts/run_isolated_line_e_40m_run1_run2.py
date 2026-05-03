#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import datetime as dt
import difflib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DEFAULT = "/home/fin/miniconda3/envs/rl_shared/bin/python"
SOURCE_DEFAULT = (
    ROOT
    / "experiments"
    / "line_e_16to20_lenfilter_cap233_full20m_official_20260430_042827"
    / "runtime_copy"
)
COPY_ITEMS = ["train.py", "config.yaml", "env", "planner", "model", "utils", "scripts"]


def _ts() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def _run(cmd: List[str], cwd: Path, env: Dict[str, str] | None = None, log_path: Path | None = None) -> int:
    if log_path is None:
        print("[cmd]", " ".join(cmd), flush=True)
        return int(subprocess.run(cmd, cwd=str(cwd), env=env, check=True).returncode)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[cmd]", " ".join(cmd), "| log:", str(log_path), flush=True)
    with open(log_path, "w", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=f, stderr=subprocess.STDOUT, text=True)
        return int(p.wait())


def _copy_file_or_dir(src: Path, dst: Path):
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def _copy_runtime(src_runtime: Path, dst_runtime: Path):
    dst_runtime.mkdir(parents=True, exist_ok=True)
    for item in COPY_ITEMS:
        s = src_runtime / item
        if not s.exists():
            raise FileNotFoundError(f"missing source item: {s}")
        _copy_file_or_dir(s, dst_runtime / item)


def _copytree_hardlink(src: Path, dst: Path):
    def _link_or_copy(s, d):
        try:
            os.link(s, d)
        except Exception:
            shutil.copy2(s, d)

    shutil.copytree(src, dst, copy_function=_link_or_copy)


def _prepare_mapbank(src_runtime: Path, dst_runtime: Path, mode: str):
    src_bank = src_runtime / "data" / "map_bank_20k"
    if not src_bank.exists():
        raise FileNotFoundError(f"source map bank missing: {src_bank}")
    dst_data = dst_runtime / "data"
    dst_data.mkdir(parents=True, exist_ok=True)
    dst_bank = dst_data / "map_bank_20k"
    if dst_bank.exists() or dst_bank.is_symlink():
        if dst_bank.is_symlink() or dst_bank.is_file():
            dst_bank.unlink(missing_ok=True)
        else:
            shutil.rmtree(dst_bank, ignore_errors=True)

    mode = mode.lower().strip()
    if mode == "symlink":
        os.symlink(str(src_bank), str(dst_bank), target_is_directory=True)
    elif mode == "hardlink":
        _copytree_hardlink(src_bank, dst_bank)
    elif mode == "copy":
        shutil.copytree(src_bank, dst_bank)
    else:
        raise ValueError(f"unsupported mapbank mode: {mode}")


def _load_cfg(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_cfg(path: Path, cfg: dict):
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)


def _patch_train_imports(train_py: Path):
    txt = train_py.read_text(encoding="utf-8")
    txt = txt.replace(
        "from model.network import SharedControlNet\n",
        "from model.network_ab import SharedControlNet\n",
    )
    txt = txt.replace(
        "from model.hppo import HPPO, RolloutBuffer\n",
        "from model.hppo_ab import HPPO, RolloutBuffer\n",
    )
    marker = '        activation_negative_slope=float(config["train"].get("activation_negative_slope", 0.01)),\n'
    if marker in txt and "split_actor_encoders" not in txt:
        txt = txt.replace(
            marker,
            marker +
            '        split_actor_encoders=bool(config["train"].get("split_actor_encoders", False)),\n',
            1,
        )
    train_py.write_text(txt, encoding="utf-8")


def _patch_train_diag_fields(train_py: Path):
    txt = train_py.read_text(encoding="utf-8")
    if "early_stop_d = int(update_stats.get(\"early_stop_d\"" in txt:
        return
    anchor = "                    entropy_d_by_can = float(update_stats.get(\"entropy_d_by_can\", 0.0))\n"
    inject = (
        "                    entropy_d_by_can = float(update_stats.get(\"entropy_d_by_can\", 0.0))\n"
        "                    early_stop_d = int(update_stats.get(\"early_stop_d\", update_early_stop))\n"
        "                    early_stop_c = int(update_stats.get(\"early_stop_c\", update_early_stop))\n"
        "                    epochs_ran_d = int(update_stats.get(\"epochs_ran_d\", update_epochs_ran))\n"
        "                    epochs_ran_c = int(update_stats.get(\"epochs_ran_c\", update_epochs_ran))\n"
        "                    exec_sample_count = float(update_stats.get(\"exec_sample_count\", 0.0))\n"
        "                    exec_sample_ratio = float(update_stats.get(\"exec_sample_ratio\", 0.0))\n"
        "                    skip_update_c_batch_count = int(update_stats.get(\"skip_update_c_batch_count\", 0))\n"
    )
    if anchor not in txt:
        raise RuntimeError("patch train diag fields failed: anchor not found")
    txt = txt.replace(anchor, inject, 1)

    call_anchor = "                        entropy_d_by_can,\n"
    call_inject = (
        "                        entropy_d_by_can,\n"
        "                        early_stop_d,\n"
        "                        early_stop_c,\n"
        "                        epochs_ran_d,\n"
        "                        epochs_ran_c,\n"
        "                        exec_sample_count,\n"
        "                        exec_sample_ratio,\n"
        "                        skip_update_c_batch_count,\n"
    )
    if call_anchor not in txt:
        raise RuntimeError("patch train diag fields failed: logger call anchor not found")
    txt = txt.replace(call_anchor, call_inject, 1)
    train_py.write_text(txt, encoding="utf-8")


def _patch_logger_diag_fields(logger_py: Path):
    txt = logger_py.read_text(encoding="utf-8")
    if "\"early_stop_d\"," in txt:
        return

    header_anchor = "            \"entropy_d_by_can\",\n        ]\n"
    header_inject = (
        "            \"entropy_d_by_can\",\n"
        "            \"early_stop_d\",\n"
        "            \"early_stop_c\",\n"
        "            \"epochs_ran_d\",\n"
        "            \"epochs_ran_c\",\n"
        "            \"exec_sample_count\",\n"
        "            \"exec_sample_ratio\",\n"
        "            \"skip_update_c_batch_count\",\n"
        "        ]\n"
    )
    if header_anchor not in txt:
        raise RuntimeError("patch logger diag fields failed: header anchor not found")
    txt = txt.replace(header_anchor, header_inject, 1)

    sig_anchor = "        entropy_d_by_can,\n    ):\n"
    sig_inject = (
        "        entropy_d_by_can,\n"
        "        early_stop_d,\n"
        "        early_stop_c,\n"
        "        epochs_ran_d,\n"
        "        epochs_ran_c,\n"
        "        exec_sample_count,\n"
        "        exec_sample_ratio,\n"
        "        skip_update_c_batch_count,\n"
        "    ):\n"
    )
    if sig_anchor not in txt:
        raise RuntimeError("patch logger diag fields failed: signature anchor not found")
    txt = txt.replace(sig_anchor, sig_inject, 1)

    row_anchor = "                    f\"{entropy_d_by_can:.6f}\",\n                ]\n            )\n"
    row_inject = (
        "                    f\"{entropy_d_by_can:.6f}\",\n"
        "                    f\"{early_stop_d:.0f}\",\n"
        "                    f\"{early_stop_c:.0f}\",\n"
        "                    f\"{epochs_ran_d:.0f}\",\n"
        "                    f\"{epochs_ran_c:.0f}\",\n"
        "                    f\"{exec_sample_count:.2f}\",\n"
        "                    f\"{exec_sample_ratio:.6f}\",\n"
        "                    f\"{skip_update_c_batch_count:.0f}\",\n"
        "                ]\n"
        "            )\n"
    )
    if row_anchor not in txt:
        raise RuntimeError("patch logger diag fields failed: row anchor not found")
    txt = txt.replace(row_anchor, row_inject, 1)
    logger_py.write_text(txt, encoding="utf-8")


def _install_templates(runtime: Path):
    tpl_net = ROOT / "scripts" / "template_network_ab.py"
    tpl_hppo = ROOT / "scripts" / "template_hppo_ab.py"
    if not tpl_net.exists() or not tpl_hppo.exists():
        raise FileNotFoundError("AB templates missing under subtrain3/scripts")
    shutil.copy2(tpl_net, runtime / "model" / "network_ab.py")
    shutil.copy2(tpl_hppo, runtime / "model" / "hppo_ab.py")


def _configure_runtime(runtime: Path, line: str, total_steps: int):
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
    t["checkpoint_dir"] = "checkpoints"
    t["save_interval"] = int(t.get("save_interval", 500000))
    t["log_csv_path"] = f"logs/train_log_line_{line.lower()}_40m.csv"

    # Run1/Run2 common core
    t["split_update_enabled"] = True
    t["entropy_adapt_enabled"] = False
    t["anti_collapse_enabled"] = False
    t["target_kl_d"] = 0.03
    t["target_kl_c"] = 0.06
    t["continuous_policy_coef"] = 1.5
    t["clip_ratio"] = 0.2

    if line.upper() == "A":
        t["split_actor_encoders"] = False
        t["entropy_coef_d_fixed"] = 0.01
        t["entropy_coef_c_fixed"] = 0.003
        t["entropy_coef_d"] = 0.01
        t["entropy_coef_c"] = 0.003
    elif line.upper() == "B":
        t["split_actor_encoders"] = True
        t["entropy_coef_d_fixed"] = 0.01
        t["entropy_coef_c_fixed"] = 0.005
        t["entropy_coef_d"] = 0.01
        t["entropy_coef_c"] = 0.005
    else:
        raise ValueError(f"unsupported line: {line}")

    e["use_disk_map_bank"] = True
    e["disk_map_bank_dir"] = str((runtime / "data" / "map_bank_20k").resolve())
    _save_cfg(cfg_path, cfg)


def _rows_count(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return sum(1 for _ in r)


def _diff_excerpt(src: Path, dst: Path, out: Path, max_lines: int = 220):
    a = src.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    b = dst.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    diff = list(
        difflib.unified_diff(a, b, fromfile=str(src), tofile=str(dst), n=2)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        if len(diff) <= max_lines:
            f.writelines(diff)
        else:
            f.writelines(diff[:max_lines])
            f.write(f"\n... truncated {len(diff)-max_lines} lines ...\n")


def _smoke_validate_runtime(runtime: Path, python_bin: str, line: str, smoke_steps: int, require_gpu: bool):
    cfg_path = runtime / "config.yaml"
    cfg = _load_cfg(cfg_path)
    cfg_bak = json.loads(json.dumps(cfg))

    # run tiny smoke end-to-end with same code path
    cfg["train"]["resume_from_checkpoint"] = False
    cfg["train"]["resume_max_step"] = 0
    cfg["train"]["total_steps"] = int(smoke_steps)
    cfg["train"]["save_interval"] = int(max(smoke_steps, 512))
    cfg["train"]["log_csv_path"] = f"logs/train_log_line_{line.lower()}_smoke.csv"
    _save_cfg(cfg_path, cfg)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    if require_gpu:
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")

    log_path = runtime.parent / "validation" / f"smoke_line_{line.lower()}.log"
    rc = _run([python_bin, "-u", "train.py"], cwd=runtime, env=env, log_path=log_path)

    # restore formal config
    _save_cfg(cfg_path, cfg_bak)

    txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    has_ab_banner = ("[AB-HPPO]" in txt)
    has_cuda_line = (("Device: cuda" in txt) or ("Device: cuda:0" in txt))
    rows = _rows_count(runtime / cfg["train"]["log_csv_path"])

    return {
        "rc": int(rc),
        "rows": int(rows),
        "has_ab_banner": bool(has_ab_banner),
        "has_cuda_line": bool(has_cuda_line),
        "smoke_log": str(log_path),
    }


def _gpu_probe(python_bin: str, cwd: Path):
    code = (
        "import torch, json; "
        "print(json.dumps({'cuda_available': bool(torch.cuda.is_available()), 'device_count': int(torch.cuda.device_count())}))"
    )
    out = subprocess.check_output([python_bin, "-c", code], cwd=str(cwd), text=True)
    return json.loads(out.strip())


def _write_manifest(exp_dir: Path, data: dict):
    p = exp_dir / "manifest_run1_run2_40m.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description="Create isolated Run1/Run2 40M A/B experiment from line_e runtime")
    ap.add_argument("--source-runtime", type=str, default=str(SOURCE_DEFAULT))
    ap.add_argument("--output-root", type=str, default=str(ROOT / "experiments"))
    ap.add_argument("--name", type=str, default="line_e_40m_run1_run2_auto")
    ap.add_argument("--total-steps", type=int, default=20_000_000)
    ap.add_argument("--python-bin", type=str, default=PYTHON_DEFAULT)
    ap.add_argument("--mapbank-mode", type=str, default="hardlink", choices=["hardlink", "copy", "symlink"])
    ap.add_argument("--do-validate", action="store_true", default=True)
    ap.add_argument("--smoke-steps", type=int, default=16384)
    ap.add_argument("--require-gpu", action="store_true", default=True)
    ap.add_argument("--do-formal-run", action="store_true", default=False)
    args = ap.parse_args()

    src_runtime = Path(args.source_runtime).resolve()
    if not src_runtime.exists():
        raise FileNotFoundError(f"source runtime missing: {src_runtime}")

    exp_dir = Path(args.output_root).resolve() / f"{args.name}_{_ts()}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    gpu_info = _gpu_probe(args.python_bin, src_runtime)
    if args.require_gpu and (not bool(gpu_info.get("cuda_available", False))):
        raise RuntimeError("CUDA unavailable under selected python env; abort.")

    manifest = {
        "created_at": dt.datetime.now().isoformat(),
        "source_runtime": str(src_runtime),
        "experiment_root": str(exp_dir),
        "gpu_probe": gpu_info,
        "lines": {},
        "validation": {},
    }

    for line in ["A", "B"]:
        line_dir = exp_dir / f"line_{line}"
        runtime = line_dir / "runtime_copy"
        _copy_runtime(src_runtime, runtime)
        _prepare_mapbank(src_runtime, runtime, mode=args.mapbank_mode)
        _install_templates(runtime)
        _patch_train_imports(runtime / "train.py")
        _patch_train_diag_fields(runtime / "train.py")
        _patch_logger_diag_fields(runtime / "utils" / "logger.py")
        _configure_runtime(runtime, line=line, total_steps=int(args.total_steps))

        manifest["lines"][line] = {
            "runtime": str(runtime),
            "config": str(runtime / "config.yaml"),
            "map_bank": str(runtime / "data" / "map_bank_20k"),
            "train_log": str(runtime / f"logs/train_log_line_{line.lower()}_40m.csv"),
        }

        # capture patch evidence
        _diff_excerpt(src_runtime / "train.py", runtime / "train.py", line_dir / "validation" / "diff_train_imports.txt")
        _diff_excerpt(src_runtime / "model" / "network.py", runtime / "model" / "network_ab.py", line_dir / "validation" / "diff_network_to_ab.txt")
        _diff_excerpt(src_runtime / "model" / "hppo.py", runtime / "model" / "hppo_ab.py", line_dir / "validation" / "diff_hppo_to_ab.txt")

    # dynamic validation for full chain (short smoke run per line)
    if args.do_validate:
        for line in ["A", "B"]:
            runtime = exp_dir / f"line_{line}" / "runtime_copy"
            val = _smoke_validate_runtime(
                runtime=runtime,
                python_bin=args.python_bin,
                line=line,
                smoke_steps=int(args.smoke_steps),
                require_gpu=bool(args.require_gpu),
            )
            manifest["validation"][line] = val

    _write_manifest(exp_dir, manifest)

    # optional formal run (A then B), each is full 40m standalone
    if args.do_formal_run:
        for line in ["A", "B"]:
            runtime = exp_dir / f"line_{line}" / "runtime_copy"
            out_log = exp_dir / f"line_{line}" / "train_stdout_40m.log"
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            if args.require_gpu:
                env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
            _run([args.python_bin, "-u", "train.py"], cwd=runtime, env=env, log_path=out_log)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("\n[done] experiment root:", exp_dir)


if __name__ == "__main__":
    main()
