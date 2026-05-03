import glob
import os
import secrets
import subprocess
import sys
from datetime import datetime

import yaml


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_PATH = os.path.join(ROOT, "config.yaml")
BUILD_SCRIPT = os.path.join(ROOT, "scripts", "build_map_bank.py")
TRAIN_SCRIPT = os.path.join(ROOT, "train.py")


def _log(msg: str):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _resolve_dir(path_like: str) -> str:
    p = str(path_like)
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(ROOT, p))


def _clean_map_bank_dir(output_dir: str):
    patterns = ["shard_*.npz", "metadata.json"]
    removed = 0
    for pat in patterns:
        for fp in glob.glob(os.path.join(output_dir, pat)):
            if os.path.isfile(fp):
                os.remove(fp)
                removed += 1
    _log(f"map bank clean finished, removed={removed}, dir={output_dir}")


def _resolve_map_bank_seed(train_cfg: dict) -> tuple[int, str]:
    seed_raw = train_cfg.get("map_bank_seed", "auto")
    if isinstance(seed_raw, str):
        token = seed_raw.strip().lower()
        if token in ("", "auto", "random", "none", "null"):
            return int(secrets.randbelow(2**31 - 1)), "runtime-random(auto)"
    if seed_raw is None:
        return int(secrets.randbelow(2**31 - 1)), "runtime-random(none)"

    seed_val = int(seed_raw)
    if seed_val < 0:
        return int(secrets.randbelow(2**31 - 1)), "runtime-random(negative)"
    return seed_val, "fixed(config)"


def main():
    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(f"config not found: {CONFIG_PATH}")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get("train", {})
    env_cfg = cfg.get("env", {})

    rebuild = bool(train_cfg.get("rebuild_map_bank_before_train", True))
    clean_before = bool(train_cfg.get("map_bank_clean_before_build", True))

    output_dir = _resolve_dir(train_cfg.get("map_bank_output_dir", env_cfg.get("disk_map_bank_dir", "data/map_bank_20k")))
    total_maps = int(train_cfg.get("map_bank_total_maps", 20000))
    shard_size = int(train_cfg.get("map_bank_shard_size", 1000))
    workers = int(train_cfg.get("map_bank_workers", max(1, min(8, os.cpu_count() or 8))))
    seed, seed_mode = _resolve_map_bank_seed(train_cfg)

    if rebuild:
        os.makedirs(output_dir, exist_ok=True)
        if clean_before:
            _clean_map_bank_dir(output_dir)
        _log(
            "start map bank build: "
            f"output_dir={output_dir}, total_maps={total_maps}, shard_size={shard_size}, workers={workers}, seed={seed}, seed_mode={seed_mode}"
        )
        build_cmd = [
            sys.executable,
            BUILD_SCRIPT,
            "--config",
            CONFIG_PATH,
            "--output-dir",
            output_dir,
            "--total-maps",
            str(total_maps),
            "--shard-size",
            str(shard_size),
            "--workers",
            str(workers),
            "--seed",
            str(seed),
        ]
        subprocess.run(build_cmd, cwd=ROOT, check=True)
        _log("map bank build done")
    else:
        _log("skip map bank rebuild (train.rebuild_map_bank_before_train=false)")

    _log("start training")
    train_cmd = [sys.executable, "-u", TRAIN_SCRIPT]
    rc = subprocess.call(train_cmd, cwd=ROOT)
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
