#!/usr/bin/env python3
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/fin/miniconda3/envs/rl_shared/bin/python'


def parse_args():
    p = argparse.ArgumentParser(description='Full-shard baseline evaluator (non-invasive).')
    p.add_argument('--config', type=str, required=True)
    p.add_argument('--map-bank-dir', type=str, required=True)
    p.add_argument('--output-dir', type=str, required=True)
    p.add_argument('--seeds', nargs='+', default=['20260421','20260422','20260423','20260424','20260425','20260426','20260427','20260428'])
    p.add_argument('--keep-merged-dir', action='store_true')
    return p.parse_args()


def _merge_shards(src_dir: Path, dst_dir: Path):
    with open(src_dir / 'metadata.json', 'r', encoding='utf-8') as f:
        meta = json.load(f)
    shards = meta.get('shards', [])
    if not shards:
        raise RuntimeError(f'No shards in metadata: {src_dir}')

    maps_all = []
    inflated_all = []
    trajs = []

    for s in shards:
        sp = src_dir / str(s['file'])
        if not sp.exists():
            raise FileNotFoundError(f'Missing shard: {sp}')
        with np.load(sp, allow_pickle=False) as d:
            maps = np.asarray(d['maps'], dtype=np.uint8)
            infl = np.asarray(d['inflated_maps'], dtype=np.uint8)
            tc = np.asarray(d['human_traj_concat'], dtype=np.float32)
            to = np.asarray(d['human_traj_offsets'], dtype=np.int64)
            tl = np.asarray(d['human_traj_lengths'], dtype=np.int64)

        maps_all.append(maps)
        inflated_all.append(infl)
        for off, ln in zip(to.tolist(), tl.tolist()):
            off_i = int(off)
            ln_i = int(ln)
            trajs.append(tc[off_i:off_i + ln_i].astype(np.float32, copy=False))

    maps_cat = np.concatenate(maps_all, axis=0) if maps_all else np.zeros((0,1,1), dtype=np.uint8)
    infl_cat = np.concatenate(inflated_all, axis=0) if inflated_all else np.zeros((0,1,1), dtype=np.uint8)

    traj_lengths = np.asarray([len(t) for t in trajs], dtype=np.int64)
    traj_offsets = np.zeros((len(traj_lengths),), dtype=np.int64)
    if len(traj_lengths) > 1:
        traj_offsets[1:] = np.cumsum(traj_lengths[:-1], dtype=np.int64)
    traj_concat = np.vstack(trajs).astype(np.float32, copy=False) if len(trajs) > 0 else np.zeros((0,2), dtype=np.float32)

    dst_dir.mkdir(parents=True, exist_ok=True)
    shard_name = 'shard_00000.npz'
    np.savez_compressed(
        dst_dir / shard_name,
        maps=maps_cat,
        inflated_maps=infl_cat,
        human_traj_concat=traj_concat,
        human_traj_offsets=traj_offsets,
        human_traj_lengths=traj_lengths,
    )

    merged_meta = {
        'version': int(meta.get('version', 1)),
        'created_at': str(meta.get('created_at', '')),
        'total_maps': int(maps_cat.shape[0]),
        'target_total_maps': int(maps_cat.shape[0]),
        'shard_size': int(maps_cat.shape[0]),
        'num_shards': 1,
        'map_size': float(meta.get('map_size', 10.0)),
        'resolution': float(meta.get('resolution', 0.05)),
        'grid_size': int(meta.get('grid_size', maps_cat.shape[-1] if maps_cat.ndim == 3 else 0)),
        'seed': int(meta.get('seed', 0)) if str(meta.get('seed', '0')).isdigit() else 0,
        'merged_from': str(src_dir),
        'shards': [{'file': shard_name, 'count': int(maps_cat.shape[0])}],
    }
    with open(dst_dir / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(merged_meta, f, ensure_ascii=True, indent=2)


def main():
    args = parse_args()
    cfg = Path(args.config).resolve()
    src = Path(args.map_bank_dir).resolve()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    if args.keep_merged_dir:
        merged_dir = out / 'merged_full_shard_bank'
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        _merge_shards(src, merged_dir)
    else:
        tmp = tempfile.TemporaryDirectory(prefix='merged_bank_', dir=str(ROOT / 'diagnostics'))
        merged_dir = Path(tmp.name)
        _merge_shards(src, merged_dir)

    eval_out = out / 'baseline_eval_full_shards'
    cmd = [
        PYTHON,
        str(ROOT / 'scripts' / 'continual_trigger_baseline_med.py'),
        '--config', str(cfg),
        '--output-dir', str(eval_out),
        '--use-disk-map-bank',
        '--disk-map-bank-dir', str(merged_dir),
        '--no-intention-planner', 'gvd_v5',
        '--no-report',
        '--follow-human-traj-motion',
        '--seeds', *[str(s) for s in args.seeds],
    ]
    print('[cmd]', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))

    overall_csv = eval_out / 'overall_stats.csv'
    with open(overall_csv, 'r', encoding='utf-8', newline='') as f:
        row = next(csv.DictReader(f))
    print(
        'baseline_eMED_paper='
        f"{float(row['avg_emed_paper_over_seeds']):.6f} ± {float(row['std_emed_paper_over_seeds']):.6f}"
    )


if __name__ == '__main__':
    main()
