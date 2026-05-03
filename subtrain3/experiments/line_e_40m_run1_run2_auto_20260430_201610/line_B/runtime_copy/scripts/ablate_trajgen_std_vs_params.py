#!/usr/bin/env python3
import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/fin/miniconda3/envs/rl_shared/bin/python'


def run(cmd):
    print('[cmd]', ' '.join(str(x) for x in cmd), flush=True)
    subprocess.run([str(x) for x in cmd], check=True, cwd=str(ROOT))


def read_overall(path: Path):
    with open(path, 'r', encoding='utf-8', newline='') as f:
        return next(csv.DictReader(f))


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out = ROOT / 'diagnostics' / f'trajgen_param_ablation_fullshard_{ts}'
    out.mkdir(parents=True, exist_ok=True)

    base_cfg = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))

    # Old-subtrain2-like baseline (trajectory-gen related)
    baseline_env = {
        'obstacle_count': 16,
        'obstacle_count_min': 14,
        'obstacle_count_max': 16,
        'map_pool_require_diverse_routes': False,
        # knobs absent -> default paper values in generator
        # cap=1.65, via=5, sigma=0.35, fair_iters=12, fair_alpha=0.06
    }

    variants = [
        {
            'name': 'old_s2_like',
            'set': baseline_env,
            'unset': ['human_paper_path_len_ratio_cap','human_paper_force_via_level','human_paper_sigma_scale','human_paper_fair_iters','human_paper_fair_alpha'],
        },
        {
            'name': 'current_s3_solidified',
            'set': {
                **baseline_env,
                'obstacle_count': 15,
                'human_paper_path_len_ratio_cap': 2.4,
                'human_paper_force_via_level': 4,
                'human_paper_sigma_scale': 0.42,
                'human_paper_fair_iters': 10,
                'human_paper_fair_alpha': 0.08,
            },
            'unset': [],
        },
        {
            'name': 'cap_only_2p4',
            'set': {**baseline_env, 'human_paper_path_len_ratio_cap': 2.4},
            'unset': ['human_paper_force_via_level','human_paper_sigma_scale','human_paper_fair_iters','human_paper_fair_alpha'],
        },
        {
            'name': 'via_only_4',
            'set': {**baseline_env, 'human_paper_force_via_level': 4},
            'unset': ['human_paper_path_len_ratio_cap','human_paper_sigma_scale','human_paper_fair_iters','human_paper_fair_alpha'],
        },
        {
            'name': 'sigma_only_0p42',
            'set': {**baseline_env, 'human_paper_sigma_scale': 0.42},
            'unset': ['human_paper_path_len_ratio_cap','human_paper_force_via_level','human_paper_fair_iters','human_paper_fair_alpha'],
        },
        {
            'name': 'fair_only_10_0p08',
            'set': {**baseline_env, 'human_paper_fair_iters': 10, 'human_paper_fair_alpha': 0.08},
            'unset': ['human_paper_path_len_ratio_cap','human_paper_force_via_level','human_paper_sigma_scale'],
        },
    ]

    rows = []
    seed = 691360444
    for i, v in enumerate(variants, start=1):
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        env = cfg.setdefault('env', {})
        for k in v.get('unset', []):
            if k in env:
                env.pop(k, None)
        env.update(v['set'])

        d = out / f'v{i:02d}_{v["name"]}'
        d.mkdir(parents=True, exist_ok=True)
        cfg_path = d / 'config.yaml'
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=False), encoding='utf-8')

        bank_dir = d / 'map_bank'
        run([
            PYTHON, ROOT / 'scripts' / 'build_map_bank.py',
            '--config', cfg_path,
            '--output-dir', bank_dir,
            '--total-maps', '128',
            '--shard-size', '8',
            '--workers', '16',
            '--seed', str(seed),
        ])

        eval_dir = d / 'full_shard_eval'
        run([
            PYTHON, ROOT / 'scripts' / 'eval_baseline_full_shards.py',
            '--config', cfg_path,
            '--map-bank-dir', bank_dir,
            '--output-dir', eval_dir,
            '--keep-merged-dir',
        ])

        ov = read_overall(eval_dir / 'baseline_eval_full_shards' / 'overall_stats.csv')
        row = {
            'variant': v['name'],
            'avg_emed_paper_over_seeds': float(ov['avg_emed_paper_over_seeds']),
            'std_emed_paper_over_seeds': float(ov['std_emed_paper_over_seeds']),
            'avg_human_len_ratio_vs_shortest': float(ov['avg_human_len_ratio_vs_shortest']),
            'std_human_len_ratio_vs_shortest': float(ov['std_human_len_ratio_vs_shortest']),
            'run_dir': str(d),
        }
        rows.append(row)

    # delta vs baseline
    base = rows[0]
    for r in rows:
        r['delta_mean_vs_old'] = r['avg_emed_paper_over_seeds'] - base['avg_emed_paper_over_seeds']
        r['delta_std_vs_old'] = r['std_emed_paper_over_seeds'] - base['std_emed_paper_over_seeds']

    sum_csv = out / 'ablation_summary.csv'
    with open(sum_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print('saved', sum_csv)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
