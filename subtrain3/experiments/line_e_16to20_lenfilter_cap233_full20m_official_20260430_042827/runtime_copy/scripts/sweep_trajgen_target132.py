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


def _run(cmd):
    print('[cmd]', ' '.join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], check=True, cwd=str(ROOT))


def _read_overall(csv_path: Path):
    with open(csv_path, 'r', encoding='utf-8', newline='') as f:
        return next(csv.DictReader(f))


def main():
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_root = ROOT / 'diagnostics' / f'trajgen_target132_sweep_{ts}'
    out_root.mkdir(parents=True, exist_ok=True)

    with open(ROOT / 'config.yaml', 'r', encoding='utf-8') as f:
        base_cfg = yaml.safe_load(f)

    candidates = [
        {
            'name': 'mild_cap185',
            'human_paper_path_len_ratio_cap': 1.85,
            'human_paper_force_via_level': 5,
            'human_paper_sigma_scale': 0.38,
            'human_paper_fair_iters': 12,
            'human_paper_fair_alpha': 0.06,
        },
        {
            'name': 'mid_cap210_v4',
            'human_paper_path_len_ratio_cap': 2.10,
            'human_paper_force_via_level': 4,
            'human_paper_sigma_scale': 0.40,
            'human_paper_fair_iters': 11,
            'human_paper_fair_alpha': 0.07,
        },
        {
            'name': 'strong_cap240_v4',
            'human_paper_path_len_ratio_cap': 2.40,
            'human_paper_force_via_level': 4,
            'human_paper_sigma_scale': 0.42,
            'human_paper_fair_iters': 10,
            'human_paper_fair_alpha': 0.08,
        },
    ]

    rows = []
    for i, cand in enumerate(candidates, start=1):
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg.setdefault('env', {})
        env = cfg['env']
        env['map_pool_require_diverse_routes'] = False
        env['obstacle_count_min'] = 14
        env['obstacle_count_max'] = 16
        env['obstacle_count'] = 15
        env['human_traj_mode'] = 'paper'
        for k, v in cand.items():
            if k == 'name':
                continue
            env[k] = v

        cand_dir = out_root / f'cand_{i:02d}_{cand["name"]}'
        cand_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cand_dir / 'config.yaml'
        with open(cfg_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)

        map_dir = cand_dir / 'map_bank'
        _run([
            PYTHON, str(ROOT / 'scripts' / 'build_map_bank.py'),
            '--config', str(cfg_path),
            '--output-dir', str(map_dir),
            '--total-maps', '128',
            '--shard-size', '8',
            '--workers', '16',
        ])

        eval_dir = cand_dir / 'baseline_eval'
        _run([
            PYTHON, str(ROOT / 'scripts' / 'continual_trigger_baseline_med.py'),
            '--config', str(cfg_path),
            '--output-dir', str(eval_dir),
            '--use-disk-map-bank',
            '--disk-map-bank-dir', str(map_dir),
            '--no-intention-planner', 'gvd_v5',
            '--no-report',
            '--follow-human-traj-motion',
            '--seeds', '20260421', '20260422', '20260423', '20260424', '20260425', '20260426', '20260427', '20260428',
        ])

        ov = _read_overall(eval_dir / 'overall_stats.csv')
        mu = float(ov['avg_emed_paper_over_seeds'])
        sd = float(ov['std_emed_paper_over_seeds'])
        rows.append({
            'candidate': cand['name'],
            'avg_emed_paper_over_seeds': mu,
            'std_emed_paper_over_seeds': sd,
            'score_to_target': abs(mu - 1.32) + 0.35 * abs(sd - 0.18),
            'run_dir': str(cand_dir),
            'params': json.dumps(cand, ensure_ascii=True),
        })

    rows = sorted(rows, key=lambda r: r['score_to_target'])
    sum_csv = out_root / 'summary.csv'
    with open(sum_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    best = rows[0]
    print('\n=== Best ===')
    print(best)
    print('summary:', sum_csv)


if __name__ == '__main__':
    main()
