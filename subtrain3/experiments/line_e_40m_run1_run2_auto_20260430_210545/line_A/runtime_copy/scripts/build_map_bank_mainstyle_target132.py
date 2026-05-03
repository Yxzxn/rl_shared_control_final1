#!/usr/bin/env python3
"""
Main-style map-bank builder targeting baseline_eMED_paper ~1.32 with std close to current chain.

Design: keep subtrain3 main generator path intact (build_map_bank.py), only apply
small config overrides tied to paper semantics/global uncertainty:
1) enforce diverse topological routes in map pool;
2) fix obstacle count at upper bound (16) for stable-but-harder clutter;
3) slightly relax obstacle-uniformity acceptance thresholds to reduce over-regular maps.

No post-filtering by eMED.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--base-config', type=str, default=str(ROOT / 'config.yaml'))
    p.add_argument('--output-dir', type=str, default=str(ROOT / 'diagnostics' / 'map_bank_mainstyle_target132_probe_20260427'))
    p.add_argument('--total-maps', type=int, default=256)
    p.add_argument('--shard-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--seed', type=int, default=None)

    # Key low-intrusion knobs
    p.add_argument('--enable-diverse-routes', action='store_true', default=True)
    p.add_argument('--disable-diverse-routes', action='store_true')
    p.add_argument('--obstacle-min', type=int, default=16)
    p.add_argument('--obstacle-max', type=int, default=16)
    p.add_argument('--nn-cv-target', type=float, default=0.22)
    p.add_argument('--grid-cv-target', type=float, default=0.58)
    p.add_argument('--clark-target', type=float, default=1.18)

    p.add_argument('--run-baseline-eval', action='store_true', default=True)
    p.add_argument('--no-run-baseline-eval', action='store_true')
    p.add_argument('--eval-seeds', nargs='+', default=['20260421','20260422','20260423','20260424','20260425','20260426','20260427','20260428'])
    return p.parse_args()


def main():
    args = parse_args()

    with open(args.base_config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    cfg.setdefault('env', {})
    env = cfg['env']

    # Keep paper trajectory semantics unchanged
    env['human_traj_mode'] = str(env.get('human_traj_mode', 'paper'))

    # Three key edits
    use_diverse = bool(args.enable_diverse_routes) and (not bool(args.disable_diverse_routes))
    env['map_pool_require_diverse_routes'] = bool(use_diverse)
    env['obstacle_count_min'] = int(args.obstacle_min)
    env['obstacle_count_max'] = int(args.obstacle_max)
    env['obstacle_count'] = int(args.obstacle_max)
    env['obstacle_nn_cv_target'] = float(args.nn_cv_target)
    env['obstacle_grid_cv_target'] = float(args.grid_cv_target)
    env['obstacle_clark_target'] = float(args.clark_target)

    tmp_cfg = ROOT / 'diagnostics' / '_tmp_mainstyle_target132_config.yaml'
    tmp_cfg.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp_cfg, 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=False)

    build_cmd = [
        sys.executable,
        str(ROOT / 'scripts' / 'build_map_bank.py'),
        '--config', str(tmp_cfg),
        '--output-dir', str(args.output_dir),
        '--total-maps', str(int(args.total_maps)),
        '--shard-size', str(int(args.shard_size)),
        '--workers', str(int(args.workers)),
    ]
    if args.seed is not None:
        build_cmd.extend(['--seed', str(int(args.seed))])

    print('[build]', ' '.join(build_cmd))
    subprocess.run(build_cmd, check=True, cwd=str(ROOT))

    do_eval = bool(args.run_baseline_eval) and (not bool(args.no_run_baseline_eval))
    if do_eval:
        eval_dir = Path(args.output_dir) / 'baseline_eval'
        eval_cmd = [
            '/home/fin/miniconda3/envs/rl_shared/bin/python',
            str(ROOT / 'scripts' / 'continual_trigger_baseline_med.py'),
            '--config', str(tmp_cfg),
            '--output-dir', str(eval_dir),
            '--use-disk-map-bank',
            '--disk-map-bank-dir', str(args.output_dir),
            '--no-intention-planner', 'gvd_v5',
            '--no-report',
            '--follow-human-traj-motion',
            '--seeds', *[str(s) for s in args.eval_seeds],
        ]
        print('[eval ]', ' '.join(eval_cmd))
        subprocess.run(eval_cmd, check=True, cwd=str(ROOT))

        overall = eval_dir / 'overall_stats.csv'
        with open(overall, 'r', encoding='utf-8', newline='') as f:
            r = next(csv.DictReader(f))
        print(
            'baseline_eMED_paper='
            f"{float(r['avg_emed_paper_over_seeds']):.6f} ± {float(r['std_emed_paper_over_seeds']):.6f}"
        )


if __name__ == '__main__':
    main()
