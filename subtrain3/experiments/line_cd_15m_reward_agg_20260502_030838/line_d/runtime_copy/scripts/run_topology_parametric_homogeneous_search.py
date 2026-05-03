#!/usr/bin/env python3
import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def _ts() -> str:
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def _run(cmd, cwd):
    print('[cmd]', ' '.join(str(x) for x in cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _read_overall(path: Path):
    with path.open('r', encoding='utf-8', newline='') as f:
        return next(csv.DictReader(f))


def parse_args():
    p = argparse.ArgumentParser(description='No-filter topology-only homogeneous search for target baseline_eMED_paper.')
    p.add_argument('--config', type=str, default=str(ROOT / 'config.yaml'))
    p.add_argument('--output-root', type=str, default=str(ROOT / 'diagnostics' / f'topology_no_filter_search_{_ts()}'))
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--probe-total-maps', type=int, default=192)
    p.add_argument('--probe-shard-size', type=int, default=8)
    p.add_argument('--target-mean', type=float, default=1.35)
    p.add_argument('--target-std', type=float, default=0.30)
    p.add_argument('--seeds', type=int, nargs='+', default=[20260421,20260422,20260423,20260424,20260425,20260426,20260427,20260428])
    return p.parse_args()


def score(mu, sd, target_mu, target_sd):
    # mean alignment primary; std secondary
    return abs(mu-target_mu) + 0.55*abs(sd-target_sd)


def main():
    args = parse_args()
    out_root = Path(args.output_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Pure parametric generation (no post-filtering) candidates.
    candidates = [
        {
            'name': 'topo_balanced_a',
            'params': {
                'obstacle-target': 16,
                'anchor-count': 5,
                'anchor-t-min': 0.18,
                'anchor-t-max': 0.84,
                'corridor-w-min': 0.78,
                'corridor-w-max': 1.12,
                'anchor-tang-jitter': 0.34,
                'anchor-norm-jitter': 0.20,
                'pair-r-min': 0.34,
                'pair-r-max': 0.56,
                'bg-r-min': 0.30,
                'bg-r-max': 0.52,
                'pair-min-clear': 0.10,
                'corridor-clear-half-width': 0.60,
                'start-goal-keepout': 0.82,
            },
        },
        {
            'name': 'topo_detour_b',
            'params': {
                'obstacle-target': 16,
                'anchor-count': 6,
                'anchor-t-min': 0.16,
                'anchor-t-max': 0.86,
                'corridor-w-min': 0.82,
                'corridor-w-max': 1.18,
                'anchor-tang-jitter': 0.38,
                'anchor-norm-jitter': 0.22,
                'pair-r-min': 0.36,
                'pair-r-max': 0.60,
                'bg-r-min': 0.30,
                'bg-r-max': 0.54,
                'pair-min-clear': 0.10,
                'corridor-clear-half-width': 0.58,
                'start-goal-keepout': 0.84,
            },
        },
        {
            'name': 'topo_compact_c',
            'params': {
                'obstacle-target': 16,
                'anchor-count': 4,
                'anchor-t-min': 0.22,
                'anchor-t-max': 0.80,
                'corridor-w-min': 0.72,
                'corridor-w-max': 1.00,
                'anchor-tang-jitter': 0.30,
                'anchor-norm-jitter': 0.16,
                'pair-r-min': 0.36,
                'pair-r-max': 0.58,
                'bg-r-min': 0.30,
                'bg-r-max': 0.50,
                'pair-min-clear': 0.08,
                'corridor-clear-half-width': 0.64,
                'start-goal-keepout': 0.82,
            },
        },
    ]

    # <= 800 maps validation budget
    if int(args.probe_total_maps) * len(candidates) > 800:
        raise ValueError('validation budget exceeded (>800 maps)')

    rows = []
    for i, cand in enumerate(candidates, start=1):
        run_dir = out_root / f'cand_{i:02d}_{cand["name"]}'
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON,
            str(ROOT / 'scripts' / 'build_map_bank_parametric_no_filter.py'),
            '--config', str(Path(args.config).resolve()),
            '--output-dir', str(run_dir),
            '--total-maps', str(int(args.probe_total_maps)),
            '--shard-size', str(int(args.probe_shard_size)),
            '--workers', str(int(args.workers)),
            '--seed', str(2026042700 + i*111),
            '--max-attempts-per-map', '260',
            '--run-baseline-eval',
            '--eval-seeds', *[str(int(s)) for s in args.seeds],
        ]
        for k, v in cand['params'].items():
            cmd.extend([f'--{k}', str(v)])
        _run(cmd, ROOT)

        ov = _read_overall(run_dir / 'baseline_eval' / 'overall_stats.csv')
        mu = float(ov['avg_emed_paper_over_seeds'])
        sd = float(ov['std_emed_paper_over_seeds'])
        lr_mu = float(ov['avg_human_len_ratio_vs_shortest'])
        lr_sd = float(ov['std_human_len_ratio_vs_shortest'])
        sc = score(mu, sd, float(args.target_mean), float(args.target_std))
        rows.append({
            'candidate': cand['name'],
            'avg_emed_paper_over_seeds': mu,
            'std_emed_paper_over_seeds': sd,
            'avg_human_len_ratio_vs_shortest': lr_mu,
            'std_human_len_ratio_vs_shortest': lr_sd,
            'score': sc,
            'run_dir': str(run_dir),
            'params': json.dumps(cand['params'], ensure_ascii=False),
        })
        print(f"[result] {cand['name']}: eMED={mu:.6f} ± {sd:.6f}, len_ratio={lr_mu:.3f}±{lr_sd:.3f}, score={sc:.6f}")

    rows.sort(key=lambda r: float(r['score']))
    best = rows[0]

    out_csv = out_root / 'candidate_summary.csv'
    with out_csv.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    manifest = {
        'goal': 'baseline_eMED_paper 1.3~1.4 ±0.3, no post-filter, topology-only control',
        'probe_total_maps': int(args.probe_total_maps),
        'probe_shard_size': int(args.probe_shard_size),
        'workers': int(args.workers),
        'seeds': [int(s) for s in args.seeds],
        'best': best,
        'summary_csv': str(out_csv),
    }
    (out_root / 'run_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n=== Done ===')
    print(f'summary_csv={out_csv}')
    print(f"best={best['candidate']} | eMED={float(best['avg_emed_paper_over_seeds']):.6f} ± {float(best['std_emed_paper_over_seeds']):.6f}")


if __name__ == '__main__':
    main()
