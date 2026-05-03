#!/usr/bin/env python3
"""
Blend v1: merge p3 (higher mean) + balanced low-var (stable spread)
No post-filtering, topology/layout-only control.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    cmd = [
        sys.executable,
        str(ROOT / 'scripts' / 'build_map_bank_parametric_no_filter.py'),
        '--config', str(ROOT / 'config.yaml'),
        '--output-dir', str(ROOT / 'diagnostics' / 'map_bank_target13x_topology_blend_v1_probe_20260427'),
        '--total-maps', '128',
        '--shard-size', '8',
        '--workers', '16',
        '--seed', '2026042711',
        '--obstacle-target', '17',
        '--anchor-count', '5',
        '--anchor-t-min', '0.20',
        '--anchor-t-max', '0.82',
        '--corridor-w-min', '0.76',
        '--corridor-w-max', '1.00',
        '--anchor-tang-jitter', '0.28',
        '--anchor-norm-jitter', '0.15',
        '--pair-r-min', '0.35',
        '--pair-r-max', '0.55',
        '--bg-r-min', '0.30',
        '--bg-r-max', '0.50',
        '--pair-min-clear', '0.10',
        '--corridor-clear-half-width', '0.57',
        '--start-goal-keepout', '0.83',
        '--eval-seeds', '20260421', '20260422', '20260423', '20260424', '20260425', '20260426', '20260427', '20260428',
    ]
    cmd.extend(sys.argv[1:])
    print('[cmd]', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))

if __name__ == '__main__':
    main()
