#!/usr/bin/env python3
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main():
    cmd = [
        sys.executable, str(ROOT / 'scripts' / 'build_map_bank_parametric_no_filter.py'),
        '--config', str(ROOT / 'config.yaml'),
        '--output-dir', str(ROOT / 'diagnostics' / 'map_bank_profile_p3_1358'),
        '--total-maps', '128', '--shard-size', '8', '--workers', '16', '--seed', '2026042703',
        '--obstacle-target', '18', '--anchor-count', '5', '--anchor-t-min', '0.21', '--anchor-t-max', '0.81',
        '--corridor-w-min', '0.74', '--corridor-w-max', '0.92', '--anchor-tang-jitter', '0.24', '--anchor-norm-jitter', '0.12',
        '--pair-r-min', '0.35', '--pair-r-max', '0.54', '--bg-r-min', '0.31', '--bg-r-max', '0.48',
        '--pair-min-clear', '0.10', '--corridor-clear-half-width', '0.54', '--start-goal-keepout', '0.84',
        '--eval-seeds', '20260421', '20260422', '20260423', '20260424', '20260425', '20260426',
    ]
    cmd.extend(sys.argv[1:])
    print('[cmd]', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))

if __name__ == '__main__':
    main()
