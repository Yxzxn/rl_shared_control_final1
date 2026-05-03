#!/usr/bin/env python3
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def main():
    cmd = [
        sys.executable, str(ROOT / 'scripts' / 'build_map_bank_parametric_no_filter.py'),
        '--config', str(ROOT / 'config.yaml'),
        '--output-dir', str(ROOT / 'diagnostics' / 'map_bank_profile_balanced_12198'),
        '--total-maps', '192', '--shard-size', '8', '--workers', '16', '--seed', '2026042701',
        '--obstacle-target', '16', '--anchor-count', '5', '--anchor-t-min', '0.18', '--anchor-t-max', '0.84',
        '--corridor-w-min', '0.78', '--corridor-w-max', '1.12', '--anchor-tang-jitter', '0.34', '--anchor-norm-jitter', '0.20',
        '--pair-r-min', '0.34', '--pair-r-max', '0.56', '--bg-r-min', '0.30', '--bg-r-max', '0.52',
        '--pair-min-clear', '0.10', '--corridor-clear-half-width', '0.60', '--start-goal-keepout', '0.82',
        '--eval-seeds', '20260421', '20260422', '20260423', '20260424', '20260425', '20260426', '20260427', '20260428',
    ]
    cmd.extend(sys.argv[1:])
    print('[cmd]', ' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))

if __name__ == '__main__':
    main()
