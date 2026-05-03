import argparse
import csv
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import env.shared_env as shared_env_mod
from env.shared_env import SharedEnv
from model.network import SharedControlNet


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _policy_action(net, state_map, state_vec, device, deterministic=True):
    map_t = torch.as_tensor(state_map, dtype=torch.float32, device=device).unsqueeze(0)
    vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        logits, mu_raw, std, _ = net(map_t, vec_t)
        low = torch.as_tensor([0.5, 0.1], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        span = torch.as_tensor([4.5, 3.4], dtype=mu_raw.dtype, device=mu_raw.device).view(1, 2)
        if deterministic:
            a_d = int(torch.argmax(logits, dim=-1).item())
            a_c = (low + span * torch.sigmoid(mu_raw)).squeeze(0)
        else:
            dist_d = torch.distributions.Categorical(logits=logits)
            dist_c = torch.distributions.Normal(mu_raw, std)
            a_d = int(dist_d.sample().item())
            z = dist_c.sample()
            a_c = (low + span * torch.sigmoid(z)).squeeze(0)
    a_c = a_c.detach().cpu().numpy().astype(np.float32)
    a_c[0] = float(np.clip(a_c[0], 0.5, 5.0))
    a_c[1] = float(np.clip(a_c[1], 0.1, 3.5))
    return a_d, a_c


@dataclass
class _Timing:
    call_times: List[float]
    call_count: int = 0


def run_eval(config_path, checkpoint, output_csv, seeds, deterministic=True):
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    cfg = dict(cfg)
    cfg['env'] = dict(cfg.get('env', {}))
    cfg['env']['map_pool_size'] = 0
    cfg['env']['use_disk_map_bank'] = False
    cfg['env']['follow_human_traj_motion'] = True
    cfg['env']['enforce_intention_constraint_on_first_segment'] = True
    device = torch.device('cpu')
    net = SharedControlNet(history_len=cfg['env']['H_h'], plan_len=cfg['env']['H_r']).to(device)
    state = torch.load(checkpoint, map_location=device)
    if isinstance(state, dict) and 'net' in state:
        net.load_state_dict(state['net'])
    else:
        net.load_state_dict(state)
    net.eval()

    original = shared_env_mod.replan_path
    timing = _Timing(call_times=[])

    def wrapped_replan(*args, **kwargs):
        t0 = time.perf_counter()
        out = original(*args, **kwargs)
        dt = (time.perf_counter() - t0) * 1000.0
        timing.call_times.append(float(dt))
        timing.call_count += 1
        return out

    shared_env_mod.replan_path = wrapped_replan

    rows = []
    for sd in seeds:
        _set_seed(int(sd))
        env = SharedEnv(cfg)
        state = env.reset()
        done = False
        steps = 0
        t_env0 = time.perf_counter()
        med_vals = []
        rew_vals = []
        trig = 0
        decisions = 0
        start_calls = timing.call_count
        start_idx = len(timing.call_times)

        while not done and steps < 4000:
            a_d, a_c = _policy_action(net, state[0], state[1], device, deterministic=deterministic)
            next_map, next_vec, reward, done, info = env.step(a_d, float(a_c[0]), float(a_c[1]))
            state = (next_map, next_vec)
            steps += 1
            rew_vals.append(float(reward))
            if info.get('decision_step', False):
                decisions += 1
                if int(info.get('triggered', 0)) == 1:
                    trig += 1
            med_vals.append(float(info.get('med', 0.0)))
        env_ms = (time.perf_counter() - t_env0) * 1000.0

        call_slice = timing.call_times[start_idx:]
        row = {
            'seed': int(sd),
            'frames': int(steps),
            'mean_reward': float(np.mean(rew_vals)) if rew_vals else 0.0,
            'mean_med': float(np.mean(med_vals)) if med_vals else 0.0,
            'trigger_rate': float(trig / max(decisions, 1)),
            'replan_calls': int(timing.call_count - start_calls),
            'replan_ms_mean': float(np.mean(call_slice)) if call_slice else 0.0,
            'replan_ms_p95': float(np.percentile(call_slice, 95)) if call_slice else 0.0,
            'env_ms_total': float(env_ms),
            'replan_ms_total': float(np.sum(call_slice)) if call_slice else 0.0,
            'replan_time_ratio': float((np.sum(call_slice) / max(env_ms, 1e-6))) if call_slice else 0.0,
        }
        rows.append(row)

    shared_env_mod.replan_path = original

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    keys = list(rows[0].keys()) if rows else []
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
        if rows:
            agg = {k: 0.0 for k in keys}
            agg['seed'] = 'ALL_MEAN'
            for k in keys:
                if k == 'seed':
                    continue
                agg[k] = float(np.mean([float(x[k]) for x in rows]))
            w.writerow(agg)

    print('saved', output_csv)
    if rows:
        print('mean_replan_ms', np.mean([r['replan_ms_mean'] for r in rows]))
        print('mean_replan_ratio', np.mean([r['replan_time_ratio'] for r in rows]))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=os.path.join(ROOT, 'config.yaml'))
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output-csv', required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=[20260410,20260411,20260412,20260413,20260414])
    ap.add_argument('--stochastic', action='store_true')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = ap.parse_args()
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Requested --device cuda but CUDA is not available.')
    # keep function signature unchanged for compatibility; select device via env var
    if args.device == 'cuda':
        os.environ['BENCH_REPLAN_DEVICE'] = 'cuda'
    else:
        os.environ['BENCH_REPLAN_DEVICE'] = 'cpu'
    run_eval(args.config, args.checkpoint, args.output_csv, args.seeds, deterministic=(not args.stochastic))
