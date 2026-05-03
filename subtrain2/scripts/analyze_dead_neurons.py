#!/usr/bin/env python3
"""
Analyze dead ReLU neurons on the latest subtrain2 checkpoints and visualize:
1) dead/alive neuron positions (color coded)
2) full model structure (shared CNN + policy/value branches + heads)

Outputs are written under subtrain2/diagnostics/dead_neuron_report by default.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle


THIS_FILE = Path(__file__).resolve()
SCRIPTS_DIR = THIS_FILE.parent
SUBTRAIN2_DIR = SCRIPTS_DIR.parent

if os.getcwd() != str(SUBTRAIN2_DIR):
    os.chdir(SUBTRAIN2_DIR)
if str(SUBTRAIN2_DIR) not in sys.path:
    sys.path.insert(0, str(SUBTRAIN2_DIR))

from env.shared_env import SharedEnv  # noqa: E402
from model.network import SharedControlNet  # noqa: E402


RELU_LAYER_ORDER: List[Tuple[str, str]] = [
    ("cnn.1", "CNN ReLU1 (16ch)"),
    ("cnn.3", "CNN ReLU2 (32ch)"),
    ("policy_encoder.1", "Policy ReLU1 (512)"),
    ("policy_encoder.3", "Policy ReLU2 (256)"),
    ("policy_encoder.5", "Policy ReLU3 (128)"),
    ("value_encoder.1", "Value ReLU1 (512)"),
    ("value_encoder.3", "Value ReLU2 (256)"),
    ("value_encoder.5", "Value ReLU3 (128)"),
    ("actor_discrete.1", "Actor-D ReLU (64)"),
    ("actor_continuous_mu.1", "Actor-C ReLU (64)"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze dead neurons for latest checkpoints.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(SUBTRAIN2_DIR / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default=str(SUBTRAIN2_DIR / "checkpoints"),
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Analyze latest K checkpoints (by step).",
    )
    parser.add_argument(
        "--analyze-all-range",
        action="store_true",
        help="Analyze all checkpoints in [min_step, max_step] instead of top-k.",
    )
    parser.add_argument(
        "--min-step",
        type=int,
        default=0,
        help="Minimum checkpoint step (inclusive).",
    )
    parser.add_argument(
        "--max-step",
        type=int,
        default=20_000_000,
        help="Maximum checkpoint step (inclusive).",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        default="mtime",
        choices=["mtime", "step"],
        help="How to define 'latest' checkpoints: by file modified time or by step number.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=2048,
        help="Number of probe states used to detect dead neurons.",
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=64,
        help="Max random rollout steps per episode while collecting probe states.",
    )
    parser.add_argument(
        "--action1-prob",
        type=float,
        default=0.15,
        help="Probability of sampling action_d=1 while probing states.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Forward batch size for activation collection.",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=0.0,
        help="Activation threshold; <= eps counts as inactive.",
    )
    parser.add_argument(
        "--severe-streak",
        type=int,
        default=3,
        help="Dead streak length threshold for severe dead.",
    )
    parser.add_argument(
        "--long-streak",
        type=int,
        default=6,
        help="Dead streak length threshold for long-term dead.",
    )
    parser.add_argument(
        "--severe-ratio",
        type=float,
        default=0.40,
        help="Historical dead ratio threshold for severe dead.",
    )
    parser.add_argument(
        "--long-ratio",
        type=float,
        default=0.75,
        help="Historical dead ratio threshold for long-term dead.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for probe state sampling.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(SUBTRAIN2_DIR / "diagnostics" / "dead_neuron_report"),
        help="Output directory for reports and figures.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _find_checkpoints_raw(checkpoint_dir: str) -> List[Tuple[int, Path, float]]:
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    patt = re.compile(r"model_step_(\d+)\.pth$")
    parsed: List[Tuple[int, Path, float]] = []
    for p in ckpt_dir.glob("model_step_*.pth"):
        m = patt.search(p.name)
        if not m:
            continue
        parsed.append((int(m.group(1)), p, float(p.stat().st_mtime)))
    if not parsed:
        raise RuntimeError(f"No checkpoint files found in {ckpt_dir}")
    # Deduplicate by step: keep the newest file by mtime for each step.
    step_to_best: Dict[int, Tuple[Path, float]] = {}
    for step, p, mtime in parsed:
        best = step_to_best.get(step, None)
        if (best is None) or (mtime >= best[1]):
            step_to_best[step] = (p, mtime)
    deduped = [(s, pm[0], pm[1]) for s, pm in step_to_best.items()]
    return deduped


def find_latest_checkpoints(
    checkpoint_dir: str,
    top_k: int,
    sort_by: str,
    analyze_all_range: bool,
    min_step: int,
    max_step: int,
) -> List[Tuple[int, Path]]:
    parsed = _find_checkpoints_raw(checkpoint_dir)
    parsed = [x for x in parsed if int(min_step) <= x[0] <= int(max_step)]
    if not parsed:
        raise RuntimeError(f"No checkpoint files in step range [{min_step}, {max_step}].")
    if analyze_all_range:
        parsed.sort(key=lambda x: x[0])
        return [(step, p) for step, p, _mtime in parsed]
    if sort_by == "mtime":
        parsed.sort(key=lambda x: (x[2], x[0]), reverse=True)
    else:
        parsed.sort(key=lambda x: (x[0], x[2]), reverse=True)
    return [(step, p) for step, p, _mtime in parsed[: max(1, int(top_k))]]


def build_network_from_cfg(cfg: dict, device: torch.device) -> SharedControlNet:
    train_cfg = cfg["train"]
    env_cfg = cfg["env"]
    net = SharedControlNet(
        history_len=int(env_cfg["H_h"]),
        plan_len=int(env_cfg["H_r"]),
        ppo_param_init=bool(train_cfg.get("ppo_param_init", True)),
        actor_head_scale=float(train_cfg.get("actor_head_scale", 0.01)),
        critic_head_scale=float(train_cfg.get("critic_head_scale", 1.0)),
        init_logstd=float(train_cfg.get("init_logstd", -1.0)),
        logstd_min=float(train_cfg.get("logstd_min", -3.0)),
        logstd_max=float(train_cfg.get("logstd_max", 0.2)),
    ).to(device)
    net.eval()
    return net


def load_checkpoint_into_net(net: nn.Module, ckpt_path: Path, device: torch.device) -> None:
    payload = torch.load(str(ckpt_path), map_location=device)
    state_dict = payload["net"] if isinstance(payload, dict) and ("net" in payload) else payload
    missing, unexpected = net.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        print(
            f"⚠️ checkpoint={ckpt_path.name} missing={len(missing)} unexpected={len(unexpected)} "
            "(loaded with strict=False)"
        )


def collect_probe_states(
    cfg: dict,
    num_states: int,
    max_steps_per_episode: int,
    action1_prob: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = SharedEnv(cfg)
    maps: List[np.ndarray] = []
    vecs: List[np.ndarray] = []

    done = True
    episode_step = 0
    while len(maps) < num_states:
        if done or (episode_step >= max_steps_per_episode):
            s_map, s_vec = env.reset()
            done = False
            episode_step = 0
            maps.append(np.asarray(s_map, dtype=np.float32))
            vecs.append(np.asarray(s_vec, dtype=np.float32))
            if len(maps) >= num_states:
                break

        action_d = 1 if (np.random.rand() < action1_prob) else 0
        h = float(np.random.uniform(0.5, 5.0))
        r = float(np.random.uniform(0.1, 3.5))
        s_map, s_vec, _, done, _ = env.step(
            action_d,
            h,
            r,
            return_state=True,
            compute_full_info=False,
        )
        episode_step += 1

        if s_map is None or s_vec is None:
            continue
        maps.append(np.asarray(s_map, dtype=np.float32))
        vecs.append(np.asarray(s_vec, dtype=np.float32))

    maps_np = np.stack(maps[:num_states], axis=0)
    vecs_np = np.stack(vecs[:num_states], axis=0)
    return maps_np, vecs_np


class ReLUActivationCollector:
    def __init__(self, net: nn.Module, eps: float = 0.0):
        self.net = net
        self.eps = float(eps)
        self.alive: Dict[str, np.ndarray] = {}
        self.handles = []
        self._register()

    def _register(self) -> None:
        for name, module in self.net.named_modules():
            if isinstance(module, nn.ReLU):
                self.handles.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, layer_name: str):
        def hook(_module, _inp, out):
            x = out.detach()
            if x.dim() == 2:
                batch_alive = (x > self.eps).any(dim=0)
            elif x.dim() >= 3:
                reduce_dims = (0,) + tuple(range(2, x.dim()))
                batch_alive = (x > self.eps).any(dim=reduce_dims)
            else:
                flat = x.reshape(-1)
                batch_alive = flat > self.eps
            batch_alive_np = batch_alive.to(torch.bool).cpu().numpy()
            prev = self.alive.get(layer_name, None)
            self.alive[layer_name] = batch_alive_np if prev is None else np.logical_or(prev, batch_alive_np)

        return hook

    def clear(self) -> None:
        self.alive.clear()

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def analyze_checkpoint(
    net: nn.Module,
    maps_np: np.ndarray,
    vecs_np: np.ndarray,
    batch_size: int,
    eps: float,
    device: torch.device,
) -> Dict[str, dict]:
    collector = ReLUActivationCollector(net, eps=eps)
    with torch.no_grad():
        n = maps_np.shape[0]
        for i in range(0, n, batch_size):
            m = torch.from_numpy(maps_np[i : i + batch_size]).to(device=device, dtype=torch.float32)
            v = torch.from_numpy(vecs_np[i : i + batch_size]).to(device=device, dtype=torch.float32)
            _ = net(m, v)

    layer_stats: Dict[str, dict] = {}
    for module_name, layer_label in RELU_LAYER_ORDER:
        alive = collector.alive.get(module_name, None)
        if alive is None:
            layer_stats[module_name] = {
                "label": layer_label,
                "alive_mask": None,
                "n_total": 0,
                "n_alive": 0,
                "n_dead": 0,
                "dead_ratio": 0.0,
            }
            continue
        n_total = int(alive.size)
        n_alive = int(alive.sum())
        n_dead = n_total - n_alive
        layer_stats[module_name] = {
            "label": layer_label,
            "alive_mask": alive.astype(bool),
            "n_total": n_total,
            "n_alive": n_alive,
            "n_dead": n_dead,
            "dead_ratio": (float(n_dead) / float(n_total)) if n_total > 0 else 0.0,
        }

    collector.close()
    return layer_stats


CAT_MILD = 0
CAT_SEVERE = 1
CAT_LONG = 2
CAT_ALIVE = 3
CAT_UNUSED = 4


def classify_dead_masks_over_time(
    records_by_step: List[dict],
    severe_streak: int,
    long_streak: int,
    severe_ratio: float,
    long_ratio: float,
) -> None:
    """
    Mutates records_by_step in-place by adding `category_mask` and category counts
    for each layer at each checkpoint.
    """
    if len(records_by_step) <= 0:
        return
    severe_streak = max(1, int(severe_streak))
    long_streak = max(severe_streak, int(long_streak))
    severe_ratio = float(np.clip(severe_ratio, 0.0, 1.0))
    long_ratio = float(np.clip(long_ratio, severe_ratio, 1.0))

    # layer -> [T, N] dead mask (bool)
    per_layer_dead: Dict[str, np.ndarray] = {}
    for module_name, _label in RELU_LAYER_ORDER:
        dead_seq = []
        for rec in records_by_step:
            s = rec["layer_stats"][module_name]
            alive = s["alive_mask"]
            if alive is None:
                dead_seq.append(np.zeros((0,), dtype=bool))
            else:
                dead_seq.append(~alive.astype(bool))
        if len(dead_seq) == 0:
            continue
        # If layer absent, keep empty.
        if dead_seq[0].size == 0:
            per_layer_dead[module_name] = np.zeros((len(dead_seq), 0), dtype=bool)
        else:
            per_layer_dead[module_name] = np.stack(dead_seq, axis=0)

    for module_name, _label in RELU_LAYER_ORDER:
        dead_hist = per_layer_dead[module_name]  # [T, N]
        t_len = int(dead_hist.shape[0])
        n_units = int(dead_hist.shape[1])
        cat_hist = np.full((t_len, n_units), CAT_ALIVE, dtype=np.int8)

        if n_units > 0:
            for j in range(n_units):
                streak = 0
                dead_count = 0
                for t in range(t_len):
                    if bool(dead_hist[t, j]):
                        streak += 1
                        dead_count += 1
                        ratio = float(dead_count) / float(t + 1)
                        if (streak >= long_streak) and (ratio >= long_ratio):
                            cat_hist[t, j] = CAT_LONG
                        elif (streak >= severe_streak) or (ratio >= severe_ratio):
                            cat_hist[t, j] = CAT_SEVERE
                        else:
                            cat_hist[t, j] = CAT_MILD
                    else:
                        streak = 0
                        cat_hist[t, j] = CAT_ALIVE

        for t, rec in enumerate(records_by_step):
            ls = rec["layer_stats"][module_name]
            if n_units == 0:
                ls["category_mask"] = None
                ls["n_mild_dead"] = 0
                ls["n_severe_dead"] = 0
                ls["n_long_dead"] = 0
                ls["n_dead_total"] = 0
            else:
                cm = cat_hist[t].copy()
                ls["category_mask"] = cm
                ls["n_mild_dead"] = int(np.sum(cm == CAT_MILD))
                ls["n_severe_dead"] = int(np.sum(cm == CAT_SEVERE))
                ls["n_long_dead"] = int(np.sum(cm == CAT_LONG))
                ls["n_dead_total"] = int(ls["n_mild_dead"] + ls["n_severe_dead"] + ls["n_long_dead"])


def _draw_grid_layer(ax, x: float, y: float, layer_name: str, stats: dict) -> None:
    category_mask = stats.get("category_mask", None)
    if category_mask is None:
        w, h = 1.45, 0.8
        ax.add_patch(
            Rectangle((x - w / 2, y - h / 2), w, h, facecolor="#f3f4f6", edgecolor="#6b7280", linewidth=1.0)
        )
        ax.text(x, y, f"{stats['label']}\n(no data)", ha="center", va="center", fontsize=8)
        return

    n = int(stats.get("n_total", 0))
    cols = min(32, max(4, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(float(n) / float(cols)))
    grid = np.full((rows, cols), CAT_UNUSED, dtype=np.int8)
    flat = np.asarray(category_mask, dtype=np.int8)
    grid.reshape(-1)[:n] = flat

    w = 1.5
    h = max(0.85, rows * 0.085)
    extent = [x - w / 2, x + w / 2, y - h / 2, y + h / 2]
    # mild/severe/long/alive/unused
    cmap = ListedColormap(["#ffd166", "#fb8500", "#d62728", "#2ca02c", "#d9d9d9"])

    ax.imshow(grid, cmap=cmap, extent=extent, origin="lower", aspect="auto", vmin=0, vmax=4, zorder=3)
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, edgecolor="#374151", linewidth=1.0, zorder=4))

    dead = int(stats.get("n_dead_total", stats.get("n_dead", 0)))
    total = int(stats["n_total"])
    ratio = 100.0 * float(stats["dead_ratio"])
    n_mild = int(stats.get("n_mild_dead", 0))
    n_severe = int(stats.get("n_severe_dead", 0))
    n_long = int(stats.get("n_long_dead", 0))
    ax.text(
        x,
        y + h / 2 + 0.08,
        f"{stats['label']}\nDead {dead}/{total} ({ratio:.1f}%) [M/S/L={n_mild}/{n_severe}/{n_long}]",
        ha="center",
        va="bottom",
        fontsize=8,
        color="#111827",
    )
    ax.text(x, y - h / 2 - 0.08, layer_name, ha="center", va="top", fontsize=7, color="#6b7280")


def _draw_box_node(ax, x: float, y: float, label: str, width: float = 1.6, height: float = 0.9) -> None:
    ax.add_patch(
        Rectangle((x - width / 2, y - height / 2), width, height, facecolor="#eef2ff", edgecolor="#4b5563")
    )
    ax.text(x, y, label, ha="center", va="center", fontsize=8, color="#111827")


def _draw_arrow(ax, p1: Tuple[float, float], p2: Tuple[float, float], rad: float = 0.0) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p1,
            p2,
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.2,
            color="#6b7280",
            connectionstyle=f"arc3,rad={rad}",
            zorder=2,
        )
    )


def draw_structure_figure(step: int, layer_stats: Dict[str, dict], out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(22, 11), dpi=180)
    ax.set_axis_off()
    ax.set_xlim(-1.5, 19.5)
    ax.set_ylim(-5.2, 5.2)

    # Shared trunk.
    _draw_box_node(ax, 0.0, 0.0, "Input\nMap + Vec")
    _draw_grid_layer(ax, 2.2, 0.0, "cnn.1", layer_stats["cnn.1"])
    _draw_grid_layer(ax, 4.2, 0.0, "cnn.3", layer_stats["cnn.3"])
    _draw_box_node(ax, 6.2, 0.0, "AdaptivePool\nFlatten + Concat")

    # Policy branch.
    _draw_grid_layer(ax, 8.8, 2.0, "policy_encoder.1", layer_stats["policy_encoder.1"])
    _draw_grid_layer(ax, 10.8, 2.0, "policy_encoder.3", layer_stats["policy_encoder.3"])
    _draw_grid_layer(ax, 12.8, 2.0, "policy_encoder.5", layer_stats["policy_encoder.5"])
    _draw_grid_layer(ax, 14.8, 3.2, "actor_discrete.1", layer_stats["actor_discrete.1"])
    _draw_box_node(ax, 16.8, 3.2, "Discrete Head\n(2 logits)")
    _draw_grid_layer(ax, 14.8, 0.8, "actor_continuous_mu.1", layer_stats["actor_continuous_mu.1"])
    _draw_box_node(ax, 16.8, 0.8, "Continuous μ Head\n(2 dims)")

    # Value branch.
    _draw_grid_layer(ax, 8.8, -2.0, "value_encoder.1", layer_stats["value_encoder.1"])
    _draw_grid_layer(ax, 10.8, -2.0, "value_encoder.3", layer_stats["value_encoder.3"])
    _draw_grid_layer(ax, 12.8, -2.0, "value_encoder.5", layer_stats["value_encoder.5"])
    _draw_box_node(ax, 14.8, -2.0, "Critic Head\n(1 value)")

    # Edges.
    _draw_arrow(ax, (0.8, 0.0), (1.5, 0.0))
    _draw_arrow(ax, (2.9, 0.0), (3.5, 0.0))
    _draw_arrow(ax, (4.9, 0.0), (5.4, 0.0))
    _draw_arrow(ax, (6.9, 0.0), (8.0, 2.0), rad=0.05)
    _draw_arrow(ax, (6.9, 0.0), (8.0, -2.0), rad=-0.05)

    _draw_arrow(ax, (9.5, 2.0), (10.1, 2.0))
    _draw_arrow(ax, (11.5, 2.0), (12.1, 2.0))
    _draw_arrow(ax, (13.5, 2.0), (14.1, 3.2), rad=0.06)
    _draw_arrow(ax, (13.5, 2.0), (14.1, 0.8), rad=-0.06)
    _draw_arrow(ax, (15.5, 3.2), (16.0, 3.2))
    _draw_arrow(ax, (15.5, 0.8), (16.0, 0.8))

    _draw_arrow(ax, (9.5, -2.0), (10.1, -2.0))
    _draw_arrow(ax, (11.5, -2.0), (12.1, -2.0))
    _draw_arrow(ax, (13.5, -2.0), (14.0, -2.0))

    total_units = sum(int(v.get("n_total", 0)) for v in layer_stats.values())
    total_mild = sum(int(v.get("n_mild_dead", 0)) for v in layer_stats.values())
    total_severe = sum(int(v.get("n_severe_dead", 0)) for v in layer_stats.values())
    total_long = sum(int(v.get("n_long_dead", 0)) for v in layer_stats.values())
    total_dead = int(total_mild + total_severe + total_long)
    dead_ratio = 100.0 * (float(total_dead) / float(total_units)) if total_units > 0 else 0.0
    ax.set_title(
        f"Dead Neuron Map + Model Structure | checkpoint step={step}\n"
        f"Total dead ReLU neurons: {total_dead}/{total_units} ({dead_ratio:.2f}%)"
        f" | Mild/Severe/Long-term: {total_mild}/{total_severe}/{total_long}",
        fontsize=13,
    )

    legend_items = [
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#2ca02c", label="Alive"),
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#ffd166", label="Mild dead"),
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#fb8500", label="Severe dead"),
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#d62728", label="Long-term dead"),
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#d9d9d9", label="Unused grid"),
        Line2D([0], [0], marker="s", markersize=10, linestyle="", markerfacecolor="#eef2ff", label="Non-ReLU node"),
    ]
    ax.legend(handles=legend_items, loc="lower right", frameon=True, fontsize=9)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def draw_trend_figure(rows: List[dict], out_png: Path) -> None:
    if len(rows) <= 1:
        return
    rows_sorted = sorted(rows, key=lambda x: int(x["step"]))
    steps = [int(r["step"]) for r in rows_sorted]
    total_ratio = [float(r["dead_ratio"]) for r in rows_sorted]
    mild_ratio = [float(r["mild_dead_ratio"]) for r in rows_sorted]
    severe_ratio = [float(r["severe_dead_ratio"]) for r in rows_sorted]
    long_ratio = [float(r["long_dead_ratio"]) for r in rows_sorted]

    fig, ax = plt.subplots(figsize=(10, 5), dpi=180)
    ax.plot(steps, total_ratio, marker="o", linewidth=2.0, label="total dead", color="#111827")
    ax.plot(steps, mild_ratio, marker="o", linewidth=1.6, label="mild dead", color="#ffd166")
    ax.plot(steps, severe_ratio, marker="o", linewidth=1.6, label="severe dead", color="#fb8500")
    ax.plot(steps, long_ratio, marker="o", linewidth=1.6, label="long-term dead", color="#d62728")
    ax.set_xlabel("Checkpoint Step")
    ax.set_ylabel("Dead Ratio")
    ax.set_title("Dead-Neuron Ratio Trend")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    cfg = load_config(args.config)
    latest = find_latest_checkpoints(
        checkpoint_dir=args.checkpoints_dir,
        top_k=args.top_k,
        sort_by=args.sort_by,
        analyze_all_range=bool(args.analyze_all_range),
        min_step=int(args.min_step),
        max_step=int(args.max_step),
    )

    print(f"📦 analyze checkpoints: {[p.name for _, p in latest]}")
    print(f"🧪 collecting probe states: samples={args.samples}, seed={args.seed}")
    maps_np, vecs_np = collect_probe_states(
        cfg=cfg,
        num_states=int(args.samples),
        max_steps_per_episode=int(args.max_steps_per_episode),
        action1_prob=float(args.action1_prob),
        seed=int(args.seed),
    )
    print(f"✅ probe states ready: maps={maps_np.shape}, vecs={vecs_np.shape}")
    print(
        "🧭 classification thresholds | "
        f"severe_streak>={int(args.severe_streak)}, long_streak>={int(args.long_streak)}, "
        f"severe_ratio>={float(args.severe_ratio):.2f}, long_ratio>={float(args.long_ratio):.2f}"
    )

    records: List[dict] = []
    for step, ckpt_path in latest:
        print(f"\n🔍 analyzing checkpoint: {ckpt_path.name}")
        net = build_network_from_cfg(cfg, device=device)
        load_checkpoint_into_net(net, ckpt_path, device=device)

        layer_stats = analyze_checkpoint(
            net=net,
            maps_np=maps_np,
            vecs_np=vecs_np,
            batch_size=int(args.batch_size),
            eps=float(args.eps),
            device=device,
        )
        records.append(
            {
                "step": int(step),
                "checkpoint": str(ckpt_path),
                "checkpoint_name": ckpt_path.name,
                "layer_stats": layer_stats,
            }
        )

    # Always classify and trend by ascending step order.
    records = sorted(records, key=lambda x: int(x["step"]))
    classify_dead_masks_over_time(
        records_by_step=records,
        severe_streak=int(args.severe_streak),
        long_streak=int(args.long_streak),
        severe_ratio=float(args.severe_ratio),
        long_ratio=float(args.long_ratio),
    )

    summary_rows: List[dict] = []
    for rec in records:
        step = int(rec["step"])
        ckpt_path = Path(rec["checkpoint"])
        layer_stats = rec["layer_stats"]

        total_units = sum(int(layer_stats[k]["n_total"]) for k, _ in RELU_LAYER_ORDER)
        total_mild = sum(int(layer_stats[k].get("n_mild_dead", 0)) for k, _ in RELU_LAYER_ORDER)
        total_severe = sum(int(layer_stats[k].get("n_severe_dead", 0)) for k, _ in RELU_LAYER_ORDER)
        total_long = sum(int(layer_stats[k].get("n_long_dead", 0)) for k, _ in RELU_LAYER_ORDER)
        total_dead = int(total_mild + total_severe + total_long)
        total_alive = int(max(0, total_units - total_dead))
        dead_ratio = (float(total_dead) / float(total_units)) if total_units > 0 else 0.0
        mild_ratio = (float(total_mild) / float(total_units)) if total_units > 0 else 0.0
        severe_ratio = (float(total_severe) / float(total_units)) if total_units > 0 else 0.0
        long_ratio = (float(total_long) / float(total_units)) if total_units > 0 else 0.0
        alive_ratio = (float(total_alive) / float(total_units)) if total_units > 0 else 0.0

        fig_path = out_dir / f"dead_neurons_structure_step_{step}.png"
        draw_structure_figure(step=step, layer_stats=layer_stats, out_png=fig_path)

        detail_json_path = out_dir / f"dead_neurons_detail_step_{step}.json"
        detail_payload = {
            "checkpoint": str(ckpt_path),
            "step": int(step),
            "total_relu_units": int(total_units),
            "total_alive_units": int(total_alive),
            "total_dead_units": int(total_dead),
            "mild_dead_units": int(total_mild),
            "severe_dead_units": int(total_severe),
            "long_dead_units": int(total_long),
            "dead_ratio": float(dead_ratio),
            "alive_ratio": float(alive_ratio),
            "mild_dead_ratio": float(mild_ratio),
            "severe_dead_ratio": float(severe_ratio),
            "long_dead_ratio": float(long_ratio),
            "classification": {
                "severe_streak": int(args.severe_streak),
                "long_streak": int(args.long_streak),
                "severe_ratio": float(args.severe_ratio),
                "long_ratio": float(args.long_ratio),
            },
            "layers": {},
        }
        for module_name, _label in RELU_LAYER_ORDER:
            s = layer_stats[module_name]
            cm = s.get("category_mask", None)
            mild_idx: List[int] = []
            severe_idx: List[int] = []
            long_idx: List[int] = []
            dead_idx: List[int] = []
            if cm is not None:
                cm_arr = np.asarray(cm, dtype=np.int8)
                mild_idx = np.where(cm_arr == CAT_MILD)[0].astype(int).tolist()
                severe_idx = np.where(cm_arr == CAT_SEVERE)[0].astype(int).tolist()
                long_idx = np.where(cm_arr == CAT_LONG)[0].astype(int).tolist()
                dead_idx = np.where(np.isin(cm_arr, [CAT_MILD, CAT_SEVERE, CAT_LONG]))[0].astype(int).tolist()
            detail_payload["layers"][module_name] = {
                "label": s["label"],
                "n_total": int(s["n_total"]),
                "n_alive": int(s["n_alive"]),
                "n_dead": int(s.get("n_dead_total", s["n_dead"])),
                "n_mild_dead": int(s.get("n_mild_dead", 0)),
                "n_severe_dead": int(s.get("n_severe_dead", 0)),
                "n_long_dead": int(s.get("n_long_dead", 0)),
                "dead_ratio": float(s["dead_ratio"]),
                "dead_indices": dead_idx,
                "mild_dead_indices": mild_idx,
                "severe_dead_indices": severe_idx,
                "long_dead_indices": long_idx,
            }
        with open(detail_json_path, "w", encoding="utf-8") as f:
            json.dump(detail_payload, f, ensure_ascii=False, indent=2)

        row = {
            "step": int(step),
            "checkpoint": str(ckpt_path),
            "total_relu_units": int(total_units),
            "total_alive_units": int(total_alive),
            "total_dead_units": int(total_dead),
            "mild_dead_units": int(total_mild),
            "severe_dead_units": int(total_severe),
            "long_dead_units": int(total_long),
            "dead_ratio": float(dead_ratio),
            "alive_ratio": float(alive_ratio),
            "mild_dead_ratio": float(mild_ratio),
            "severe_dead_ratio": float(severe_ratio),
            "long_dead_ratio": float(long_ratio),
            "figure_path": str(fig_path),
            "detail_json": str(detail_json_path),
        }
        for module_name, _label in RELU_LAYER_ORDER:
            skey = module_name.replace(".", "_")
            row[f"{skey}_alive"] = int(layer_stats[module_name]["n_alive"])
            row[f"{skey}_mild_dead"] = int(layer_stats[module_name].get("n_mild_dead", 0))
            row[f"{skey}_severe_dead"] = int(layer_stats[module_name].get("n_severe_dead", 0))
            row[f"{skey}_long_dead"] = int(layer_stats[module_name].get("n_long_dead", 0))
            row[f"{skey}_dead"] = int(layer_stats[module_name].get("n_dead_total", layer_stats[module_name]["n_dead"]))
            row[f"{skey}_total"] = int(layer_stats[module_name]["n_total"])
            row[f"{skey}_dead_ratio"] = float(layer_stats[module_name]["dead_ratio"])
        summary_rows.append(row)

        print(
            f"   total dead: {total_dead}/{total_units} ({dead_ratio * 100:.2f}%) "
            f"[M/S/L={total_mild}/{total_severe}/{total_long}] | "
            f"figure: {fig_path.name}"
        )

    def _range_tag(v: int) -> str:
        if (v % 1_000_000) == 0:
            return f"{v // 1_000_000}m"
        return str(v)

    range_suffix = f"{_range_tag(int(args.min_step))}_{_range_tag(int(args.max_step))}"
    summary_csv = out_dir / "dead_neuron_summary.csv"
    trend_csv = out_dir / f"dead_neuron_trend_{range_suffix}.csv"
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        with open(trend_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    trend_png = out_dir / f"dead_neuron_dead_ratio_trend_{range_suffix}.png"
    draw_trend_figure(summary_rows, trend_png)

    print("\n=== Dead-neuron analysis done ===")
    print(f"summary_csv: {summary_csv}")
    print(f"trend_csv:   {trend_csv}")
    print(f"trend_png:   {trend_png}")
    for row in sorted(summary_rows, key=lambda x: int(x["step"]), reverse=True):
        print(
            f"step={row['step']}: dead={row['total_dead_units']}/{row['total_relu_units']} "
            f"({100.0 * float(row['dead_ratio']):.2f}%) "
            f"[M/S/L={row['mild_dead_units']}/{row['severe_dead_units']}/{row['long_dead_units']}]"
        )


if __name__ == "__main__":
    main()
