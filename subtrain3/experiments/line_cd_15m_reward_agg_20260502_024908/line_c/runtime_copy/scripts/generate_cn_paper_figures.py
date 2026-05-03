#!/usr/bin/env python3
import argparse
import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_rl_shared")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


ROOT = Path(__file__).resolve().parents[1]


def _pick_cjk_font():
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Heiti SC",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def _setup_plot_style(font_file: str = ""):
    local_font = ROOT / "assets" / "fonts" / "NotoSansCJK-Regular.ttc"
    if (not font_file) and local_font.exists():
        font_file = str(local_font)

    if font_file:
        fp = Path(font_file).expanduser().resolve()
        if fp.exists():
            fm.fontManager.addfont(str(fp))
            prop = fm.FontProperties(fname=str(fp))
            plt.rcParams["font.sans-serif"] = [prop.get_name(), "DejaVu Sans"]
        else:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    else:
        cjk = _pick_cjk_font()
        if cjk is not None:
            plt.rcParams["font.sans-serif"] = [cjk, "DejaVu Sans"]
        else:
            plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _run(cmd: List[str], cwd: Path):
    print("[命令]", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _run_env(cmd: List[str], cwd: Path, extra_env: Dict[str, str]):
    print("[命令]", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env.update(extra_env)
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def _copy_runtime_tree(src_run_dir: Path, dst_runtime: Path):
    dst_runtime.mkdir(parents=True, exist_ok=True)
    keep = [
        "env",
        "planner",
        "model",
        "utils",
        "scripts",
        "config.yaml",
        "train.py",
        "run.py",
        "evaluate.py",
        "ppo.py",
    ]
    for rel in keep:
        src = src_run_dir / rel
        dst = dst_runtime / rel
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def _patch_rollout_use_disk_bank(path: Path):
    text = path.read_text(encoding="utf-8")
    old = (
        '    cfg["env"]["map_pool_size"] = 0\n'
        '    cfg["env"]["use_disk_map_bank"] = False\n'
        '    cfg["env"]["follow_human_traj_motion"] = True\n'
    )
    new = (
        '    cfg["env"]["map_pool_size"] = 0\n'
        '    cfg["env"]["use_disk_map_bank"] = True\n'
        '    strict_bank = os.environ.get("STRICT_MAP_BANK_DIR", "").strip()\n'
        '    if strict_bank:\n'
        '        cfg["env"]["disk_map_bank_dir"] = strict_bank\n'
        '    cfg["env"]["map_pool_in_memory_total"] = int(os.environ.get("STRICT_MAP_INMEM_TOTAL", "250"))\n'
        '    cfg["env"]["follow_human_traj_motion"] = True\n'
    )
    if old not in text:
        raise RuntimeError("rollout脚本补丁锚点未找到")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def _patch_shared_env_seedwalk(path: Path):
    text = path.read_text(encoding="utf-8")
    old = (
        "        if self.disk_map_bank_balanced_worker_walk:\n"
        "            # Balanced ring walk: spread workers over different shard phases and\n"
        "            # advance by worker_count stride to reduce overlap per reload epoch.\n"
        "            self._disk_bank_start = int(self.worker_rank % n_shards)\n"
        "            self._disk_bank_stride = int(max(1, min(self.worker_count, n_shards)))\n"
        "        else:\n"
        "            # Legacy walk.\n"
        "            self._disk_bank_start = int(\n"
        "                (self.worker_rank * 104729 + self.grid_size + self.obstacle_count) % n_shards\n"
        "            )\n"
        "            self._disk_bank_stride = 1\n"
    )
    new = (
        "        strict_seed_walk = bool(int(os.environ.get(\"STRICT_MAP_SEED_WALK\", \"0\")))\n"
        "        if strict_seed_walk:\n"
        "            self._disk_bank_start = int(np.random.randint(0, n_shards))\n"
        "            self._disk_bank_stride = 1\n"
        "        elif self.disk_map_bank_balanced_worker_walk:\n"
        "            # Balanced ring walk: spread workers over different shard phases and\n"
        "            # advance by worker_count stride to reduce overlap per reload epoch.\n"
        "            self._disk_bank_start = int(self.worker_rank % n_shards)\n"
        "            self._disk_bank_stride = int(max(1, min(self.worker_count, n_shards)))\n"
        "        else:\n"
        "            # Legacy walk.\n"
        "            self._disk_bank_start = int(\n"
        "                (self.worker_rank * 104729 + self.grid_size + self.obstacle_count) % n_shards\n"
        "            )\n"
        "            self._disk_bank_stride = 1\n"
    )
    if old not in text:
        raise RuntimeError("shared_env补丁锚点未找到")
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")


def _rolling(series: pd.Series, win: int) -> np.ndarray:
    return series.rolling(win, min_periods=max(1, win // 4)).mean().to_numpy(dtype=np.float32)


def _paper_med_local(robot_path: np.ndarray, human_path: np.ndarray, robot_pos: np.ndarray, horizon: int) -> float:
    rp = np.asarray(robot_path, dtype=np.float32)
    hp = np.asarray(human_path, dtype=np.float32)
    pos = np.asarray(robot_pos, dtype=np.float32)
    if len(rp) == 0 or len(hp) == 0 or int(horizon) <= 0:
        return 0.0
    k_r = int(np.argmin(np.linalg.norm(rp - pos[None, :], axis=1)))
    k_h = int(np.argmin(np.linalg.norm(hp - pos[None, :], axis=1)))
    idx_r = np.clip(np.arange(k_r + 1, k_r + 1 + int(horizon)), 0, len(rp) - 1)
    idx_h = np.clip(np.arange(k_h + 1, k_h + 1 + int(horizon)), 0, len(hp) - 1)
    d = np.linalg.norm(rp[idx_r] - hp[idx_h], axis=1)
    d = np.clip(np.nan_to_num(d, nan=0.0, posinf=10.0, neginf=0.0), 0.0, 10.0)
    return float(np.mean(d))


def _find_latest_train_log(run_dir: Path) -> Path:
    log_dir = run_dir / "logs"
    preferred = ["train_20m_rebuild.csv", "train_log.csv"]
    for name in preferred:
        p = log_dir / name
        if p.exists():
            return p
    cands = sorted(log_dir.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"日志目录无 csv: {log_dir}")
    return cands[0]


def _plot_training_curves(df: pd.DataFrame, out_dir: Path, smooth_win: int):
    x_m = df["step"].to_numpy(dtype=np.float32) / 1e6

    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axs.flat

    ax1.plot(x_m, _rolling(df["reward"], smooth_win), lw=1.5, label="平均奖励")
    ax1.plot(x_m, _rolling(df["avg_reward_per_step"], smooth_win), lw=1.2, label="每步奖励")
    ax1.set_title("训练奖励收敛曲线")
    ax1.set_xlabel("训练步数（百万步）")
    ax1.set_ylabel("奖励值")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(x_m, _rolling(df["MED"], smooth_win), lw=1.5, label="MED")
    if "eMED_paper" in df.columns:
        ax2.plot(x_m, _rolling(df["eMED_paper"], smooth_win), lw=1.3, label="eMED")
    ax2.set_title("轨迹偏差指标收敛曲线")
    ax2.set_xlabel("训练步数（百万步）")
    ax2.set_ylabel("距离（m）")
    ax2.grid(alpha=0.25)
    ax2.legend()

    ax3.plot(x_m, _rolling(df["replan_ratio"], smooth_win), lw=1.5, label="重规划率")
    if "trigger_given_can" in df.columns:
        ax3.plot(x_m, _rolling(df["trigger_given_can"], smooth_win), lw=1.2, label="可重规划条件下触发率")
    ax3.set_title("重规划触发行为")
    ax3.set_xlabel("训练步数（百万步）")
    ax3.set_ylabel("比例")
    ax3.grid(alpha=0.25)
    ax3.legend()

    ax4.plot(x_m, _rolling(df["invalid_trigger_rate"], smooth_win), lw=1.4, label="无效触发率")
    if "term_goal_rate" in df.columns:
        ax4.plot(x_m, _rolling(df["term_goal_rate"], smooth_win), lw=1.2, label="到达终点率")
    if "term_invalid_rate" in df.columns:
        ax4.plot(x_m, _rolling(df["term_invalid_rate"], smooth_win), lw=1.2, label="终止无效率")
    ax4.set_title("终止与无效行为趋势")
    ax4.set_xlabel("训练步数（百万步）")
    ax4.set_ylabel("比例")
    ax4.grid(alpha=0.25)
    ax4.legend()

    fig.savefig(out_dir / "01_训练性能收敛曲线.png", dpi=220)
    plt.close(fig)


def _plot_stability_curves(df: pd.DataFrame, out_dir: Path, smooth_win: int):
    x_m = df["step"].to_numpy(dtype=np.float32) / 1e6
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axs.flat

    ax1.plot(x_m, _rolling(df["mu_h_mean"], smooth_win), lw=1.4, label="mu_h")
    ax1.plot(x_m, _rolling(df["mu_r_mean"], smooth_win), lw=1.4, label="mu_r")
    ax1.plot(x_m, _rolling(df["h_trig_mean"], smooth_win), lw=1.1, label="h_trig")
    ax1.plot(x_m, _rolling(df["r_trig_mean"], smooth_win), lw=1.1, label="r_trig")
    ax1.set_title("连续头均值参数趋势")
    ax1.set_xlabel("训练步数（百万步）")
    ax1.set_ylabel("参数值")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.plot(x_m, _rolling(df["std_h_mean"], smooth_win), lw=1.4, label="std_h")
    ax2.plot(x_m, _rolling(df["std_r_mean"], smooth_win), lw=1.4, label="std_r")
    if "angle_trig" in df.columns:
        ax2b = ax2.twinx()
        ax2b.plot(x_m, _rolling(df["angle_trig"], smooth_win), lw=1.2, color="tab:orange", label="触发角度")
        ax2b.set_ylabel("角度（°）")
        lines, labels = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2b.get_legend_handles_labels()
        ax2.legend(lines + lines2, labels + labels2, loc="best")
    else:
        ax2.legend()
    ax2.set_title("连续头方差与触发角度")
    ax2.set_xlabel("训练步数（百万步）")
    ax2.set_ylabel("标准差")
    ax2.grid(alpha=0.25)

    ax3.plot(x_m, _rolling(df["entropy_d"], smooth_win), lw=1.3, label="离散熵")
    ax3.plot(x_m, _rolling(df["entropy_c"], smooth_win), lw=1.3, label="连续熵")
    ax3.set_title("策略熵变化")
    ax3.set_xlabel("训练步数（百万步）")
    ax3.set_ylabel("熵值")
    ax3.grid(alpha=0.25)
    ax3.legend()

    ax4.plot(x_m, _rolling(df["approx_kl_d"], smooth_win), lw=1.3, label="KL_d")
    ax4.plot(x_m, _rolling(df["approx_kl_c"], smooth_win), lw=1.3, label="KL_c")
    if "update_early_stop" in df.columns:
        ax4b = ax4.twinx()
        ax4b.plot(x_m, _rolling(df["update_early_stop"], smooth_win), lw=1.1, color="tab:red", label="更新提前截断率")
        ax4b.set_ylabel("截断率")
        lines, labels = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4b.get_legend_handles_labels()
        ax4.legend(lines + lines2, labels + labels2, loc="best")
    else:
        ax4.legend()
    ax4.set_title("KL 与更新截断趋势")
    ax4.set_xlabel("训练步数（百万步）")
    ax4.set_ylabel("KL")
    ax4.grid(alpha=0.25)

    fig.savefig(out_dir / "02_策略稳定性与KL趋势.png", dpi=220)
    plt.close(fig)


def _plot_reward_decomposition(df: pd.DataFrame, out_dir: Path, smooth_win: int):
    x_m = df["step"].to_numpy(dtype=np.float32) / 1e6
    r_task = _rolling(df["r_task"], smooth_win)
    r_reg = _rolling(df["r_reg"], smooth_win)
    r_term = _rolling(df["r_term"], smooth_win)
    total = np.clip(np.abs(r_task) + np.abs(r_reg) + np.abs(r_term), 1e-6, None)
    frac_task = np.abs(r_task) / total
    frac_reg = np.abs(r_reg) / total
    frac_term = np.abs(r_term) / total

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax1, ax2 = axs
    ax1.plot(x_m, r_task, lw=1.3, label="r_task")
    ax1.plot(x_m, r_reg, lw=1.3, label="r_reg")
    ax1.plot(x_m, r_term, lw=1.3, label="r_terminal")
    if "r_replan_penalty" in df.columns:
        ax1.plot(x_m, _rolling(df["r_replan_penalty"], smooth_win), lw=1.2, label="r_replan_penalty")
    ax1.set_title("奖励分项原值曲线")
    ax1.set_xlabel("训练步数（百万步）")
    ax1.set_ylabel("奖励值")
    ax1.grid(alpha=0.25)
    ax1.legend()

    ax2.stackplot(
        x_m,
        frac_task,
        frac_reg,
        frac_term,
        labels=["|r_task|占比", "|r_reg|占比", "|r_terminal|占比"],
        alpha=0.8,
    )
    ax2.set_title("奖励分项贡献占比（绝对值）")
    ax2.set_xlabel("训练步数（百万步）")
    ax2.set_ylabel("比例")
    ax2.set_ylim(0, 1.0)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best")

    fig.savefig(out_dir / "03_奖励分解与占比曲线.png", dpi=220)
    plt.close(fig)


def _find_checkpoint(ckpt_dir: Path, step: int) -> Path:
    p = ckpt_dir / f"model_step_{step}.pth"
    if p.exists():
        return p
    cands = sorted(ckpt_dir.glob("model_step_*.pth"), key=lambda x: x.stat().st_mtime, reverse=True)
    if not cands:
        raise FileNotFoundError(f"未找到 checkpoint: {ckpt_dir}")
    return cands[0]


def _read_overall_stats(path: Path) -> Dict[str, float]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    out = {}
    for k, v in rows[0].items():
        try:
            out[k] = float(v)
        except Exception:
            continue
    return out


def _read_summary_by_seed(path: Path) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            vals = {}
            for k, v in r.items():
                try:
                    vals[k] = float(v)
                except Exception:
                    pass
            out[seed] = vals
    return out


def _calc_rollout_exec_emed_raw(rollout_dir: Path, horizon: int) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for npz_path in sorted(rollout_dir.glob("map_seed_*/arrays.npz")):
        seed = int(npz_path.parent.name.split("_")[-1])
        with np.load(npz_path, allow_pickle=False) as d:
            robot = np.asarray(d["robot_traj"], dtype=np.float32)
            human = np.asarray(d["human_traj"], dtype=np.float32)
        vals = [_paper_med_local(robot, human, robot[i], horizon) for i in range(len(robot))]
        out[seed] = float(np.mean(vals)) if vals else 0.0
    return out


def _plot_baseline_rollout_compare(
    baseline_seed: Dict[int, Dict[str, float]],
    rollout_seed: Dict[int, Dict[str, float]],
    rollout_exec_emed_raw: Dict[int, float],
    out_dir: Path,
):
    common = sorted(set(baseline_seed.keys()).intersection(rollout_seed.keys()))
    if not common:
        return
    b_emed = np.asarray([baseline_seed[s]["mean_emed_paper"] for s in common], dtype=np.float32)
    r_med = np.asarray([rollout_seed[s]["mean_med"] for s in common], dtype=np.float32)
    r_trig = np.asarray([rollout_seed[s]["trigger_rate"] for s in common], dtype=np.float32)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    ax1, ax2 = axs
    labels = ["基线 eMED", "模型 eMED"]
    vals = [float(np.mean(b_emed)), float(np.mean(r_med))]
    errs = [
        float(np.std(b_emed, ddof=1)) if len(b_emed) > 1 else 0.0,
        float(np.std(r_med, ddof=1)) if len(r_med) > 1 else 0.0,
    ]
    bars = ax1.bar(labels, vals, yerr=errs, capsize=5, color=["#4e79a7", "#f28e2b"])
    ax1.bar_label(bars, fmt="%.3f")
    ax1.set_title("基线与模型的轨迹误差对比")
    ax1.set_ylabel("距离（m）")
    ax1.grid(axis="y", alpha=0.25)

    labels2 = ["模型触发率", "基线触发率"]
    baseline_trigger = 1.0
    if any("replan_success_rate" in baseline_seed[s] for s in common):
        arr = np.asarray(
            [baseline_seed[s].get("replan_success_rate", baseline_trigger) for s in common], dtype=np.float32
        )
        baseline_trigger = float(np.mean(arr))
    vals2 = [float(np.mean(r_trig)), baseline_trigger]
    bars2 = ax2.bar(labels2, vals2, color=["#59a14f", "#e15759"])
    ax2.bar_label(bars2, fmt="%.3f")
    ax2.set_title("重规划触发率对比")
    ax2.set_ylabel("比例")
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis="y", alpha=0.25)
    fig.savefig(out_dir / "04_基线与模型核心指标对比.png", dpi=220)
    plt.close(fig)

    fig2, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    x = np.arange(len(common))
    ax.plot(x, b_emed, marker="o", lw=1.2, label="基线 eMED")
    ax.plot(x, r_med, marker="s", lw=1.2, label="模型 eMED")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in common], rotation=25)
    ax.set_title("同一组种子逐图误差对比")
    ax.set_xlabel("地图种子")
    ax.set_ylabel("距离（m）")
    ax.grid(alpha=0.25)
    ax.legend()
    fig2.savefig(out_dir / "05_逐图误差对比曲线.png", dpi=220)
    plt.close(fig2)


def _write_cn_summary(
    out_dir: Path,
    baseline_overall: Dict[str, float],
    rollout_seed: Dict[int, Dict[str, float]],
    rollout_exec_emed_raw: Dict[int, float],
    map_hash_match_rate: float,
):
    roll_vals = np.asarray([v["mean_med"] for v in rollout_seed.values()], dtype=np.float32) if rollout_seed else np.zeros((0,), dtype=np.float32)
    trig_vals = np.asarray([v["trigger_rate"] for v in rollout_seed.values()], dtype=np.float32) if rollout_seed else np.zeros((0,), dtype=np.float32)
    rows = [
        ["指标", "均值", "标准差", "说明"],
        [
            "基线 eMED",
            f"{baseline_overall.get('avg_emed_paper_over_seeds', np.nan):.6f}",
            f"{baseline_overall.get('std_emed_paper_over_seeds', np.nan):.6f}",
            "continual trigger baseline",
        ],
        [
            "模型 eMED",
            f"{float(np.mean(roll_vals)) if len(roll_vals)>0 else np.nan:.6f}",
            f"{float(np.std(roll_vals, ddof=1)) if len(roll_vals)>1 else 0.0:.6f}",
            "与基线同地图同种子统计",
        ],
        [
            "模型重规划触发率",
            f"{float(np.mean(trig_vals)) if len(trig_vals)>0 else np.nan:.6f}",
            f"{float(np.std(trig_vals, ddof=1)) if len(trig_vals)>1 else 0.0:.6f}",
            "rollout 统计",
        ],
        [
            "基线与模型地图一致率",
            f"{float(map_hash_match_rate):.6f}",
            "0.000000",
            "1.0 表示逐seed完全同图",
        ],
    ]
    out_csv = out_dir / "06_图表汇总指标.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def parse_args():
    default_run = ROOT / "experiments" / "subtrain3_20m_rebuild_official_20260427_050320" / "runtime_copy"
    default_out = ROOT / "diagnostics" / f"论文图表_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    p = argparse.ArgumentParser(description="生成中文论文图表（日志+checkpoint评估）")
    p.add_argument("--run-dir", type=str, default=str(default_run))
    p.add_argument("--output-dir", type=str, default=str(default_out))
    p.add_argument("--smooth-win", type=int, default=15)
    p.add_argument("--python-bin", type=str, default="/home/fin/miniconda3/envs/rl_shared/bin/python")
    p.add_argument("--checkpoint-step", type=int, default=20000000)
    p.add_argument("--horizon", type=int, default=100)
    p.add_argument("--seeds", nargs="+", type=int, default=[20260410, 20260411, 20260412, 20260413, 20260414])
    p.add_argument(
        "--map-bank-dir",
        type=str,
        default=str(ROOT / "data" / "map_bank_20k_backup_20260428_021930"),
        help="用于基线与rollout严格同池评估的地图池路径",
    )
    p.add_argument("--map-inmem-total", type=int, default=250)
    p.add_argument("--font-file", type=str, default="", help="可选：中文字体文件路径（ttf/ttc/otf）")
    p.add_argument("--skip-eval", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    _setup_plot_style(args.font_file)

    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "评估数据"
    eval_dir.mkdir(parents=True, exist_ok=True)

    log_path = _find_latest_train_log(run_dir)
    df = pd.read_csv(log_path)

    _plot_training_curves(df, out_dir, int(args.smooth_win))
    _plot_stability_curves(df, out_dir, int(args.smooth_win))
    _plot_reward_decomposition(df, out_dir, int(args.smooth_win))

    if args.skip_eval:
        print(f"[完成] 仅日志图已输出到: {out_dir}")
        return

    cfg = run_dir / "config.yaml"
    ckpt = _find_checkpoint(run_dir / "checkpoints", int(args.checkpoint_step))
    map_bank = Path(args.map_bank_dir).resolve()
    runtime_dir = eval_dir / "runtime_copy"
    baseline_dir = eval_dir / "基线"
    rollout_dir = eval_dir / "模型"

    _copy_runtime_tree(run_dir, runtime_dir)
    _patch_rollout_use_disk_bank(runtime_dir / "scripts" / "model_policy_rollout_batch.py")
    _patch_shared_env_seedwalk(runtime_dir / "env" / "shared_env.py")

    baseline_cmd = [
        args.python_bin,
        str(runtime_dir / "scripts" / "continual_trigger_baseline_med.py"),
        "--config",
        str(cfg),
        "--output-dir",
        str(baseline_dir),
        "--use-disk-map-bank",
        "--disk-map-bank-dir",
        str(map_bank),
        "--follow-human-traj-motion",
        "--no-intention-planner",
        "gvd_v5",
        "--seeds",
        *[str(s) for s in args.seeds],
    ]
    rollout_cmd = [
        args.python_bin,
        str(runtime_dir / "scripts" / "model_policy_rollout_batch.py"),
        "--checkpoint",
        str(ckpt),
        "--deterministic",
        "--output-dir",
        str(rollout_dir),
        "--seeds",
        *[str(s) for s in args.seeds],
    ]
    _run_env(
        baseline_cmd,
        cwd=runtime_dir,
        extra_env={"STRICT_MAP_SEED_WALK": "1"},
    )
    _run_env(
        rollout_cmd,
        cwd=runtime_dir,
        extra_env={
            "STRICT_MAP_BANK_DIR": str(map_bank),
            "STRICT_MAP_INMEM_TOTAL": str(int(args.map_inmem_total)),
            "STRICT_MAP_SEED_WALK": "1",
        },
    )

    baseline_overall = _read_overall_stats(baseline_dir / "overall_stats.csv")
    baseline_seed = _read_summary_by_seed(baseline_dir / "summary.csv")
    rollout_seed = _read_summary_by_seed(rollout_dir / "summary.csv")
    rollout_exec_emed_raw = _calc_rollout_exec_emed_raw(rollout_dir, int(args.horizon))
    common = sorted(set(baseline_seed.keys()).intersection(rollout_seed.keys()))
    match = []
    for s in common:
        b_npz = baseline_dir / f"map_seed_{s}" / "arrays.npz"
        r_npz = rollout_dir / f"map_seed_{s}" / "arrays.npz"
        if not (b_npz.exists() and r_npz.exists()):
            continue
        with np.load(b_npz, allow_pickle=False) as db, np.load(r_npz, allow_pickle=False) as dr:
            bm = np.asarray(db["map"], dtype=np.uint8)
            rm = np.asarray(dr["map"], dtype=np.uint8)
        match.append(int(bm.shape == rm.shape and np.array_equal(bm, rm)))
    map_hash_match_rate = float(np.mean(np.asarray(match, dtype=np.float32))) if len(match) > 0 else 0.0

    _plot_baseline_rollout_compare(baseline_seed, rollout_seed, rollout_exec_emed_raw, out_dir)
    _write_cn_summary(out_dir, baseline_overall, rollout_seed, rollout_exec_emed_raw, map_hash_match_rate)

    print(f"[完成] 图表输出目录: {out_dir}")
    print("图表文件:")
    for p in sorted(out_dir.glob("*.png")):
        print(f"  - {p.name}")
    print("汇总文件:")
    for p in sorted(out_dir.glob("*.csv")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
