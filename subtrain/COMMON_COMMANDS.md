# Subtrain 常用命令

## 1) 进入目录与环境
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda activate rl_shared
```

## 2) 纯代码备份到 runs（不含 checkpoint/diagnostics/data/logs）
```bash
cd /home/fin/rl_shared_control_final1
TS=$(date +%Y%m%d_%H%M%S)
DST="runs/subtrain_code_backup_${TS}"
mkdir -p "${DST}"
rsync -a subtrain/ "${DST}" \
  --exclude '.git/' \
  --exclude '__pycache__/' \
  --exclude 'env/' \
  --exclude 'data/' \
  --exclude 'diagnostics/' \
  --exclude 'logs/' \
  --exclude 'results/' \
  --exclude 'monitor/' \
  --exclude 'checkpoints/' \
  --exclude 'chackpoints/'
echo "${DST}"
```

## 3) 暂停主训练（root 工程）
```bash
cd /home/fin/rl_shared_control_final1
PIDS=$(pgrep -f "python.*train.py" || true)
if [ -n "$PIDS" ]; then
  echo "$PIDS" | xargs -r -n1 kill -STOP
  echo "paused: $PIDS"
else
  echo "no train.py process found"
fi
```

## 4) 自动流程：先建地图池再训练（推荐）
前台运行（直接看输出）：
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda run --no-capture-output -n rl_shared python -u scripts/auto_mapbank_train.py
```

后台运行（写 PID + log）：
```bash
cd /home/fin/rl_shared_control_final1/subtrain
bash scripts/start_auto_mapbank_train.sh
```

长期常驻后台（推荐，用 tmux，命令返回后也持续跑）：
```bash
tmux new-session -d -s subtrain_auto \
  "cd /home/fin/rl_shared_control_final1/subtrain && \
   conda run --no-capture-output -n rl_shared python -u scripts/auto_mapbank_train.py 2>&1 | tee -a monitor/auto_mapbank_train.log"
```

查看/进入/停止该会话：
```bash
tmux ls
tmux attach -t subtrain_auto
tmux kill-session -t subtrain_auto
```

## 5) 开关量（当前默认开启）
`subtrain/config.yaml`：
```yaml
train:
  rebuild_map_bank_before_train: true   # true: 先重建地图池再训练；false: 仅训练
  map_bank_clean_before_build: true     # true: 重建前清理旧 shard/metadata
  map_bank_workers: 16                  # 当前默认 16 workers
  map_bank_seed: auto                   # 默认每次构建随机 seed（不固定路径采样随机性）
```

如需复现实验对比再临时固定 seed，可手动改为整数（例如 `20260411`）。

## 6) 仅训练（不重建地图池）
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda run --no-capture-output -n rl_shared python -u train.py
```

## 7) 训练状态查看
```bash
cd /home/fin/rl_shared_control_final1/subtrain
tail -n 80 monitor/auto_mapbank_train.log
tail -n 20 logs/train_log.csv
ls data/map_bank_20k/shard_*.npz 2>/dev/null | wc -l
nvidia-smi
pgrep -fa "python.*train.py|auto_mapbank_train.py|build_map_bank.py"
```

## 8) 当前 checkpoint（手动指定）
```bash
/home/fin/rl_shared_control_final1/subtrain/chackpoints/model_step_12000000.pth
```

## 9) Rollout 出图（已验证）

批量 rollout（5 seed，含 report + csv + npz）：
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda run --no-capture-output -n rl_shared \
  python scripts/model_policy_rollout_batch.py \
  --checkpoint chackpoints/model_step_12000000.pth \
  --output-dir diagnostics/policy_rollout_batch_latest
```

重规划轨迹图（replan trace）：
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda run --no-capture-output -n rl_shared \
  python scripts/policy_replan_trace_plot.py \
  --checkpoint chackpoints/model_step_12000000.pth \
  --output-dir diagnostics/replan_trace_latest
```

奖励诊断图（reward diagnostic）：
```bash
cd /home/fin/rl_shared_control_final1/subtrain
conda run --no-capture-output -n rl_shared \
  python scripts/policy_reward_diagnostic_plot.py \
  --checkpoint chackpoints/model_step_12000000.pth \
  --output-dir diagnostics/reward_diagnostic_latest
```

## 10) 评估模式切换与最大步数
三个出图脚本默认都是 stochastic；可显式切 deterministic：
```bash
--deterministic
```

不传 `--max-frames` 时，脚本会使用训练一致的回合最大步数；也可手动覆盖：
```bash
--max-frames 220
```

## 11) Via 吸附档位 Sweep（同障碍物 5 张 pipeline）
```bash
cd /home/fin/rl_shared_control_final1/subtrain
TS=$(date +%Y%m%d_%H%M%S)
conda run --no-capture-output -n rl_shared \
  python scripts/pipeline_via_level_sweep.py \
  --output-dir diagnostics/pipeline_via_level_sweep_${TS} \
  --map-seed 20260411 \
  --levels 1 2 3 4 5
```

配置开关（训练/建图默认档位）：
```yaml
env:
  human_via_attraction_level: 5   # 1最强 -> 5最弱（当前基线）
```
