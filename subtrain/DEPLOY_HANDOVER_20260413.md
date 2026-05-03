# 模型部署交接（2026-04-13）

## 1. 当前可用模型与数据
- 模型权重：
  - `chackpoints/model_step_12000000.pth`
- 当前地图池（已重建完成）：
  - `data/map_bank_20k/metadata.json`
  - 关键字段：`total_maps=20000`，`num_shards=20`，`seed=921864119`
- 当前核心配置：
  - `config.yaml`
  - `train.map_bank_seed: auto`（默认不固定路径采样随机性）
  - `train.map_bank_workers: 16`
  - `env.human_via_attraction_level: 1`

## 2. 本次效果检查图（可直接查看）
- 输出总目录：
  - `diagnostics/deploy_check_20260413_152001`
- 5 张 pipeline：
  - `diagnostics/deploy_check_20260413_152001/pipeline/map_seed_1101/paper_pipeline.png`
  - `diagnostics/deploy_check_20260413_152001/pipeline/map_seed_1102/paper_pipeline.png`
  - `diagnostics/deploy_check_20260413_152001/pipeline/map_seed_1103/paper_pipeline.png`
  - `diagnostics/deploy_check_20260413_152001/pipeline/map_seed_1104/paper_pipeline.png`
  - `diagnostics/deploy_check_20260413_152001/pipeline/map_seed_1105/paper_pipeline.png`
- 5 张 rollout：
  - `diagnostics/deploy_check_20260413_152001/rollout/map_seed_1101/report.png`
  - `diagnostics/deploy_check_20260413_152001/rollout/map_seed_1102/report.png`
  - `diagnostics/deploy_check_20260413_152001/rollout/map_seed_1103/report.png`
  - `diagnostics/deploy_check_20260413_152001/rollout/map_seed_1104/report.png`
  - `diagnostics/deploy_check_20260413_152001/rollout/map_seed_1105/report.png`

## 3. 本次基线统计（迁移后对齐参考）
- rollout summary：`diagnostics/deploy_check_20260413_152001/rollout/summary.csv`
  - `done=5/5`
  - `frames_mean=277.2`
  - `mean_reward_mean=1.0944`
  - `mean_med_mean=1.0767`
  - `trigger_rate_mean=0.0391`
- pipeline summary：`diagnostics/deploy_check_20260413_152001/pipeline/summary.csv`
  - `obstacle_count_mean=15.4`
  - `human_pts_mean=289.2`
  - `invalid_rate_mean=0.1715`

## 4. 新环境对齐清单（最重要）
以下项目建议逐条核对，避免“能跑但行为偏差”。

1. 代码与配置对齐
- 同步 `subtrain` 全代码。
- 使用当前 `config.yaml`，不要漏掉：
  - `env.human_via_attraction_level: 1`
  - `train.map_bank_seed: auto`
  - `train.map_bank_workers: 16`

2. 运行环境对齐
- Python: `3.10.x`
- PyTorch: `2.5.1+cu121`（当前记录）
- 如有 GPU，确认 `torch.cuda.is_available()` 为 `True`；本次出图是在 CPU 跑的，不影响功能验证。

3. 地图池对齐策略
- 若要直接复用当前训练分布：拷贝整个 `data/map_bank_20k/`。
- 若要新环境重建地图池：保持 `map_bank_seed=auto`，不要固定随机性。

4. 推理模式对齐
- 出图默认使用 `stochastic`（不是 deterministic）。
- `rollout` 最大步数默认跟训练回合上限一致，不要私自缩短。

## 5. 迁移后快速验收命令
在新环境执行以下两条命令：

```bash
cd /path/to/subtrain
conda run --no-capture-output -n rl_shared \
  python scripts/paper_style_map_batch.py \
  --output-dir diagnostics/deploy_recheck/pipeline \
  --seeds 1101 1102 1103 1104 1105
```

```bash
cd /path/to/subtrain
conda run --no-capture-output -n rl_shared \
  python scripts/model_policy_rollout_batch.py \
  --checkpoint chackpoints/model_step_12000000.pth \
  --output-dir diagnostics/deploy_recheck/rollout \
  --seeds 1101 1102 1103 1104 1105 \
  --stochastic
```

## 6. 验收建议阈值
若迁移后结果满足以下条件，可视为“部署对齐成功”：

1. `rollout done` 至少 `4/5`（建议 `5/5`）。
2. `mean_reward_mean` 与当前基线差异不超过约 `±0.20`。
3. `mean_med_mean` 与当前基线差异不超过约 `±0.25`。
4. pipeline/rollout 图无明显“尾段折返”或“异常横向尖拐”复发。

