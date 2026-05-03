# 第4章脚本与功能对照

## 主脚本（推荐）
- `ch4_full_experiment_pack.py`
  - 一次性输出你列的主表和主图：
  - 表：`4-1` 到 `4-8`
  - 图：`4-1` 到 `4-23`（按脚本可计算范围自动生成）
  - 输出目录结构：
    - `tables/`：所有表格 CSV
    - `figures/`：所有图像 PNG
    - `raw/`：逐地图与逐方法的原始统计
  - 典型命令：
    - `python subtrain3/scripts/ch4_full_experiment_pack.py --run-dir ... --checkpoint ... --map-bank-dir ... --output-dir ...`

## 辅助脚本（可单独复跑）
- `generate_cn_paper_figures.py`
  - 训练收敛图（中文）+ 严格同图池 baseline/rollout 对比图（轻量版）
- `fincompare_strict_same_mapbank.py`
  - 严格同图池 baseline 与 rollout 对齐评估（重点看口径一致性）
- `oracle_khr_strict_compare.py`
  - baseline 与 Oracle-A 对比（k/h/r 扫描）
- `plot_oracle_groups_rollout_style.py`
  - Oracle 组别的 rollout 风格可视化

## 输出命名说明
- 图和表文件名按“`图4-x` / `表4-x`”命名，便于直接贴论文。
- 中文字体优先使用：
  - `subtrain3/assets/fonts/NotoSansCJK-Regular.ttc`
  - 若缺失会回退系统字体。

