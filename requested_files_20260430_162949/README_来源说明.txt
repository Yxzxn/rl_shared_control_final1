文件打包说明（按你的5项需求）

1) 20m_rebuild 的完整 train_log
- 复制自:
  subtrain3/experiments/subtrain3_20m_rebuild_official_20260427_050320/runtime_copy/logs/train_20m_rebuild.csv

2) 16to20_c003 的完整 train_log
- 复制自:
  subtrain3/experiments/line_e_16to20_kl0010_c003_official_20260429_233453/runtime_copy/logs/train_log_line_e_16to20_c003.csv

3) 第三次 train_log
- 由于“第三次”在历史命名里有歧义，先放当前最匹配候选:
  subtrain3/experiments/line_e_16to20_lenfilter_cap233_full20m_official_20260430_042827/runtime_copy/logs/train_log_line_e_16to20_c003.csv

4) 固定地图池 evaluation csv
- 复制自:
  subtrain3/diagnostics/fincompare_strict_same_mapbank_128_after_tune_20260427/compare_overall.csv
  subtrain3/diagnostics/fincompare_strict_same_mapbank_128_after_tune_20260427/baseline/overall_stats.csv

5) checkpoint eval 输出（若有）: prob_replan、mu_h、mu_r、std_h、std_r
- 找到并复制:
  subtrain3/experiments/discrete_diag_logging_20260428_183634/runtime_copy/logs/train_log_precheck_3upd.csv
- 该文件包含列:
  prob_replan_mean, prob_replan_std, mu_h_mean, mu_r_mean, std_h_mean, std_r_mean

