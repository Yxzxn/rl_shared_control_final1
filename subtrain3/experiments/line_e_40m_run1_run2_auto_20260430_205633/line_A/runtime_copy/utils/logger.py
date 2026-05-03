import os
import csv

class Logger:
    def __init__(self, filepath, resume=False):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.header = [
            "step",
            "reward",
            "avg_reward",
            "r_task",
            "r_reg",
            "r_term",
            "r_replan_penalty",
            "MED",
            "MED_std",
            "eMED_paper",
            "eMED_paper_std",
            "angle",
            "angle_std",
            "angle_trig",
            "r_reg_trig",
            "replan_ratio",
            "trigger_rate",
            "invalid_trigger_rate",
            "term_goal_rate",
            "term_invalid_rate",
            "avg_reward_per_step",
            "reward_recon_per_step",
            "reward_gap_per_step",
            "avg_decision_span",
            "sampled_replan_ratio",
            "can_replan_ratio",
            "trigger_given_can",
            "h_trig_mean",
            "r_trig_mean",
            "h_inv_mean",
            "r_inv_mean",
            "loss",
            "loss_actor_d",
            "loss_actor_c",
            "loss_critic",
            "entropy_d",
            "entropy_c",
            "approx_kl",
            "approx_kl_d",
            "approx_kl_c",
            "clipfrac",
            "clipfrac_d",
            "clipfrac_c",
            "mu_h_mean",
            "mu_r_mean",
            "std_h_mean",
            "std_r_mean",
            "mask_replan_ratio",
            "value_std",
            "update_epochs_ran",
            "update_early_stop",
            "kl_precheck_hits",
            "kl_rollback_hits",
            "early_stop_d",
            "early_stop_c",
            "epochs_ran_d",
            "epochs_ran_c",
            "exec_sample_count",
            "exec_sample_ratio",
            "skip_update_c_batch_count",
            "prob_replan_mean",
            "prob_replan_std",
            "logit_gap_mean",
            "adv_mean_all",
            "adv_mean_a0",
            "adv_mean_a1",
            "adv_mean_exec",
            "adv_mean_keep",
            "adv_std_a0",
            "adv_std_a1",
            "ratio_d_mean",
            "ratio_d_std",
            "old_logp_d_mean",
            "new_logp_d_mean",
            "entropy_d_by_can",
        ]

        # 如果不是断点重续，或者文件不存在，则写入新表头
        if (not resume) or (not os.path.exists(filepath)):
            with open(filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.header)
            return

        # 断点续训：若旧日志列不匹配，自动升级格式并保留旧数据
        with open(filepath, "r", newline="") as f:
            reader = list(csv.reader(f))
        if not reader:
            with open(filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(self.header)
            return

        old_header = reader[0]
        if old_header == self.header:
            return

        old_rows = []
        if len(reader) > 1:
            for row in reader[1:]:
                mapped = {}
                for i, key in enumerate(old_header):
                    mapped[key] = row[i] if i < len(row) else ""
                old_rows.append(mapped)

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.header)
            defaults = {col: "0.0" for col in self.header}
            defaults["step"] = "0"
            for row in old_rows:
                new_row = []
                for col in self.header:
                    val = row.get(col, "")
                    new_row.append(val if val != "" else defaults[col])
                writer.writerow(new_row)

    def log(
        self,
        step,
        reward,
        avg_reward,
        r_task,
        r_reg,
        r_term,
        r_replan_penalty,
        med,
        med_std,
        emed_paper,
        emed_paper_std,
        angle,
        angle_std,
        angle_trig,
        r_reg_trig,
        replan_ratio,
        trigger_rate,
        invalid_trigger_rate,
        term_goal_rate,
        term_invalid_rate,
        avg_reward_per_step,
        reward_recon_per_step,
        reward_gap_per_step,
        avg_decision_span,
        sampled_replan_ratio,
        can_replan_ratio,
        trigger_given_can,
        h_trig_mean,
        r_trig_mean,
        h_inv_mean,
        r_inv_mean,
        loss,
        loss_actor_d,
        loss_actor_c,
        loss_critic,
        entropy_d,
        entropy_c,
        approx_kl,
        approx_kl_d,
        approx_kl_c,
        clipfrac,
        clipfrac_d,
        clipfrac_c,
        mu_h_mean,
        mu_r_mean,
        std_h_mean,
        std_r_mean,
        mask_replan_ratio,
        value_std,
        update_epochs_ran,
        update_early_stop,
        kl_precheck_hits,
        kl_rollback_hits,
        early_stop_d,
        early_stop_c,
        epochs_ran_d,
        epochs_ran_c,
        exec_sample_count,
        exec_sample_ratio,
        skip_update_c_batch_count,
        prob_replan_mean,
        prob_replan_std,
        logit_gap_mean,
        adv_mean_all,
        adv_mean_a0,
        adv_mean_a1,
        adv_mean_exec,
        adv_mean_keep,
        adv_std_a0,
        adv_std_a1,
        ratio_d_mean,
        ratio_d_std,
        old_logp_d_mean,
        new_logp_d_mean,
        entropy_d_by_can,
    ):
        with open(self.filepath, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    int(step),
                    f"{reward:.4f}",
                    f"{avg_reward:.4f}",
                    f"{r_task:.4f}",
                    f"{r_reg:.4f}",
                    f"{r_term:.4f}",
                    f"{r_replan_penalty:.4f}",
                    f"{med:.4f}",
                    f"{med_std:.4f}",
                    f"{emed_paper:.4f}",
                    f"{emed_paper_std:.4f}",
                    f"{angle:.4f}",
                    f"{angle_std:.4f}",
                    f"{angle_trig:.4f}",
                    f"{r_reg_trig:.4f}",
                    f"{replan_ratio:.4f}",
                    f"{trigger_rate:.4f}",
                    f"{invalid_trigger_rate:.4f}",
                    f"{term_goal_rate:.4f}",
                    f"{term_invalid_rate:.4f}",
                    f"{avg_reward_per_step:.8f}",
                    f"{reward_recon_per_step:.8f}",
                    f"{reward_gap_per_step:.10f}",
                    f"{avg_decision_span:.4f}",
                    f"{sampled_replan_ratio:.4f}",
                    f"{can_replan_ratio:.4f}",
                    f"{trigger_given_can:.4f}",
                    f"{h_trig_mean:.4f}",
                    f"{r_trig_mean:.4f}",
                    f"{h_inv_mean:.4f}",
                    f"{r_inv_mean:.4f}",
                    f"{loss:.6f}",
                    f"{loss_actor_d:.6f}",
                    f"{loss_actor_c:.6f}",
                    f"{loss_critic:.6f}",
                    f"{entropy_d:.6f}",
                    f"{entropy_c:.6f}",
                    f"{approx_kl:.6f}",
                    f"{approx_kl_d:.6f}",
                    f"{approx_kl_c:.6f}",
                    f"{clipfrac:.6f}",
                    f"{clipfrac_d:.6f}",
                    f"{clipfrac_c:.6f}",
                    f"{mu_h_mean:.6f}",
                    f"{mu_r_mean:.6f}",
                    f"{std_h_mean:.6f}",
                    f"{std_r_mean:.6f}",
                    f"{mask_replan_ratio:.6f}",
                    f"{value_std:.6f}",
                    f"{update_epochs_ran:.0f}",
                    f"{update_early_stop:.0f}",
                    f"{kl_precheck_hits:.0f}",
                    f"{kl_rollback_hits:.0f}",
                    f"{early_stop_d:.0f}",
                    f"{early_stop_c:.0f}",
                    f"{epochs_ran_d:.0f}",
                    f"{epochs_ran_c:.0f}",
                    f"{exec_sample_count:.2f}",
                    f"{exec_sample_ratio:.6f}",
                    f"{skip_update_c_batch_count:.0f}",
                    f"{prob_replan_mean:.6f}",
                    f"{prob_replan_std:.6f}",
                    f"{logit_gap_mean:.6f}",
                    f"{adv_mean_all:.6f}",
                    f"{adv_mean_a0:.6f}",
                    f"{adv_mean_a1:.6f}",
                    f"{adv_mean_exec:.6f}",
                    f"{adv_mean_keep:.6f}",
                    f"{adv_std_a0:.6f}",
                    f"{adv_std_a1:.6f}",
                    f"{ratio_d_mean:.6f}",
                    f"{ratio_d_std:.6f}",
                    f"{old_logp_d_mean:.6f}",
                    f"{new_logp_d_mean:.6f}",
                    f"{entropy_d_by_can:.6f}",
                ]
            )
