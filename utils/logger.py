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
            "MED",
            "angle",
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
        med,
        angle,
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
                    f"{med:.4f}",
                    f"{angle:.4f}",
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
                ]
            )
