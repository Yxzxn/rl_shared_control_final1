import multiprocessing as mp
import copy

from env.shared_env import SharedEnv


def _worker(remote, parent_remote, config):
    parent_remote.close()
    env = SharedEnv(config)
    rew_cfg = config.get("reward", {}) if isinstance(config, dict) else {}
    train_cfg = config.get("train", {}) if isinstance(config, dict) else {}
    rew_w1 = float(rew_cfg.get("w1", 1.0))
    rew_w2 = float(rew_cfg.get("w2", 1.0))
    light_inner_reward = bool(train_cfg.get("light_inner_reward", False))
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send(env.reset())
            elif cmd == "rollout_decision":
                a_d, h, r, decision_interval = data
                decision_reward = 0.0
                done = False
                info = {}
                decision_info = {}
                first_info = {}
                terminal_r_term = 0.0
                decision_term_goal = 0.0
                decision_term_invalid = 0.0
                steps_taken = 0
                next_map = None
                next_vec = None
                for inner_t in range(int(decision_interval)):
                    step_action_d = int(a_d) if inner_t == 0 else 0
                    need_state = bool(inner_t == (int(decision_interval) - 1))
                    need_full_info = bool((inner_t == 0) or (not light_inner_reward))
                    next_map, next_vec, reward, done, info = env.step(
                        step_action_d,
                        float(h),
                        float(r),
                        return_state=need_state,
                        compute_full_info=need_full_info,
                    )
                    if inner_t == 0:
                        first_info = dict(info)
                    cur_r_term = float(info.get("r_term", 0.0))
                    if abs(cur_r_term) > 1e-9:
                        terminal_r_term = cur_r_term
                    decision_term_goal = max(
                        decision_term_goal,
                        float(info.get("term_goal", 1.0 if cur_r_term > 0.5 else 0.0)),
                    )
                    decision_term_invalid = max(
                        decision_term_invalid,
                        float(info.get("term_invalid", 1.0 if cur_r_term < -0.5 else 0.0)),
                    )
                    steps_taken += 1
                    if done:
                        next_map, next_vec = env.reset()
                        break
                if steps_taken > 0:
                    decision_info = dict(first_info) if first_info else {}
                    r_term_first = float(decision_info.get("r_term", 0.0))
                    if abs(float(terminal_r_term)) > 1e-9:
                        decision_info["r_term"] = float(terminal_r_term)
                    else:
                        decision_info["r_term"] = r_term_first
                    decision_info["term_goal_rate"] = float(decision_term_goal)
                    decision_info["term_invalid_rate"] = float(decision_term_invalid)
                    r_task_dec = float(decision_info.get("r_task", 0.0))
                    r_reg_dec = float(decision_info.get("r_reg", 0.0))
                    r_term_dec = float(decision_info.get("r_term", 0.0))
                    decision_reward = (rew_w1 * r_task_dec) + (rew_w2 * r_term_dec) + r_reg_dec
                remote.send(
                    (
                        next_map,
                        next_vec,
                        decision_reward,
                        done,
                        decision_info,
                        env.robot_pos.copy(),
                        steps_taken,
                    )
                )
            elif cmd == "close":
                remote.close()
                break
            else:
                raise RuntimeError(f"Unknown command: {cmd}")
    finally:
        try:
            remote.close()
        except Exception:
            pass


class SubprocVecEnv:
    def __init__(self, num_envs, config):
        self.num_envs = int(num_envs)
        train_cfg = config.get("train", {}) if isinstance(config, dict) else {}
        requested_method = str(train_cfg.get("subproc_start_method", "fork")).lower()
        available_methods = mp.get_all_start_methods()
        if requested_method not in available_methods:
            requested_method = "spawn" if "spawn" in available_methods else available_methods[0]
        self.start_method = requested_method
        ctx = mp.get_context(requested_method)
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.num_envs)])
        self.procs = []
        for i in range(self.num_envs):
            worker_cfg = copy.deepcopy(config)
            if isinstance(worker_cfg, dict):
                worker_cfg.setdefault("env", {})
                worker_cfg["env"]["worker_rank"] = int(i)
                worker_cfg["env"]["worker_count"] = int(self.num_envs)
            p = ctx.Process(
                target=_worker,
                args=(self.work_remotes[i], self.remotes[i], worker_cfg),
                daemon=True,
            )
            p.start()
            self.work_remotes[i].close()
            self.procs.append(p)

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return [r.recv() for r in self.remotes]

    def rollout_decisions(self, actions_d, actions_c, decision_interval):
        for i, r in enumerate(self.remotes):
            h = float(actions_c[i][0])
            rr = float(actions_c[i][1])
            r.send(("rollout_decision", (int(actions_d[i]), h, rr, int(decision_interval))))
        return [r.recv() for r in self.remotes]

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=1.0)
