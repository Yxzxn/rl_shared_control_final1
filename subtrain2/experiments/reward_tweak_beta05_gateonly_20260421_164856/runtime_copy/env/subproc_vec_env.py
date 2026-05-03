import multiprocessing as mp
import copy
import time

from env.shared_env import SharedEnv


def _worker(remote, parent_remote, config):
    parent_remote.close()
    env = SharedEnv(config)
    train_cfg = config.get("train", {}) if isinstance(config, dict) else {}
    light_inner_reward = bool(train_cfg.get("light_inner_reward", False))
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                remote.send(env.reset())
            elif cmd == "rollout_decision":
                a_d, h, r, decision_interval = data
                t0 = time.perf_counter()
                (
                    next_map,
                    next_vec,
                    decision_reward,
                    done,
                    decision_info,
                    robot_pos,
                    steps_taken,
                ) = env.rollout_decision(
                    int(a_d),
                    float(h),
                    float(r),
                    int(decision_interval),
                    light_inner_reward=light_inner_reward,
                    return_state=True,
                )
                decision_info = dict(decision_info)
                decision_info["perf_worker_elapsed_s"] = float(time.perf_counter() - t0)
                remote.send(
                    (
                        next_map,
                        next_vec,
                        decision_reward,
                        done,
                        decision_info,
                        robot_pos,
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
