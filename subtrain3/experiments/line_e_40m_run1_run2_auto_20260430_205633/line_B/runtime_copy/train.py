import os
import yaml
import torch
import numpy as np
import copy
import time
from torch.distributions import Categorical

from env.shared_env import SharedEnv
from env.subproc_vec_env import SubprocVecEnv
from model.network_ab import SharedControlNet
from model.hppo_ab import HPPO, RolloutBuffer
from utils.logger import Logger
from utils.checkpoint import save_model, load_latest_model

THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _align_log_with_resume(log_path, start_step):
    if start_step <= 0 or (not os.path.exists(log_path)):
        return
    with open(log_path, "r") as f:
        lines = f.readlines()
    if len(lines) <= 1:
        return
    header = lines[0]
    kept = [header]
    dropped = 0
    for line in lines[1:]:
        parts = line.strip().split(",")
        if len(parts) < 1:
            continue
        try:
            step = int(float(parts[0]))
        except Exception:
            continue
        if step < start_step:
            kept.append(line)
        else:
            dropped += 1
    if dropped > 0:
        with open(log_path, "w") as f:
            f.writelines(kept)
        print(
            f"🧹 Trimmed {dropped} future log rows to align with resumed checkpoint step {start_step}."
        )


def _stack_state_batches(state_maps, state_vecs):
    maps_np = np.stack(state_maps, axis=0)
    vecs_np = np.stack(state_vecs, axis=0)
    if maps_np.dtype != np.float32:
        maps_np = maps_np.astype(np.float32, copy=False)
    if vecs_np.dtype != np.float32:
        vecs_np = vecs_np.astype(np.float32, copy=False)
    return maps_np, vecs_np


def _get_batched_actions(agent, state_maps, state_vecs):
    maps_np, vecs_np = _stack_state_batches(state_maps, state_vecs)
    map_t = torch.from_numpy(maps_np)
    vec_t = torch.from_numpy(vecs_np)
    if agent.device.type == "cuda":
        # Enable async H2D transfer path for better GPU feed throughput.
        map_t = map_t.pin_memory()
        vec_t = vec_t.pin_memory()
    non_blocking = bool(agent.device.type == "cuda")
    map_t = map_t.to(agent.device, non_blocking=non_blocking)
    vec_t = vec_t.to(agent.device, non_blocking=non_blocking)
    amp_enabled = bool(getattr(agent, "amp_enabled", False)) and (agent.device.type == "cuda")
    amp_dtype = getattr(agent, "amp_dtype", torch.float16)

    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            logits, mu_raw, std, val = agent.net(map_t, vec_t)
            dist_d = Categorical(logits=logits)
            a_d_t = dist_d.sample()
            a_c_t, logp_c_t, _, z_c_t = agent.sample_bounded_continuous(
                mu_raw, std, deterministic=False
            )
            logp_d_t = dist_d.log_prob(a_d_t)

    return (
        a_d_t.cpu().numpy().astype(np.int64),
        a_c_t.cpu().numpy().astype(np.float32),
        z_c_t.cpu().numpy().astype(np.float32),
        logp_d_t.cpu().numpy().astype(np.float32),
        logp_c_t.cpu().numpy().astype(np.float32),
        val.squeeze(-1).cpu().numpy().astype(np.float32),
    )


def _get_batched_values(agent, state_maps, state_vecs):
    maps_np, vecs_np = _stack_state_batches(state_maps, state_vecs)
    map_t = torch.from_numpy(maps_np)
    vec_t = torch.from_numpy(vecs_np)
    if agent.device.type == "cuda":
        map_t = map_t.pin_memory()
        vec_t = vec_t.pin_memory()
    non_blocking = bool(agent.device.type == "cuda")
    map_t = map_t.to(agent.device, non_blocking=non_blocking)
    vec_t = vec_t.to(agent.device, non_blocking=non_blocking)
    amp_enabled = bool(getattr(agent, "amp_enabled", False)) and (agent.device.type == "cuda")
    amp_dtype = getattr(agent, "amp_dtype", torch.float16)
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            _, _, _, val = agent.net(map_t, vec_t)
    return val.squeeze(-1).cpu().numpy().astype(np.float32)


def _get_value(agent, state_map, state_vec):
    amp_enabled = bool(getattr(agent, "amp_enabled", False)) and (agent.device.type == "cuda")
    amp_dtype = getattr(agent, "amp_dtype", torch.float16)
    with torch.no_grad():
        map_t = torch.as_tensor(state_map, dtype=torch.float32, device=agent.device).unsqueeze(0)
        vec_t = torch.as_tensor(state_vec, dtype=torch.float32, device=agent.device).unsqueeze(0)
        with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
            _, _, _, val = agent.net(map_t, vec_t)
    return float(val.item())


def main():
    # Keep training behavior independent of the caller's cwd.
    if os.getcwd() != THIS_DIR:
        os.chdir(THIS_DIR)
    config_path = os.path.join(THIS_DIR, "config.yaml")
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    seed = int(config["train"].get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    torch_num_threads = int(config["train"].get("torch_num_threads", 1))
    if torch_num_threads > 0:
        torch.set_num_threads(torch_num_threads)

    base_num_envs = int(config["train"].get("num_envs", 8))
    auto_num_envs = bool(config["train"].get("auto_num_envs", False))
    if auto_num_envs:
        cpu_total = int(os.cpu_count() or base_num_envs)
        cpu_reserve = max(0, int(config["train"].get("cpu_reserve", 0)))
        num_envs_max = int(config["train"].get("num_envs_max", cpu_total))
        num_envs_min = max(1, int(config["train"].get("num_envs_min", 1)))
        auto_envs = max(1, cpu_total - cpu_reserve)
        num_envs = int(max(num_envs_min, min(num_envs_max, auto_envs)))
    else:
        num_envs = int(base_num_envs)
    use_subproc_envs = bool(config["train"].get("use_subproc_envs", True))
    batch_size = int(config["train"]["batch_size"])
    light_inner_reward = bool(config["train"].get("light_inner_reward", False))
    decision_interval = max(
        1, int(round(config["env"]["T_decision"] / max(config["env"]["delta_t"], 1e-6)))
    )

    envs = None
    vec_env = None
    if use_subproc_envs:
        subproc_cfg = copy.deepcopy(config)
        total_pool = int(config["env"].get("map_pool_size", 0))
        use_disk_bank = bool(config["env"].get("use_disk_map_bank", False))
        if use_disk_bank:
            total_mem_limit = int(config["env"].get("map_pool_in_memory_total", 1200))
            subproc_cfg["env"]["map_pool_size"] = min(
                int(subproc_cfg["env"].get("map_pool_size", total_mem_limit)),
                max(1, total_mem_limit),
            )
            print(
                f"🗂️ Disk map bank mode: total in-memory map cap {total_mem_limit} "
                f"across {num_envs} workers."
            )
        elif total_pool > 0:
            per_worker = max(1, int(np.ceil(total_pool / float(num_envs))))
            subproc_cfg["env"]["map_pool_size"] = per_worker
            print(
                f"🗺️ Subproc map pool per worker: {per_worker} "
                f"(approx total {per_worker * num_envs})"
            )
        vec_env = SubprocVecEnv(num_envs=num_envs, config=subproc_cfg)
        states = vec_env.reset()
    else:
        envs = [SharedEnv(config) for _ in range(num_envs)]
        states = [env.reset() for env in envs]
    state_maps, state_vecs = zip(*states)
    state_maps, state_vecs = list(state_maps), list(state_vecs)

    net = SharedControlNet(
        history_len=config["env"]["H_h"],
        plan_len=config["env"]["H_r"],
        ppo_param_init=bool(config["train"].get("ppo_param_init", True)),
        actor_head_scale=float(config["train"].get("actor_head_scale", 0.01)),
        critic_head_scale=float(config["train"].get("critic_head_scale", 1.0)),
        init_logstd=float(config["train"].get("init_logstd", -1.0)),
        logstd_min=float(config["train"].get("logstd_min", -3.0)),
        logstd_max=float(config["train"].get("logstd_max", 0.2)),
        activation_fn=str(config["train"].get("activation_fn", "relu")),
        activation_negative_slope=float(config["train"].get("activation_negative_slope", 0.01)),
        split_actor_encoders=bool(config["train"].get("split_actor_encoders", False)),
    )
    agent = HPPO(net, config)
    buffer = RolloutBuffer()

    print(
        f"🧠 Device: {agent.device} | Decision interval: {decision_interval} env steps | "
        f"Parallel envs: {num_envs} | Subproc: {use_subproc_envs}"
        f"{f' ({vec_env.start_method})' if vec_env is not None else ''}"
    )
    gate_cfg = config.get("env", {})
    gate_enabled = bool(gate_cfg.get("human_involvement_gate_enabled", False))
    print(
        "🧭 Gate config(train) | "
        f"gate_enabled={gate_enabled} | "
        f"proxy={bool(gate_cfg.get('human_intervention_proxy_enabled', True))} | "
        f"future_w={int(gate_cfg.get('human_intervention_future_window', 24))} | "
        f"local_w={int(gate_cfg.get('human_intervention_local_window', 8))} | "
        f"future_on/off={float(gate_cfg.get('human_intervention_future_err_on', 0.0)):.3f}/"
        f"{float(gate_cfg.get('human_intervention_future_err_off', 0.0)):.3f} | "
        f"lateral_on/off={float(gate_cfg.get('human_intervention_lateral_on', 0.0)):.3f}/"
        f"{float(gate_cfg.get('human_intervention_lateral_off', 0.0)):.3f} | "
        f"angle_on/off={float(gate_cfg.get('human_intervention_angle_on_deg', 0.0)):.1f}/"
        f"{float(gate_cfg.get('human_intervention_angle_off_deg', 0.0)):.1f} | "
        f"on/off_steps={int(gate_cfg.get('human_intervention_on_steps', 0))}/"
        f"{int(gate_cfg.get('human_intervention_off_steps', 0))}"
    )
    if not gate_enabled:
        print("🧭 Gate mode(train): always human_involved=True (no proxy), gamma_h updates continuously.")
    print(
        "📐 Replan metric(train) | "
        "triggered=1 iff action_exec==1 after can_replan gating; "
        "replan_ratio=mean(triggered) over decision steps."
    )
    print(
        "⚙️ PPO stabilize(train) | "
        f"value_norm={bool(config['train'].get('value_norm', False))} | "
        f"target_kl(d/c)="
        f"{float(config['train'].get('target_kl_d', config['train'].get('target_kl', 0.0))):.4f}/"
        f"{float(config['train'].get('target_kl_c', config['train'].get('target_kl', 0.0))):.4f} | "
        f"cont_coef={float(config['train'].get('continuous_policy_coef', 1.0)):.2f} | "
        f"init={bool(config['train'].get('ppo_param_init', True))} "
        f"(actor/critic_head={float(config['train'].get('actor_head_scale', 0.01)):.4f}/"
        f"{float(config['train'].get('critic_head_scale', 1.0)):.3f})"
    )
    print(
        "📚 LR groups(train) | "
        f"base={float(config['train'].get('lr', 3e-4)):.6f} | "
        f"cont_mu={float(config['train'].get('continuous_mu_lr', config['train'].get('lr', 3e-4))):.6f} | "
        f"cont_logstd={float(config['train'].get('continuous_logstd_lr', config['train'].get('continuous_mu_lr', config['train'].get('lr', 3e-4)))):.6f}"
    )
    print(
        "📏 logstd clamp(train) | "
        f"min/max={float(config['train'].get('logstd_min', -3.0)):.2f}/"
        f"{float(config['train'].get('logstd_max', 0.2)):.2f}"
    )
    print(
        "🔧 Activation(train) | "
        f"fn={str(config['train'].get('activation_fn', 'relu'))} | "
        f"neg_slope={float(config['train'].get('activation_negative_slope', 0.01)):.4f}"
    )
    print(
        "🎛️ Entropy mode(train) | "
        f"adaptive={bool(config['train'].get('entropy_adapt_enabled', True))} | "
        f"fixed_d/c={float(config['train'].get('entropy_coef_d_fixed', config['train'].get('entropy_coef_d', 0.0))):.4f}/"
        f"{float(config['train'].get('entropy_coef_c_fixed', config['train'].get('entropy_coef_c', 0.0))):.4f}"
    )

    resume_from_ckpt = bool(config["train"].get("resume_from_checkpoint", False))
    resume_max_step = config["train"].get("resume_max_step", None)
    if resume_from_ckpt:
        start_step = load_latest_model(
            net,
            agent.optimizer,
            dir_path=str(config["train"].get("checkpoint_dir", "checkpoints")),
            max_step=resume_max_step,
        )
    else:
        start_step = 0
        print("ℹ️ resume_from_checkpoint=False, start from scratch.")
    log_csv_path = str(config["train"].get("log_csv_path", "logs/train_log.csv"))
    checkpoint_dir = str(config["train"].get("checkpoint_dir", "checkpoints"))
    _align_log_with_resume(log_csv_path, start_step)
    logger = Logger(log_csv_path, resume=(resume_from_ckpt and start_step > 0))

    trigger_points = []
    if start_step > 0 and os.path.exists("logs/trigger_points.npy"):
        trigger_points = list(np.load("logs/trigger_points.npy"))

    env_step = start_step
    decision_step = 0
    total_steps = int(config["train"]["total_steps"])
    save_interval = int(config["train"]["save_interval"])
    next_save_step = ((env_step // save_interval) + 1) * save_interval
    last_done = False
    last_info = {}
    last_decision_reward = 0.0
    last_action_d = 0
    batch_r_task = []
    batch_r_reg = []
    batch_r_term = []
    batch_r_replan_pen = []
    batch_med = []
    batch_emed_paper = []
    batch_angle = []
    batch_angle_trigger = []
    batch_r_reg_trigger = []
    batch_triggered = []
    batch_invalid_trigger = []
    batch_term_goal_rate = []
    batch_term_invalid_rate = []
    batch_can_replan = []
    batch_decision_span = []
    batch_reward_per_step = []
    batch_h_trigger = []
    batch_r_trigger = []
    batch_h_invalid = []
    batch_r_invalid = []
    window_start = time.perf_counter()
    window_decisions = 0
    window_env_steps = 0
    t_action = 0.0
    t_rollout = 0.0
    t_update = 0.0
    target_rr = float(config["train"].get("replan_target_ratio", 0.20))
    target_inv = float(config["train"].get("replan_target_invalid", 0.12))
    target_sampled_rr = float(config["train"].get("sampled_replan_target_ratio", max(0.14, target_rr)))
    target_trigger_given_can = float(config["train"].get("replan_target_given_can", 0.18))
    entropy_adapt_enabled = bool(config["train"].get("entropy_adapt_enabled", True))
    ent_d_fixed = float(config["train"].get("entropy_coef_d_fixed", config["train"].get("entropy_coef_d", 0.03)))
    ent_c_fixed = float(config["train"].get("entropy_coef_c_fixed", config["train"].get("entropy_coef_c", 0.003)))
    ent_d_min = float(config["train"].get("entropy_coef_d_min", config["train"].get("entropy_coef_d", 0.03)))
    ent_d_max = float(config["train"].get("entropy_coef_d_max", max(ent_d_min, 0.06)))
    ent_step_up = float(config["train"].get("entropy_adapt_step_up", 0.0015))
    ent_step_down = float(config["train"].get("entropy_adapt_step_down", 0.0015))
    ent_c_min = float(config["train"].get("entropy_coef_c_min", config["train"].get("entropy_coef_c", 0.003)))
    ent_c_max = float(config["train"].get("entropy_coef_c_max", max(ent_c_min, 0.012)))
    ent_c_step_up = float(config["train"].get("entropy_adapt_step_up_c", 0.0008))
    ent_c_step_down = float(config["train"].get("entropy_adapt_step_down_c", 0.0005))
    angle_trig_low = float(config["train"].get("angle_trig_low", 40.0))
    angle_trig_high = float(config["train"].get("angle_trig_high", 85.0))
    anti_collapse_enabled = bool(config["train"].get("anti_collapse_enabled", True))
    anti_collapse_warmup_steps = int(config["train"].get("anti_collapse_warmup_steps", 200000))
    anti_collapse_patience = int(config["train"].get("anti_collapse_patience_updates", 6))
    anti_collapse_can_replan_min = float(config["train"].get("anti_collapse_can_replan_min", 0.50))
    anti_collapse_sampled_rr_min = float(config["train"].get("anti_collapse_sampled_rr_min", 0.015))
    anti_collapse_trigger_given_can_min = float(
        config["train"].get("anti_collapse_trigger_given_can_min", 0.02)
    )
    anti_collapse_ent_d_boost = float(
        config["train"].get("anti_collapse_entropy_d_boost", max(ent_d_min, 0.035))
    )
    anti_collapse_ent_c_boost = float(
        config["train"].get("anti_collapse_entropy_c_boost", max(ent_c_min, 0.006))
    )
    anti_collapse_ent_d_step = float(
        config["train"].get("anti_collapse_entropy_d_step", max(ent_step_up, 0.002))
    )
    anti_collapse_ent_c_step = float(
        config["train"].get("anti_collapse_entropy_c_step", max(ent_c_step_up, 0.0012))
    )
    low_replan_streak = 0
    if not entropy_adapt_enabled:
        # Fixed-entropy mode: disable both adaptation branches and keep
        # entropy coefficients constant (e.g., both zero for pure PPO reward test).
        agent.entropy_coef_d = ent_d_fixed
        agent.entropy_coef_c = ent_c_fixed
    rew_w1 = float(config["reward"].get("w1", 1.0))
    rew_w2 = float(config["reward"].get("w2", 1.0))
    try:
        while env_step < total_steps:
            decision_state_maps = list(state_maps)
            decision_state_vecs = list(state_vecs)
            t0 = time.perf_counter()
            a_d_arr, a_c_arr, z_c_arr, logp_d_arr, logp_c_arr, val_arr = _get_batched_actions(
                agent, decision_state_maps, decision_state_vecs
            )
            t_action += time.perf_counter() - t0

            t1 = time.perf_counter()
            if use_subproc_envs:
                results = vec_env.rollout_decisions(a_d_arr, a_c_arr, decision_interval)
            else:
                results = []
                for i in range(num_envs):
                    env = envs[i]
                    remaining_budget = max(0, total_steps - env_step)
                    if remaining_budget <= 0:
                        break
                    a_d = int(a_d_arr[i])
                    h, r = float(a_c_arr[i][0]), float(a_c_arr[i][1])
                    (
                        next_map,
                        next_vec,
                        decision_reward,
                        done,
                        decision_info,
                        robot_pos,
                        steps_this_env,
                    ) = env.rollout_decision(
                        a_d,
                        h,
                        r,
                        decision_interval,
                        light_inner_reward=light_inner_reward,
                        return_state=True,
                        max_inner_steps=remaining_budget,
                    )
                    results.append(
                        (
                            next_map,
                            next_vec,
                            decision_reward,
                            done,
                            decision_info,
                            robot_pos,
                            steps_this_env,
                        )
                    )
            t_rollout += time.perf_counter() - t1

            for i in range(num_envs):
                if env_step >= total_steps:
                    break
                (
                    next_map,
                    next_vec,
                    decision_reward,
                    done,
                    info,
                    robot_pos,
                    steps_this_env,
                ) = results[i]
                if steps_this_env <= 0:
                    continue
                if env_step + steps_this_env > total_steps:
                    steps_this_env = total_steps - env_step
                env_step += int(steps_this_env)
                window_env_steps += int(steps_this_env)
                state_maps[i], state_vecs[i] = next_map, next_vec

                a_d = int(a_d_arr[i])
                h, r = float(a_c_arr[i][0]), float(a_c_arr[i][1])
                can_replan = float(
                    info.get(
                        "can_replan",
                        1.0 if float(info.get("buffer_len", 0.0)) >= float(config["env"]["H_h"]) else 0.0,
                    )
                )
                if not np.isfinite(decision_reward):
                    decision_reward = 0.0
                decision_reward = float(np.nan_to_num(decision_reward, nan=0.0, posinf=50.0, neginf=-50.0))

                buffer.add(
                    decision_state_maps[i],
                    decision_state_vecs[i],
                    a_d,
                    np.array([h, r], dtype=np.float32),
                    float(decision_reward),
                    bool(done),
                    float(logp_d_arr[i]),
                    float(logp_c_arr[i]),
                    float(val_arr[i]),
                    int(info.get("triggered", a_d)),
                    np.array(z_c_arr[i], dtype=np.float32),
                    env_id=i,
                    can_replan=int(can_replan),
                )

                if int(info.get("triggered", 0)) == 1:
                    trigger_points.append(np.array(robot_pos, dtype=np.float32))

                decision_step += 1
                window_decisions += 1
                last_done = bool(done)
                last_info = info
                last_decision_reward = float(decision_reward)
                last_action_d = a_d
                batch_r_task.append(float(info.get("r_task", 0.0)))
                batch_r_reg.append(float(info.get("r_reg", 0.0)))
                batch_r_term.append(float(info.get("r_term", 0.0)))
                batch_r_replan_pen.append(float(info.get("r_replan_value_penalty", 0.0)))
                batch_med.append(float(info.get("MED", 0.0)))
                batch_emed_paper.append(float(info.get("eMED_paper", 0.0)))
                batch_angle.append(float(info.get("angle", 0.0)))
                batch_triggered.append(float(info.get("triggered", 0.0)))
                batch_invalid_trigger.append(float(info.get("invalid_trigger", 0.0)))
                batch_term_goal_rate.append(float(info.get("term_goal_rate", 0.0)))
                batch_term_invalid_rate.append(float(info.get("term_invalid_rate", 0.0)))
                batch_can_replan.append(can_replan)
                batch_decision_span.append(float(steps_this_env))
                batch_reward_per_step.append(float(decision_reward))
                if int(info.get("triggered", 0)) == 1:
                    batch_angle_trigger.append(float(info.get("angle", 0.0)))
                    batch_r_reg_trigger.append(float(info.get("r_reg", 0.0)))
                    batch_h_trigger.append(float(h))
                    batch_r_trigger.append(float(r))
                    if float(info.get("invalid_trigger", 0.0)) > 0.5:
                        batch_h_invalid.append(float(h))
                        batch_r_invalid.append(float(r))

                if env_step >= next_save_step:
                    while env_step >= next_save_step:
                        save_model(net, next_save_step, agent.optimizer, checkpoint_dir)
                        np.save("logs/trigger_points.npy", trigger_points)
                        next_save_step += save_interval

                if len(buffer.rewards) >= batch_size:
                    maps_np = np.asarray(buffer.maps)
                    vecs_np = np.asarray(buffer.vecs)
                    if (not np.isfinite(maps_np).all()) or (not np.isfinite(vecs_np).all()):
                        print("⚠️ Non-finite states detected in buffer, dropping this batch.")
                        buffer.clear()
                        batch_r_task.clear()
                        batch_r_reg.clear()
                        batch_r_term.clear()
                        batch_r_replan_pen.clear()
                        batch_med.clear()
                        batch_emed_paper.clear()
                        batch_angle.clear()
                        batch_angle_trigger.clear()
                        batch_r_reg_trigger.clear()
                        batch_triggered.clear()
                        batch_invalid_trigger.clear()
                        batch_term_goal_rate.clear()
                        batch_term_invalid_rate.clear()
                        batch_can_replan.clear()
                        batch_decision_span.clear()
                        batch_reward_per_step.clear()
                        batch_h_trigger.clear()
                        batch_r_trigger.clear()
                        batch_h_invalid.clear()
                        batch_r_invalid.clear()
                        continue

                    sampled_replan_ratio = float(np.mean(np.asarray(buffer.a_d, dtype=np.float32) == 1.0))
                    last_vals = _get_batched_values(agent, state_maps, state_vecs)

                    avg_reward = float(np.mean(buffer.rewards)) if buffer.rewards else 0.0
                    reward_mean = float(np.mean(buffer.rewards)) if buffer.rewards else 0.0
                    r_task_mean = float(np.mean(batch_r_task)) if batch_r_task else 0.0
                    r_reg_mean = float(np.mean(batch_r_reg)) if batch_r_reg else 0.0
                    r_term_mean = float(np.mean(batch_r_term)) if batch_r_term else 0.0
                    r_replan_pen_mean = float(np.mean(batch_r_replan_pen)) if batch_r_replan_pen else 0.0
                    med = float(np.mean(batch_med)) if batch_med else 0.0
                    med_std = float(np.std(batch_med)) if batch_med else 0.0
                    emed_paper = float(np.mean(batch_emed_paper)) if batch_emed_paper else 0.0
                    emed_paper_std = float(np.std(batch_emed_paper)) if batch_emed_paper else 0.0
                    angle = float(np.mean(batch_angle)) if batch_angle else 0.0
                    angle_std = float(np.std(batch_angle)) if batch_angle else 0.0
                    angle_trig_mean = float(np.mean(batch_angle_trigger)) if batch_angle_trigger else 0.0
                    r_reg_trig_mean = float(np.mean(batch_r_reg_trigger)) if batch_r_reg_trigger else 0.0
                    trigger_rate = float(np.mean(batch_triggered)) if batch_triggered else 0.0
                    # Align with paper metric f: executed replanning frequency.
                    replan_ratio = trigger_rate
                    invalid_trigger_rate = float(np.mean(batch_invalid_trigger)) if batch_invalid_trigger else 0.0
                    term_goal_rate = float(np.mean(batch_term_goal_rate)) if batch_term_goal_rate else 0.0
                    term_invalid_rate = float(np.mean(batch_term_invalid_rate)) if batch_term_invalid_rate else 0.0
                    can_replan_ratio = float(np.mean(batch_can_replan)) if batch_can_replan else 0.0
                    if batch_triggered and batch_can_replan:
                        trig_arr = np.asarray(batch_triggered, dtype=np.float32)
                        can_arr = np.asarray(batch_can_replan, dtype=np.float32)
                        can_den = float(np.sum(can_arr))
                        trigger_given_can = (
                            float(np.sum(trig_arr * can_arr) / can_den) if can_den > 1e-6 else 0.0
                        )
                    else:
                        trigger_given_can = 0.0
                    avg_decision_span = float(np.mean(batch_decision_span)) if batch_decision_span else 1.0
                    avg_reward_per_step = float(np.mean(batch_reward_per_step)) if batch_reward_per_step else avg_reward
                    reward_recon_per_step = (
                        (rew_w1 * r_task_mean)
                        + (rew_w2 * r_term_mean)
                        + r_reg_mean
                        + r_replan_pen_mean
                    )
                    reward_gap_per_step = avg_reward_per_step - reward_recon_per_step
                    h_trig_mean = float(np.mean(batch_h_trigger)) if batch_h_trigger else 0.0
                    r_trig_mean = float(np.mean(batch_r_trigger)) if batch_r_trigger else 0.0
                    h_inv_mean = float(np.mean(batch_h_invalid)) if batch_h_invalid else 0.0
                    r_inv_mean = float(np.mean(batch_r_invalid)) if batch_r_invalid else 0.0
                    t2 = time.perf_counter()
                    update_stats = agent.update(buffer, last_vals)
                    t_update += time.perf_counter() - t2
                    approx_kl = float(update_stats.get("approx_kl", 0.0))
                    approx_kl_d = float(update_stats.get("approx_kl_d", 0.0))
                    approx_kl_c = float(update_stats.get("approx_kl_c", 0.0))
                    clipfrac = float(update_stats.get("clipfrac", 0.0))
                    clipfrac_d = float(update_stats.get("clipfrac_d", 0.0))
                    clipfrac_c = float(update_stats.get("clipfrac_c", 0.0))
                    entropy_d = float(update_stats.get("entropy_d", 0.0))
                    entropy_c = float(update_stats.get("entropy_c", 0.0))
                    loss_total = float(update_stats.get("loss", 0.0))
                    loss_actor_d = float(update_stats.get("loss_actor_d", 0.0))
                    loss_actor_c = float(update_stats.get("loss_actor_c", 0.0))
                    loss_critic = float(update_stats.get("loss_critic", 0.0))
                    mu_h_mean = float(update_stats.get("mu_h_mean", 0.0))
                    mu_r_mean = float(update_stats.get("mu_r_mean", 0.0))
                    std_h_mean = float(update_stats.get("std_h_mean", 0.0))
                    std_r_mean = float(update_stats.get("std_r_mean", 0.0))
                    mask_replan_ratio = float(update_stats.get("mask_replan_ratio", 0.0))
                    value_std = float(update_stats.get("value_std", 1.0))
                    update_epochs_ran = int(update_stats.get("epochs_ran", 0))
                    update_early_stop = int(update_stats.get("early_stop", 0))
                    kl_precheck_hits = int(update_stats.get("kl_precheck_hits", 0))
                    kl_rollback_hits = int(update_stats.get("kl_rollback_hits", 0))
                    prob_replan_mean = float(update_stats.get("prob_replan_mean", 0.0))
                    prob_replan_std = float(update_stats.get("prob_replan_std", 0.0))
                    logit_gap_mean = float(update_stats.get("logit_gap_mean", 0.0))
                    adv_mean_all = float(update_stats.get("adv_mean_all", 0.0))
                    adv_mean_a0 = float(update_stats.get("adv_mean_a0", 0.0))
                    adv_mean_a1 = float(update_stats.get("adv_mean_a1", 0.0))
                    adv_mean_exec = float(update_stats.get("adv_mean_exec", 0.0))
                    adv_mean_keep = float(update_stats.get("adv_mean_keep", 0.0))
                    adv_std_a0 = float(update_stats.get("adv_std_a0", 0.0))
                    adv_std_a1 = float(update_stats.get("adv_std_a1", 0.0))
                    ratio_d_mean = float(update_stats.get("ratio_d_mean", 0.0))
                    ratio_d_std = float(update_stats.get("ratio_d_std", 0.0))
                    old_logp_d_mean = float(update_stats.get("old_logp_d_mean", 0.0))
                    new_logp_d_mean = float(update_stats.get("new_logp_d_mean", 0.0))
                    entropy_d_by_can = float(update_stats.get("entropy_d_by_can", 0.0))
                    early_stop_d = int(update_stats.get("early_stop_d", update_early_stop))
                    early_stop_c = int(update_stats.get("early_stop_c", update_early_stop))
                    epochs_ran_d = int(update_stats.get("epochs_ran_d", update_epochs_ran))
                    epochs_ran_c = int(update_stats.get("epochs_ran_c", update_epochs_ran))
                    exec_sample_count = float(update_stats.get("exec_sample_count", 0.0))
                    exec_sample_ratio = float(update_stats.get("exec_sample_ratio", 0.0))
                    skip_update_c_batch_count = int(update_stats.get("skip_update_c_batch_count", 0))

                    if entropy_adapt_enabled:
                        # Keep training on-policy while adapting exploration pressure
                        # through entropy coefficient only (no action forcing).
                        # Use sampled/can-conditioned statistics and keep updates mild.
                        if (
                            sampled_replan_ratio < max(0.02, target_sampled_rr - 0.10)
                            and trigger_given_can < max(0.03, target_trigger_given_can - 0.10)
                        ):
                            agent.entropy_coef_d = min(ent_d_max, agent.entropy_coef_d + ent_step_up)
                        elif invalid_trigger_rate > (target_inv + 0.08):
                            agent.entropy_coef_d = max(ent_d_min, agent.entropy_coef_d - ent_step_down)
                        elif sampled_replan_ratio > (target_sampled_rr + 0.12):
                            agent.entropy_coef_d = max(ent_d_min, agent.entropy_coef_d - ent_step_down)
                        elif trigger_given_can > (target_trigger_given_can + 0.12):
                            agent.entropy_coef_d = max(ent_d_min, agent.entropy_coef_d - 0.5 * ent_step_down)

                        # Keep continuous exploration adaptive as well to avoid premature
                        # collapse to tiny cone radii/angles while preserving stability.
                        if (
                            (sampled_replan_ratio < max(0.02, target_sampled_rr - 0.08))
                            or (trigger_given_can < max(0.03, target_trigger_given_can - 0.08))
                            or (angle_trig_mean > 0.0 and angle_trig_mean < angle_trig_low)
                        ):
                            agent.entropy_coef_c = min(ent_c_max, agent.entropy_coef_c + ent_c_step_up)
                        elif invalid_trigger_rate > (target_inv + 0.08):
                            agent.entropy_coef_c = max(ent_c_min, agent.entropy_coef_c - ent_c_step_down)
                        elif angle_trig_mean > angle_trig_high:
                            agent.entropy_coef_c = max(ent_c_min, agent.entropy_coef_c - 0.5 * ent_c_step_down)
                    else:
                        # Fixed mode requested by ablation: no entropy adaptation.
                        agent.entropy_coef_d = ent_d_fixed
                        agent.entropy_coef_c = ent_c_fixed

                    # Anti-collapse guard: if policy keeps choosing no-replan
                    # while can_replan is high for several updates, inject
                    # exploration pressure by raising entropy floors.
                    if entropy_adapt_enabled and anti_collapse_enabled and (env_step >= anti_collapse_warmup_steps):
                        collapse_like = (
                            (can_replan_ratio >= anti_collapse_can_replan_min)
                            and (sampled_replan_ratio <= anti_collapse_sampled_rr_min)
                            and (trigger_given_can <= anti_collapse_trigger_given_can_min)
                            and (invalid_trigger_rate <= (target_inv + 0.12))
                        )
                        if collapse_like:
                            low_replan_streak += 1
                        else:
                            low_replan_streak = 0

                        if low_replan_streak >= anti_collapse_patience:
                            old_ent_d = float(agent.entropy_coef_d)
                            old_ent_c = float(agent.entropy_coef_c)
                            agent.entropy_coef_d = min(
                                ent_d_max,
                                max(old_ent_d + anti_collapse_ent_d_step, anti_collapse_ent_d_boost),
                            )
                            agent.entropy_coef_c = min(
                                ent_c_max,
                                max(old_ent_c + anti_collapse_ent_c_step, anti_collapse_ent_c_boost),
                            )
                            print(
                                "🛟 Anti-collapse entropy boost | "
                                f"streak={low_replan_streak} | "
                                f"CanRR={can_replan_ratio:.3f} | "
                                f"SampledRR={sampled_replan_ratio:.3f} | "
                                f"Trig|Can={trigger_given_can:.3f} | "
                                f"EntD/EntC: {old_ent_d:.4f}/{old_ent_c:.4f} -> "
                                f"{agent.entropy_coef_d:.4f}/{agent.entropy_coef_c:.4f}"
                            )
                            low_replan_streak = 0

                    logger.log(
                        env_step,
                        reward_mean,
                        avg_reward,
                        r_task_mean,
                        r_reg_mean,
                        r_term_mean,
                        r_replan_pen_mean,
                        med,
                        med_std,
                        emed_paper,
                        emed_paper_std,
                        angle,
                        angle_std,
                        angle_trig_mean,
                        r_reg_trig_mean,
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
                        loss_total,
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
                        early_stop_d,
                        early_stop_c,
                        epochs_ran_d,
                        epochs_ran_c,
                        exec_sample_count,
                        exec_sample_ratio,
                        skip_update_c_batch_count,
                    )
                    elapsed = max(time.perf_counter() - window_start, 1e-6)
                    env_sps = window_env_steps / elapsed
                    dec_sps = window_decisions / elapsed
                    print(
                        f"[EnvStep {env_step}] DecisionStep: {decision_step} | "
                        f"Reward: {reward_mean:.3f} | AvgReward: {avg_reward:.3f} | "
                        f"Reward/decision: {avg_reward_per_step:.3f} | Span: {avg_decision_span:.2f} | "
                        f"Recon/Gap: {reward_recon_per_step:.3f}/{reward_gap_per_step:+.3e} | "
                        f"rTerm/rPen: {r_term_mean:.3f}/{r_replan_pen_mean:.3f} | "
                        f"Goal/InvTerm: {term_goal_rate:.3f}/{term_invalid_rate:.3f} | "
                        f"MED/eMED: {med:.3f}±{med_std:.3f}/{emed_paper:.3f}±{emed_paper_std:.3f} | "
                        f"ReplanRatio: {replan_ratio:.3f} (TriggerRate: {trigger_rate:.3f}) | "
                        f"SampledRR: {sampled_replan_ratio:.3f} | "
                        f"CanRR: {can_replan_ratio:.3f} | Trig|Can: {trigger_given_can:.3f} | "
                        f"InvalidTrig: {invalid_trigger_rate:.3f} | "
                        f"angle: {angle:.2f}±{angle_std:.2f} | "
                        f"angle/rReg(trig): {angle_trig_mean:.2f}/{r_reg_trig_mean:.3f} | "
                        f"h/r(trig): {h_trig_mean:.2f}/{r_trig_mean:.2f} | "
                        f"h/r(inv): {h_inv_mean:.2f}/{r_inv_mean:.2f} | "
                        f"KL/Clip: {approx_kl:.4f}/{clipfrac:.3f} "
                        f"(d={approx_kl_d:.4f}/{clipfrac_d:.3f}, c={approx_kl_c:.4f}/{clipfrac_c:.3f}) | "
                        f"Ent(d/c): {entropy_d:.3f}/{entropy_c:.3f} | "
                        f"Loss(t/ad/ac/v): {loss_total:.3f}/{loss_actor_d:.3f}/{loss_actor_c:.3f}/{loss_critic:.3f} | "
                        f"mu(h/r): {mu_h_mean:.2f}/{mu_r_mean:.2f} | std(h/r): {std_h_mean:.2f}/{std_r_mean:.2f} | "
                        f"mask/value_std: {mask_replan_ratio:.3f}/{value_std:.3f} | "
                        f"UpdEpoch/EarlyStop: {update_epochs_ran}/{update_early_stop} | "
                        f"KLGuard(pre/roll): {kl_precheck_hits}/{kl_rollback_hits} | "
                        f"EntD/EntC: {agent.entropy_coef_d:.4f}/{agent.entropy_coef_c:.4f} | "
                        f"P(replan): {prob_replan_mean:.3f}±{prob_replan_std:.3f} | "
                        f"LogitGap: {logit_gap_mean:.3f} | "
                        f"Adv(all/a0/a1/exec/keep): "
                        f"{adv_mean_all:.3f}/{adv_mean_a0:.3f}/{adv_mean_a1:.3f}/"
                        f"{adv_mean_exec:.3f}/{adv_mean_keep:.3f} | "
                        f"AdvStd(a0/a1): {adv_std_a0:.3f}/{adv_std_a1:.3f} | "
                        f"ratio_d/logp(old->new): {ratio_d_mean:.3f}±{ratio_d_std:.3f}/"
                        f"{old_logp_d_mean:.3f}->{new_logp_d_mean:.3f} | "
                        f"T(action/env/update): {t_action:.2f}/{t_rollout:.2f}/{t_update:.2f}s | "
                        f"Throughput(env/dec): {env_sps:.1f}/{dec_sps:.1f} step/s"
                    )
                    batch_r_task.clear()
                    batch_r_reg.clear()
                    batch_r_term.clear()
                    batch_r_replan_pen.clear()
                    batch_med.clear()
                    batch_emed_paper.clear()
                    batch_angle.clear()
                    batch_angle_trigger.clear()
                    batch_r_reg_trigger.clear()
                    batch_triggered.clear()
                    batch_invalid_trigger.clear()
                    batch_term_goal_rate.clear()
                    batch_term_invalid_rate.clear()
                    batch_can_replan.clear()
                    batch_decision_span.clear()
                    batch_reward_per_step.clear()
                    batch_h_trigger.clear()
                    batch_r_trigger.clear()
                    batch_h_invalid.clear()
                    batch_r_invalid.clear()
                    window_start = time.perf_counter()
                    window_decisions = 0
                    window_env_steps = 0
                    t_action = 0.0
                    t_rollout = 0.0
                    t_update = 0.0
    finally:
        if vec_env is not None:
            vec_env.close()

    if buffer.rewards:
        last_vals = _get_batched_values(agent, state_maps, state_vecs)
        batch_r_task.clear()
        batch_r_reg.clear()
        batch_r_term.clear()
        batch_r_replan_pen.clear()
        batch_med.clear()
        batch_emed_paper.clear()
        batch_angle.clear()
        batch_angle_trigger.clear()
        batch_r_reg_trigger.clear()
        batch_triggered.clear()
        batch_invalid_trigger.clear()
        batch_term_goal_rate.clear()
        batch_term_invalid_rate.clear()
        batch_can_replan.clear()
        batch_decision_span.clear()
        batch_reward_per_step.clear()
        batch_h_trigger.clear()
        batch_r_trigger.clear()
        batch_h_invalid.clear()
        batch_r_invalid.clear()
        agent.update(buffer, last_vals)

    save_model(net, env_step, agent.optimizer, checkpoint_dir)
    np.save("logs/trigger_points.npy", trigger_points)


if __name__ == "__main__":
    main()
