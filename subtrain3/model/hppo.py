import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
import numpy as np


class _ScalarRunningMeanStd:
    def __init__(self, epsilon=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = float(epsilon)

    def update(self, x):
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        if arr.size <= 0:
            return
        batch_mean = float(arr.mean())
        batch_var = float(arr.var())
        batch_count = float(arr.size)
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / max(tot_count, 1e-12)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / max(tot_count, 1e-12)
        new_var = m2 / max(tot_count, 1e-12)
        self.mean = float(new_mean)
        self.var = float(max(new_var, 1e-8))
        self.count = float(tot_count)

    @property
    def std(self):
        return float(np.sqrt(max(self.var, 1e-8)))


class RolloutBuffer:
    def __init__(self):
        self.maps, self.vecs = [], []
        self.a_d, self.a_c = [], []
        self.z_c = []
        self.a_exec = []
        self.can_replan = []
        self.logp_d, self.logp_c = [], []
        self.rewards, self.dones, self.vals = [], [], []
        self.env_ids = []

    def add(
        self,
        m,
        v,
        ad,
        ac,
        r,
        d,
        lpd,
        lpc,
        val,
        a_exec=None,
        zc=None,
        env_id=None,
        can_replan=None,
    ):
        self.maps.append(m); self.vecs.append(v)
        self.a_d.append(ad); self.a_c.append(ac)
        self.z_c.append(None if zc is None else np.asarray(zc, dtype=np.float32))
        self.a_exec.append(int(ad if a_exec is None else a_exec))
        self.can_replan.append(int(1 if (can_replan is None) else can_replan))
        self.rewards.append(r); self.dones.append(d)
        self.logp_d.append(lpd); self.logp_c.append(lpc); self.vals.append(val)
        self.env_ids.append(int(0 if env_id is None else env_id))
        
    def clear(self):
        self.__init__()

class HPPO:
    def __init__(self, net, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net.to(self.device)
        cfg = config["train"]
        base_lr = float(cfg["lr"])
        # Backward-compatible LR knobs:
        # - New preferred keys: lr_actor_d / lr_actor_c / lr_critic
        # - Legacy keys remain valid: discrete_lr / critic_lr / continuous_mu_lr / continuous_logstd_lr
        lr_actor_d = float(cfg.get("lr_actor_d", cfg.get("discrete_lr", base_lr)))
        lr_actor_c = float(cfg.get("lr_actor_c", cfg.get("continuous_mu_lr", base_lr)))
        lr_critic = float(cfg.get("lr_critic", cfg.get("critic_lr", base_lr)))

        # Canonical key: lr_actor_c. Legacy continuous_mu_lr is fallback only.
        cont_mu_lr = float(lr_actor_c)
        cont_logstd_lr = float(cfg.get("continuous_logstd_lr", cont_mu_lr))
        shared_policy_lr = float(cfg.get("shared_policy_lr", base_lr))
        cnn_lr = float(cfg.get("cnn_lr", shared_policy_lr))
        value_encoder_lr = float(cfg.get("value_encoder_lr", lr_critic))
        critic_head_lr = float(cfg.get("critic_head_lr", lr_critic))

        # Explicit module groups so lr_actor_d/lr_actor_c/lr_critic are effective.
        cnn_params = list(self.net.cnn.parameters())
        policy_params = list(self.net.policy_encoder.parameters())
        actor_d_params = list(self.net.actor_discrete.parameters())
        actor_c_mu_params = list(self.net.actor_continuous_mu.parameters())
        actor_c_std_params = [self.net.actor_continuous_logstd]
        value_encoder_params = list(self.net.value_encoder.parameters())
        critic_params = list(self.net.critic.parameters())

        covered = set()
        for group in (
            cnn_params,
            policy_params,
            actor_d_params,
            actor_c_mu_params,
            actor_c_std_params,
            value_encoder_params,
            critic_params,
        ):
            for p in group:
                covered.add(id(p))
        extra_params = [p for p in self.net.parameters() if id(p) not in covered]

        param_groups = [
            {"params": cnn_params, "lr": cnn_lr},
            {"params": policy_params, "lr": shared_policy_lr},
            {"params": actor_d_params, "lr": lr_actor_d},
            {"params": actor_c_mu_params, "lr": cont_mu_lr},
            {"params": actor_c_std_params, "lr": cont_logstd_lr},
            {"params": value_encoder_params, "lr": value_encoder_lr},
            {"params": critic_params, "lr": critic_head_lr},
            {"params": extra_params, "lr": base_lr},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        self.optimizer = torch.optim.Adam(param_groups, eps=1e-5)
        self.gamma = cfg["gamma"]
        self.lam = cfg["gae_lambda"]
        self.clip = cfg["clip_ratio"]
        self.epochs = cfg["ppo_epochs"]
        self.mini_batch_size = int(cfg.get("mini_batch_size", max(256, cfg.get("batch_size", 2048) // 2)))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.continuous_policy_coef = float(cfg.get("continuous_policy_coef", 1.0))
        self.entropy_coef_d = float(cfg.get("entropy_coef_d", 0.03))
        self.entropy_coef_c = float(cfg.get("entropy_coef_c", 0.003))
        self.action_squash_eps = float(cfg.get("action_squash_eps", 1e-6))
        # Continuous action bounds for intention-domain parameters.
        self._action_low = torch.as_tensor([0.5, 0.1], dtype=torch.float32, device=self.device)
        self._action_span = torch.as_tensor([4.5, 3.4], dtype=torch.float32, device=self.device)
        self.target_kl = float(cfg.get("target_kl", 0.0))
        # Allow separate KL limits for discrete/continuous branches.
        self.target_kl_d = float(cfg.get("target_kl_d", self.target_kl))
        self.target_kl_c = float(cfg.get("target_kl_c", self.target_kl))
        self.kl_precheck_enabled = bool(cfg.get("kl_precheck_enabled", True))
        self.kl_guard_enabled = bool(cfg.get("kl_guard_enabled", True))
        self.kl_hard_stop_mult = float(max(1.0, cfg.get("kl_hard_stop_mult", 2.0)))
        self.kl_rollback_enabled = bool(cfg.get("kl_rollback_enabled", True))
        # If enabled, rollback restores model + optimizer + scaler states.
        self.kl_rollback_full_state = bool(cfg.get("kl_rollback_full_state", True))
        self.grad_clip_norm = float(cfg.get("grad_clip_norm", 0.5))
        self.value_norm = bool(cfg.get("value_norm", False))
        self.value_norm_eps = float(cfg.get("value_norm_eps", 1e-4))
        self.value_rms = _ScalarRunningMeanStd(epsilon=self.value_norm_eps)
        self.amp_enabled = bool(cfg.get("use_amp", True)) and (self.device.type == "cuda")
        amp_dtype = str(cfg.get("amp_dtype", "float16")).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype in {"bf16", "bfloat16"} else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16)
        )
        # Optional oracle imitation auxiliary (disabled by default).
        self.oracle_bc_enabled = bool(cfg.get("oracle_bc_enabled", False))
        self.oracle_bc_d_coef_start = float(cfg.get("oracle_bc_d_coef_start", 0.0))
        self.oracle_bc_d_coef_end = float(cfg.get("oracle_bc_d_coef_end", self.oracle_bc_d_coef_start))
        self.oracle_bc_c_coef_start = float(cfg.get("oracle_bc_c_coef_start", 0.0))
        self.oracle_bc_c_coef_end = float(cfg.get("oracle_bc_c_coef_end", self.oracle_bc_c_coef_start))
        self.oracle_bc_decay_steps = int(max(1, cfg.get("oracle_bc_decay_steps", 1)))
        self.oracle_bc_batch_size = int(max(1, cfg.get("oracle_bc_batch_size", self.mini_batch_size)))
        self.oracle_bc_dataset_npz = str(cfg.get("oracle_bc_dataset_npz", "")).strip()
        self.oracle_bc_use_oracle_replan_only = bool(cfg.get("oracle_bc_use_oracle_replan_only", True))
        self._oracle_state_map = None
        self._oracle_state_vec = None
        self._oracle_a = None
        self._oracle_h = None
        self._oracle_r = None
        self._oracle_size = 0
        if self.oracle_bc_enabled:
            if self.oracle_bc_dataset_npz == "":
                raise RuntimeError(
                    "oracle_bc_enabled=True but train.oracle_bc_dataset_npz is empty."
                )
            data = np.load(self.oracle_bc_dataset_npz)
            required = ["state_map", "state_vec", "oracle_a", "oracle_h", "oracle_r"]
            miss = [k for k in required if k not in data]
            if miss:
                raise RuntimeError(
                    f"oracle BC dataset missing keys: {miss} | file={self.oracle_bc_dataset_npz}"
                )
            sm = np.asarray(data["state_map"], dtype=np.float32)
            sv = np.asarray(data["state_vec"], dtype=np.float32)
            oa = np.asarray(data["oracle_a"], dtype=np.float32).reshape(-1)
            oh = np.asarray(data["oracle_h"], dtype=np.float32).reshape(-1)
            orr = np.asarray(data["oracle_r"], dtype=np.float32).reshape(-1)
            n = int(min(len(sm), len(sv), len(oa), len(oh), len(orr)))
            if n <= 0:
                raise RuntimeError(f"oracle BC dataset has zero usable samples: {self.oracle_bc_dataset_npz}")
            self._oracle_state_map = torch.as_tensor(sm[:n], dtype=torch.float32, device=self.device)
            self._oracle_state_vec = torch.as_tensor(sv[:n], dtype=torch.float32, device=self.device)
            self._oracle_a = torch.as_tensor(oa[:n], dtype=torch.float32, device=self.device)
            self._oracle_h = torch.as_tensor(oh[:n], dtype=torch.float32, device=self.device)
            self._oracle_r = torch.as_tensor(orr[:n], dtype=torch.float32, device=self.device)
            self._oracle_size = int(n)

    def _oracle_bc_coefs(self, global_step):
        if not self.oracle_bc_enabled:
            return 0.0, 0.0
        step = int(max(0, 0 if global_step is None else global_step))
        t = min(1.0, float(step) / float(max(1, self.oracle_bc_decay_steps)))
        coef_d = (1.0 - t) * float(self.oracle_bc_d_coef_start) + t * float(self.oracle_bc_d_coef_end)
        coef_c = (1.0 - t) * float(self.oracle_bc_c_coef_start) + t * float(self.oracle_bc_c_coef_end)
        return float(coef_d), float(coef_c)

    def _oracle_sample_indices(self, batch_size):
        if self._oracle_size <= 0:
            return None
        bs = int(max(1, min(int(batch_size), self._oracle_size)))
        return torch.randint(0, self._oracle_size, (bs,), device=self.device)

    @staticmethod
    def _safe_mean(xs, default=0.0):
        if len(xs) <= 0:
            return float(default)
        return float(np.mean(xs))

    def _kl_over_limit(self, kl_d, kl_c, mult=1.0):
        kd = float(kl_d.item()) if torch.is_tensor(kl_d) else float(kl_d)
        kc = float(kl_c.item()) if torch.is_tensor(kl_c) else float(kl_c)
        hit_d = (self.target_kl_d > 0.0) and (kd > (self.target_kl_d * float(mult)))
        hit_c = (self.target_kl_c > 0.0) and (kc > (self.target_kl_c * float(mult)))
        return bool(hit_d or hit_c)

    def _bounds_like(self, ref):
        low = self._action_low.to(device=ref.device, dtype=ref.dtype)
        span = self._action_span.to(device=ref.device, dtype=ref.dtype)
        return low, span

    @staticmethod
    def _logit(x):
        return torch.log(x) - torch.log1p(-x)

    def latent_to_action(self, z):
        low, span = self._bounds_like(z)
        return low + span * torch.sigmoid(z)

    def _action_to_latent(self, action):
        low, span = self._bounds_like(action)
        eps = float(self.action_squash_eps)
        unit = torch.clamp((action - low) / span, eps, 1.0 - eps)
        z = self._logit(unit)
        return z, unit

    def bounded_continuous_log_prob(self, mu_raw, std, action):
        z, unit = self._action_to_latent(action)
        return self.bounded_continuous_log_prob_from_latent(mu_raw, std, z, unit=unit)

    def bounded_continuous_log_prob_from_latent(self, mu_raw, std, z, unit=None):
        mu_f = mu_raw.float()
        std_f = torch.clamp(std.float(), min=1e-6)
        z_f = z.float()
        base = Normal(mu_f, std_f)
        if unit is None:
            unit = torch.clamp(
                torch.sigmoid(z_f),
                float(self.action_squash_eps),
                1.0 - float(self.action_squash_eps),
            )
        else:
            unit = unit.float()
        _, span = self._bounds_like(z_f)
        span = span.float()
        log_det = torch.log(span) + torch.log(unit) + torch.log1p(-unit)
        logp = (base.log_prob(z_f) - log_det).sum(-1)
        return logp

    def sample_bounded_continuous(self, mu_raw, std, deterministic=False):
        mu_f = mu_raw.float()
        std_f = torch.clamp(std.float(), min=1e-6)
        base = Normal(mu_f, std_f)
        if deterministic:
            z = mu_f
        else:
            z = base.sample()
        unit = torch.clamp(
            torch.sigmoid(z),
            float(self.action_squash_eps),
            1.0 - float(self.action_squash_eps),
        )
        low, span = self._bounds_like(z)
        action = low + span * unit
        logp = self.bounded_continuous_log_prob_from_latent(mu_raw, std, z, unit=unit)
        return action, logp, base, z

    def get_action(self, local_map, vec_state):
        with torch.no_grad():
            local_map = local_map.to(self.device)
            vec_state = vec_state.to(self.device)
            logits, mu_raw, std, val = self.net(local_map, vec_state)
            
            dist_d = Categorical(logits=logits)
            a_d = dist_d.sample()
            a_c, logp_c, _, _ = self.sample_bounded_continuous(mu_raw, std, deterministic=False)

        return (
            int(a_d.item()),
            a_c.squeeze(0).cpu().numpy(),
            float(dist_d.log_prob(a_d).item()),
            float(logp_c.item()),
            float(val.item()),
        )

    def update(self, buffer, last_vals, global_step=None):
        if len(buffer.rewards) <= 0:
            return {
                "loss": 0.0,
                "loss_actor_d": 0.0,
                "loss_actor_c": 0.0,
                "loss_critic": 0.0,
                "entropy_d": 0.0,
                "entropy_c": 0.0,
                "approx_kl": 0.0,
                "approx_kl_d": 0.0,
                "approx_kl_c": 0.0,
                "clipfrac": 0.0,
                "clipfrac_d": 0.0,
                "clipfrac_c": 0.0,
                "mu_h_mean": 0.0,
                "mu_r_mean": 0.0,
                "std_h_mean": 0.0,
                "std_r_mean": 0.0,
                "mask_replan_ratio": 0.0,
                "mask_can_replan_ratio": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
                "oracle_recall": 0.0,
                "oracle_false_positive_rate": 0.0,
                "oracle_precision": 0.0,
                "bc_loss_d": 0.0,
                "bc_loss_c": 0.0,
                "exec_sample_count": 0.0,
                "exec_sample_ratio": 0.0,
                "skip_update_c_batch_count": 0.0,
            }

        maps = torch.as_tensor(np.asarray(buffer.maps), dtype=torch.float32, device=self.device)
        vecs = torch.as_tensor(np.asarray(buffer.vecs), dtype=torch.float32, device=self.device)
        a_d = torch.as_tensor(buffer.a_d, dtype=torch.long, device=self.device)
        a_exec_src = buffer.a_exec if len(buffer.a_exec) == len(buffer.a_d) else buffer.a_d
        a_exec = torch.as_tensor(a_exec_src, dtype=torch.long, device=self.device)
        can_replan_src = (
            buffer.can_replan
            if len(buffer.can_replan) == len(buffer.a_d)
            else [1] * len(buffer.a_d)
        )
        can_replan = torch.as_tensor(can_replan_src, dtype=torch.float32, device=self.device)
        a_c = torch.as_tensor(np.asarray(buffer.a_c), dtype=torch.float32, device=self.device)
        # Strict consistency: bounded-action PPO must use latent samples z_c that
        # generated executed actions, otherwise log-prob semantics drift.
        has_len_match = (len(buffer.z_c) == len(buffer.a_c)) and (len(buffer.z_c) > 0)
        has_no_none = has_len_match and all(z is not None for z in buffer.z_c)
        if not (has_len_match and has_no_none):
            none_count = int(sum(z is None for z in buffer.z_c)) if len(buffer.z_c) > 0 else 0
            raise RuntimeError(
                "RolloutBuffer latent mismatch: require non-None z_c for every a_c entry. "
                f"len(z_c)={len(buffer.z_c)}, len(a_c)={len(buffer.a_c)}, none_count={none_count}"
            )
        z_c = torch.as_tensor(np.asarray(buffer.z_c), dtype=torch.float32, device=self.device)
        old_lp_d = torch.as_tensor(buffer.logp_d, dtype=torch.float32, device=self.device)
        old_lp_c = torch.as_tensor(buffer.logp_c, dtype=torch.float32, device=self.device)
        vals = np.asarray(buffer.vals, dtype=np.float32)
        if len(buffer.env_ids) not in (0, len(buffer.rewards)):
            raise RuntimeError(
                "RolloutBuffer env_ids length mismatch: "
                f"len(env_ids)={len(buffer.env_ids)}, len(rewards)={len(buffer.rewards)}"
            )
        if len(buffer.env_ids) == len(buffer.rewards):
            env_ids = np.asarray(buffer.env_ids, dtype=np.int64)
        else:
            # Backward-compatible fallback for old rollouts.
            env_ids = np.zeros((len(buffer.rewards),), dtype=np.int64)

        # Build per-env bootstrap values from current states at rollout tail.
        # Accept scalar / list[np.ndarray] / dict for compatibility with scripts.
        last_val_default = 0.0
        last_val_by_env = {}
        last_vals_arr = None
        if isinstance(last_vals, dict):
            for k, v in last_vals.items():
                try:
                    last_val_by_env[int(k)] = float(v)
                except Exception:
                    continue
        elif last_vals is not None:
            arr = np.asarray(last_vals, dtype=np.float32)
            if arr.ndim == 0:
                last_val_default = float(arr.item())
            else:
                last_vals_arr = arr.reshape(-1)

        def _tail_bootstrap_value(eid):
            env_id = int(eid)
            if (last_vals_arr is not None) and (0 <= env_id < int(last_vals_arr.size)):
                return float(last_vals_arr[env_id])
            if env_id in last_val_by_env:
                return float(last_val_by_env[env_id])
            return float(last_val_default)

        maps = torch.nan_to_num(maps, nan=0.0, posinf=1.0, neginf=0.0)
        vecs = torch.nan_to_num(vecs, nan=0.0, posinf=10.0, neginf=-10.0)
        a_c = torch.nan_to_num(a_c, nan=1.0, posinf=5.0, neginf=0.1)
        old_lp_d = torch.nan_to_num(old_lp_d, nan=0.0, posinf=20.0, neginf=-20.0)
        old_lp_c = torch.nan_to_num(old_lp_c, nan=0.0, posinf=20.0, neginf=-20.0)

        # Compute GAE per environment trajectory (avoid cross-env contamination
        # in flattened vec-env rollout buffers).
        rewards = np.asarray(buffer.rewards, dtype=np.float32)
        dones = np.asarray(buffer.dones, dtype=np.float32)
        if vals.shape[0] != rewards.shape[0]:
            raise RuntimeError(
                "RolloutBuffer value/reward length mismatch: "
                f"len(vals)={vals.shape[0]}, len(rewards)={rewards.shape[0]}"
            )
        value_scale = float(max(self.value_rms.std, 1e-6)) if self.value_norm else 1.0
        vals_un = vals * value_scale
        advs = np.zeros_like(rewards, dtype=np.float32)
        if rewards.size > 0:
            for eid in np.unique(env_ids):
                idxs = np.where(env_ids == int(eid))[0]
                if idxs.size <= 0:
                    continue
                tail_idx = int(idxs[-1])
                if float(dones[tail_idx]) > 0.5:
                    next_value = 0.0
                else:
                    next_value = float(_tail_bootstrap_value(eid) * value_scale)
                last_gae = 0.0
                for t in idxs[::-1]:
                    nonterminal = 1.0 - float(dones[t])
                    delta = float(rewards[t]) + (self.gamma * next_value * nonterminal) - float(vals_un[t])
                    last_gae = delta + (self.gamma * self.lam * nonterminal * last_gae)
                    advs[t] = float(last_gae)
                    next_value = float(vals_un[t])

        returns_un = advs + vals_un
        if self.value_norm:
            self.value_rms.update(returns_un)
            target_scale = float(max(self.value_rms.std, 1e-6))
            targets_np = returns_un / target_scale
        else:
            targets_np = returns_un

        advs = torch.as_tensor(advs, dtype=torch.float32, device=self.device)
        targets = torch.as_tensor(targets_np, dtype=torch.float32, device=self.device)
        if advs.numel() > 1:
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        else:
            advs = advs * 0.0
        advs = torch.nan_to_num(advs, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=1e3, neginf=-1e3)

        n = int(maps.shape[0])
        if n <= 0:
            buffer.clear()
            return {
                "loss": 0.0,
                "loss_actor_d": 0.0,
                "loss_actor_c": 0.0,
                "loss_critic": 0.0,
                "entropy_d": 0.0,
                "entropy_c": 0.0,
                "approx_kl": 0.0,
                "approx_kl_d": 0.0,
                "approx_kl_c": 0.0,
                "clipfrac": 0.0,
                "clipfrac_d": 0.0,
                "clipfrac_c": 0.0,
                "mu_h_mean": 0.0,
                "mu_r_mean": 0.0,
                "std_h_mean": 0.0,
                "std_r_mean": 0.0,
                "mask_replan_ratio": 0.0,
                "mask_can_replan_ratio": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
                "oracle_recall": 0.0,
                "oracle_false_positive_rate": 0.0,
                "oracle_precision": 0.0,
                "bc_loss_d": 0.0,
                "bc_loss_c": 0.0,
                "exec_sample_count": 0.0,
                "exec_sample_ratio": 0.0,
                "skip_update_c_batch_count": 0.0,
            }
        mb = int(max(1, min(self.mini_batch_size, n)))
        stats = {
            "loss": [],
            "loss_actor_d": [],
            "loss_actor_c": [],
            "loss_critic": [],
            "entropy_d": [],
            "entropy_c": [],
            "approx_kl": [],
            "approx_kl_d": [],
            "approx_kl_c": [],
            "clipfrac": [],
            "clipfrac_d": [],
            "clipfrac_c": [],
            "mu_h_mean": [],
            "mu_r_mean": [],
            "std_h_mean": [],
            "std_r_mean": [],
            "mask_replan_ratio": [],
            "mask_can_replan_ratio": [],
            "oracle_recall": [],
            "oracle_false_positive_rate": [],
            "oracle_precision": [],
            "bc_loss_d": [],
            "bc_loss_c": [],
            "exec_sample_count": [],
            "exec_sample_ratio": [],
        }
        early_stop = False
        kl_precheck_hits = 0
        kl_rollback_hits = 0
        skip_update_c_batch_count = 0
        epochs_ran = 0
        for _ in range(self.epochs):
            epochs_ran += 1
            if n > 1:
                perm = torch.randperm(n, device=self.device)
            else:
                perm = torch.arange(n, device=self.device)

            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                maps_b = maps[idx]
                vecs_b = vecs[idx]
                a_d_b = a_d[idx]
                a_exec_b = a_exec[idx]
                can_replan_b = can_replan[idx]
                a_c_b = a_c[idx]
                z_c_b = z_c[idx]
                old_lp_d_b = old_lp_d[idx]
                old_lp_c_b = old_lp_c[idx]
                advs_b = advs[idx]
                targets_b = targets[idx]

                with torch.cuda.amp.autocast(enabled=self.amp_enabled, dtype=self.amp_dtype):
                    logits, mu_raw, std, v = self.net(maps_b, vecs_b)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    mu_raw = torch.nan_to_num(mu_raw, nan=0.0, posinf=20.0, neginf=-20.0)
                    std = torch.nan_to_num(std, nan=0.2, posinf=2.0, neginf=1e-3)
                    v = torch.nan_to_num(v, nan=0.0, posinf=1e3, neginf=-1e3)

                    dist_d = Categorical(logits=logits)
                    new_lp_d = dist_d.log_prob(a_d_b)

                    new_lp_c = self.bounded_continuous_log_prob_from_latent(mu_raw, std, z_c_b)
                    mu = self.latent_to_action(mu_raw)
                    _, span = self._bounds_like(mu_raw)
                    u_mu = torch.sigmoid(mu_raw)
                    std_action = std * span * u_mu * (1.0 - u_mu)

                    # Continuous branch should only optimize where replanning
                    # was actually executed (post can_replan gate), not merely sampled.
                    mask_exec = (a_exec_b == 1).float()
                    mask_exec_den = mask_exec.sum() + 1e-8
                    has_mask_exec = float(mask_exec.sum().item()) > 0.0
                    # Discrete branch should optimize only when replanning is feasible.
                    mask_can = (can_replan_b > 0.5).float()
                    mask_can_den = mask_can.sum() + 1e-8
                    has_mask_can = float(mask_can.sum().item()) > 0.0

                    ratio_d = torch.exp(torch.clamp(new_lp_d - old_lp_d_b, -20.0, 20.0))
                    ratio_d = torch.nan_to_num(ratio_d, nan=1.0, posinf=10.0, neginf=0.0)
                    surr1_d = ratio_d * advs_b
                    surr2_d = torch.clamp(ratio_d, 1 - self.clip, 1 + self.clip) * advs_b
                    if has_mask_can:
                        surr_d = torch.min(surr1_d, surr2_d)
                        loss_actor_d = -((surr_d * mask_can).sum() / mask_can_den)
                        approx_kl_d = ((old_lp_d_b - new_lp_d) * mask_can).sum() / mask_can_den
                        clipfrac_d = (
                            (((ratio_d - 1.0).abs() > self.clip).float() * mask_can).sum() / mask_can_den
                        )
                    else:
                        loss_actor_d = torch.zeros((), device=self.device)
                        approx_kl_d = torch.zeros((), device=self.device)
                        clipfrac_d = torch.zeros((), device=self.device)

                    if has_mask_exec:
                        ratio_c = torch.exp(torch.clamp(new_lp_c - old_lp_c_b, -20.0, 20.0))
                        ratio_c = torch.nan_to_num(ratio_c, nan=1.0, posinf=10.0, neginf=0.0)
                        surr1_c = ratio_c * advs_b
                        surr2_c = torch.clamp(ratio_c, 1 - self.clip, 1 + self.clip) * advs_b
                        surr_c = torch.min(surr1_c, surr2_c)
                        loss_actor_c = -self.continuous_policy_coef * ((surr_c * mask_exec).sum() / mask_exec_den)
                        approx_kl_c = ((old_lp_c_b - new_lp_c) * mask_exec).sum() / mask_exec_den
                        clipfrac_c = ((((ratio_c - 1.0).abs() > self.clip).float() * mask_exec).sum() / mask_exec_den)
                    else:
                        loss_actor_c = torch.zeros((), device=self.device)
                        approx_kl_c = torch.zeros((), device=self.device)
                        clipfrac_c = torch.zeros((), device=self.device)
                        skip_update_c_batch_count += 1

                    loss_actor = loss_actor_d + loss_actor_c

                    loss_critic = nn.MSELoss()(v.squeeze(-1), targets_b)
                    if has_mask_can:
                        entropy_d = (dist_d.entropy() * mask_can).sum() / mask_can_den
                    else:
                        entropy_d = torch.zeros((), device=self.device)
                    dist_c_latent = Normal(mu_raw, std)
                    if has_mask_exec:
                        entropy_c = (dist_c_latent.entropy().sum(-1) * mask_exec).sum() / mask_exec_den
                    else:
                        entropy_c = torch.zeros((), device=self.device)
                    approx_kl = torch.maximum(approx_kl_d, approx_kl_c)
                    clipfrac = torch.maximum(clipfrac_d, clipfrac_c)

                    # Optional oracle imitation auxiliary (offline dataset).
                    bc_loss_d = torch.zeros((), device=self.device)
                    bc_loss_c = torch.zeros((), device=self.device)
                    oracle_recall = torch.zeros((), device=self.device)
                    oracle_fpr = torch.zeros((), device=self.device)
                    oracle_precision = torch.zeros((), device=self.device)
                    coef_d, coef_c = self._oracle_bc_coefs(global_step)
                    if self.oracle_bc_enabled and self._oracle_size > 0:
                        oidx = self._oracle_sample_indices(
                            batch_size=min(self.oracle_bc_batch_size, int(idx.numel()))
                        )
                        if oidx is not None and int(oidx.numel()) > 0:
                            om = self._oracle_state_map[oidx]
                            ov = self._oracle_state_vec[oidx]
                            oa = self._oracle_a[oidx]
                            oh = self._oracle_h[oidx]
                            orr = self._oracle_r[oidx]
                            logits_o, mu_raw_o, _, _ = self.net(om, ov)
                            logit_gap_o = logits_o[:, 1] - logits_o[:, 0]
                            probs_o = torch.sigmoid(logit_gap_o)
                            bc_loss_d = F.binary_cross_entropy_with_logits(logit_gap_o, oa)
                            pred_replan = (probs_o >= 0.5).float()
                            tp = (pred_replan * oa).sum()
                            fn = ((1.0 - pred_replan) * oa).sum()
                            fp = (pred_replan * (1.0 - oa)).sum()
                            oracle_recall = tp / (tp + fn + 1e-8)
                            oracle_fpr = fp / ((1.0 - oa).sum() + 1e-8)
                            oracle_precision = tp / (tp + fp + 1e-8)
                            hr_pred = self.latent_to_action(mu_raw_o)
                            if self.oracle_bc_use_oracle_replan_only:
                                mask_or = (oa > 0.5)
                            else:
                                mask_or = torch.ones_like(oa, dtype=torch.bool)
                            if bool(mask_or.any().item()):
                                bc_loss_c = (
                                    F.smooth_l1_loss(hr_pred[mask_or, 0], oh[mask_or])
                                    + F.smooth_l1_loss(hr_pred[mask_or, 1], orr[mask_or])
                                )

                    loss = (
                        loss_actor
                        + self.value_coef * loss_critic
                        - self.entropy_coef_d * entropy_d
                        - self.entropy_coef_c * entropy_c
                        + float(coef_d) * bc_loss_d
                        + float(coef_c) * bc_loss_c
                    )

                # Guard 1: stop before optimizer.step() if KL is already over threshold.
                if self.kl_precheck_enabled and self._kl_over_limit(approx_kl_d, approx_kl_c, mult=1.0):
                    kl_precheck_hits += 1
                    stats["loss"].append(float(loss.item()))
                    stats["loss_actor_d"].append(float(loss_actor_d.item()))
                    stats["loss_actor_c"].append(float(loss_actor_c.item()))
                    stats["loss_critic"].append(float(loss_critic.item()))
                    stats["entropy_d"].append(float(entropy_d.item()))
                    stats["entropy_c"].append(float(entropy_c.item()))
                    stats["approx_kl"].append(float(approx_kl.item()))
                    stats["approx_kl_d"].append(float(approx_kl_d.item()))
                    stats["approx_kl_c"].append(float(approx_kl_c.item()))
                    stats["clipfrac"].append(float(clipfrac.item()))
                    stats["clipfrac_d"].append(float(clipfrac_d.item()))
                    stats["clipfrac_c"].append(float(clipfrac_c.item()))
                    stats["mu_h_mean"].append(float(mu[:, 0].mean().item()))
                    stats["mu_r_mean"].append(float(mu[:, 1].mean().item()))
                    stats["std_h_mean"].append(float(std_action[:, 0].mean().item()))
                    stats["std_r_mean"].append(float(std_action[:, 1].mean().item()))
                    stats["mask_replan_ratio"].append(float(mask_exec.mean().item()))
                    stats["mask_can_replan_ratio"].append(float(mask_can.mean().item()))
                    stats["oracle_recall"].append(float(oracle_recall.item()))
                    stats["oracle_false_positive_rate"].append(float(oracle_fpr.item()))
                    stats["oracle_precision"].append(float(oracle_precision.item()))
                    stats["bc_loss_d"].append(float(bc_loss_d.item()))
                    stats["bc_loss_c"].append(float(bc_loss_c.item()))
                    stats["exec_sample_count"].append(float(mask_exec.sum().item()))
                    stats["exec_sample_ratio"].append(float(mask_exec.mean().item()))
                    early_stop = True
                    break

                model_snapshot = None
                optimizer_snapshot = None
                scaler_snapshot = None
                if (
                    ((self.target_kl_d > 0.0) or (self.target_kl_c > 0.0))
                    and self.kl_guard_enabled
                    and self.kl_rollback_enabled
                ):
                    model_snapshot = {
                        k: v.detach().cpu().clone()
                        for k, v in self.net.state_dict().items()
                    }
                    if self.kl_rollback_full_state:
                        optimizer_snapshot = copy.deepcopy(self.optimizer.state_dict())
                        if self.scaler.is_enabled():
                            scaler_snapshot = copy.deepcopy(self.scaler.state_dict())

                self.optimizer.zero_grad(set_to_none=True)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=self.grad_clip_norm)
                    self.optimizer.step()

                # Guard 2: verify KL after step; rollback this minibatch update if it
                # overshoots the hard threshold.
                if ((self.target_kl_d > 0.0) or (self.target_kl_c > 0.0)) and self.kl_guard_enabled:
                    with torch.no_grad():
                        logits_post, mu_raw_post, std_post, _ = self.net(maps_b, vecs_b)
                        logits_post = torch.nan_to_num(logits_post, nan=0.0, posinf=20.0, neginf=-20.0)
                        mu_raw_post = torch.nan_to_num(mu_raw_post, nan=0.0, posinf=20.0, neginf=-20.0)
                        std_post = torch.nan_to_num(std_post, nan=0.2, posinf=2.0, neginf=1e-3)
                        post_lp_d = Categorical(logits=logits_post).log_prob(a_d_b)
                        post_lp_c = self.bounded_continuous_log_prob_from_latent(
                            mu_raw_post, std_post, z_c_b
                        )
                        if has_mask_can:
                            post_kl_d = ((old_lp_d_b - post_lp_d) * mask_can).sum() / mask_can_den
                        else:
                            post_kl_d = torch.zeros((), device=self.device)
                        if has_mask_exec:
                            post_kl_c = ((old_lp_c_b - post_lp_c) * mask_exec).sum() / mask_exec_den
                        else:
                            post_kl_c = torch.zeros((), device=self.device)
                        post_kl = torch.maximum(post_kl_d, post_kl_c)
                    approx_kl = post_kl
                    approx_kl_d = post_kl_d
                    approx_kl_c = post_kl_c
                    if self._kl_over_limit(post_kl_d, post_kl_c, mult=self.kl_hard_stop_mult):
                        kl_rollback_hits += 1
                        if model_snapshot is not None:
                            self.net.load_state_dict(model_snapshot)
                            if self.kl_rollback_full_state and (optimizer_snapshot is not None):
                                self.optimizer.load_state_dict(optimizer_snapshot)
                                if self.scaler.is_enabled() and (scaler_snapshot is not None):
                                    self.scaler.load_state_dict(scaler_snapshot)
                            self.optimizer.zero_grad(set_to_none=True)
                        early_stop = True

                stats["loss"].append(float(loss.item()))
                stats["loss_actor_d"].append(float(loss_actor_d.item()))
                stats["loss_actor_c"].append(float(loss_actor_c.item()))
                stats["loss_critic"].append(float(loss_critic.item()))
                stats["entropy_d"].append(float(entropy_d.item()))
                stats["entropy_c"].append(float(entropy_c.item()))
                stats["approx_kl"].append(float(approx_kl.item()))
                stats["approx_kl_d"].append(float(approx_kl_d.item()))
                stats["approx_kl_c"].append(float(approx_kl_c.item()))
                stats["clipfrac"].append(float(clipfrac.item()))
                stats["clipfrac_d"].append(float(clipfrac_d.item()))
                stats["clipfrac_c"].append(float(clipfrac_c.item()))
                stats["mu_h_mean"].append(float(mu[:, 0].mean().item()))
                stats["mu_r_mean"].append(float(mu[:, 1].mean().item()))
                stats["std_h_mean"].append(float(std_action[:, 0].mean().item()))
                stats["std_r_mean"].append(float(std_action[:, 1].mean().item()))
                stats["mask_replan_ratio"].append(float(mask_exec.mean().item()))
                stats["mask_can_replan_ratio"].append(float(mask_can.mean().item()))
                stats["oracle_recall"].append(float(oracle_recall.item()))
                stats["oracle_false_positive_rate"].append(float(oracle_fpr.item()))
                stats["oracle_precision"].append(float(oracle_precision.item()))
                stats["bc_loss_d"].append(float(bc_loss_d.item()))
                stats["bc_loss_c"].append(float(bc_loss_c.item()))
                stats["exec_sample_count"].append(float(mask_exec.sum().item()))
                stats["exec_sample_ratio"].append(float(mask_exec.mean().item()))

                if self._kl_over_limit(approx_kl_d, approx_kl_c, mult=1.0):
                    early_stop = True
                    break
            if early_stop:
                break

        buffer.clear()
        return {
            "loss": self._safe_mean(stats["loss"]),
            "loss_actor_d": self._safe_mean(stats["loss_actor_d"]),
            "loss_actor_c": self._safe_mean(stats["loss_actor_c"]),
            "loss_critic": self._safe_mean(stats["loss_critic"]),
            "entropy_d": self._safe_mean(stats["entropy_d"]),
            "entropy_c": self._safe_mean(stats["entropy_c"]),
            "approx_kl": self._safe_mean(stats["approx_kl"]),
            "approx_kl_d": self._safe_mean(stats["approx_kl_d"]),
            "approx_kl_c": self._safe_mean(stats["approx_kl_c"]),
            "clipfrac": self._safe_mean(stats["clipfrac"]),
            "clipfrac_d": self._safe_mean(stats["clipfrac_d"]),
            "clipfrac_c": self._safe_mean(stats["clipfrac_c"]),
            "mu_h_mean": self._safe_mean(stats["mu_h_mean"]),
            "mu_r_mean": self._safe_mean(stats["mu_r_mean"]),
            "std_h_mean": self._safe_mean(stats["std_h_mean"]),
            "std_r_mean": self._safe_mean(stats["std_r_mean"]),
            "mask_replan_ratio": self._safe_mean(stats["mask_replan_ratio"]),
            "mask_can_replan_ratio": self._safe_mean(stats["mask_can_replan_ratio"]),
            "value_std": float(self.value_rms.std),
            "epochs_ran": int(epochs_ran),
            "early_stop": int(1 if early_stop else 0),
            "kl_precheck_hits": int(kl_precheck_hits),
            "kl_rollback_hits": int(kl_rollback_hits),
            "oracle_recall": self._safe_mean(stats["oracle_recall"]),
            "oracle_false_positive_rate": self._safe_mean(stats["oracle_false_positive_rate"]),
            "oracle_precision": self._safe_mean(stats["oracle_precision"]),
            "bc_loss_d": self._safe_mean(stats["bc_loss_d"]),
            "bc_loss_c": self._safe_mean(stats["bc_loss_c"]),
            "exec_sample_count": self._safe_mean(stats["exec_sample_count"]),
            "exec_sample_ratio": self._safe_mean(stats["exec_sample_ratio"]),
            "skip_update_c_batch_count": int(skip_update_c_batch_count),
        }
