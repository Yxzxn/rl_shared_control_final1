import torch
import torch.nn as nn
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
        self.a_exec = []
        self.logp_d, self.logp_c = [], []
        self.rewards, self.dones, self.vals = [], [], []

    def add(self, m, v, ad, ac, r, d, lpd, lpc, val, a_exec=None):
        self.maps.append(m); self.vecs.append(v)
        self.a_d.append(ad); self.a_c.append(ac)
        self.a_exec.append(int(ad if a_exec is None else a_exec))
        self.rewards.append(r); self.dones.append(d)
        self.logp_d.append(lpd); self.logp_c.append(lpc); self.vals.append(val)
        
    def clear(self):
        self.__init__()

class HPPO:
    def __init__(self, net, config):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = net.to(self.device)
        cfg = config["train"]
        base_lr = float(cfg["lr"])
        cont_mu_lr = float(cfg.get("continuous_mu_lr", base_lr))
        cont_logstd_lr = float(cfg.get("continuous_logstd_lr", cont_mu_lr))
        cont_mu_param_ids = {id(p) for p in self.net.actor_continuous_mu.parameters()}
        cont_logstd_param_ids = {id(self.net.actor_continuous_logstd)}
        base_params = [
            p
            for p in self.net.parameters()
            if (id(p) not in cont_mu_param_ids) and (id(p) not in cont_logstd_param_ids)
        ]
        self.optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": base_lr},
                {"params": list(self.net.actor_continuous_mu.parameters()), "lr": cont_mu_lr},
                {"params": [self.net.actor_continuous_logstd], "lr": cont_logstd_lr},
            ],
            eps=1e-5,
        )
        self.gamma = cfg["gamma"]
        self.lam = cfg["gae_lambda"]
        self.clip = cfg["clip_ratio"]
        self.epochs = cfg["ppo_epochs"]
        self.mini_batch_size = int(cfg.get("mini_batch_size", max(256, cfg.get("batch_size", 2048) // 2)))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.continuous_policy_coef = float(cfg.get("continuous_policy_coef", 1.0))
        self.entropy_coef_d = float(cfg.get("entropy_coef_d", 0.03))
        self.entropy_coef_c = float(cfg.get("entropy_coef_c", 0.003))
        self.h_mu_floor_reg_enabled = bool(cfg.get("h_mu_floor_reg_enabled", False))
        self.h_mu_floor_value = float(cfg.get("h_mu_floor_value", 1.1))
        self.h_mu_floor_coef = float(cfg.get("h_mu_floor_coef", 0.0))
        self.h_mu_floor_mask_mode = str(cfg.get("h_mu_floor_mask_mode", "sampled_replan")).strip().lower()
        self.action_squash_eps = float(cfg.get("action_squash_eps", 1e-6))
        # Continuous action bounds for intention-domain parameters.
        self._action_low = torch.as_tensor([0.5, 0.1], dtype=torch.float32, device=self.device)
        self._action_span = torch.as_tensor([4.5, 3.4], dtype=torch.float32, device=self.device)
        self.target_kl = float(cfg.get("target_kl", 0.0))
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

    @staticmethod
    def _safe_mean(xs, default=0.0):
        if len(xs) <= 0:
            return float(default)
        return float(np.mean(xs))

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
        base = Normal(mu_raw, std)
        z, unit = self._action_to_latent(action)
        _, span = self._bounds_like(action)
        log_det = torch.log(span) + torch.log(unit) + torch.log1p(-unit)
        logp = (base.log_prob(z) - log_det).sum(-1)
        return logp

    def sample_bounded_continuous(self, mu_raw, std, deterministic=False):
        base = Normal(mu_raw, std)
        if deterministic:
            z = mu_raw
        else:
            z = base.sample()
        action = self.latent_to_action(z)
        unit = torch.clamp(torch.sigmoid(z), float(self.action_squash_eps), 1.0 - float(self.action_squash_eps))
        _, span = self._bounds_like(z)
        log_det = torch.log(span) + torch.log(unit) + torch.log1p(-unit)
        logp = (base.log_prob(z) - log_det).sum(-1)
        return action, logp, base

    def get_action(self, local_map, vec_state):
        with torch.no_grad():
            local_map = local_map.to(self.device)
            vec_state = vec_state.to(self.device)
            logits, mu_raw, std, val = self.net(local_map, vec_state)
            
            dist_d = Categorical(logits=logits)
            a_d = dist_d.sample()
            a_c, logp_c, _ = self.sample_bounded_continuous(mu_raw, std, deterministic=False)

        return (
            int(a_d.item()),
            a_c.squeeze(0).cpu().numpy(),
            float(dist_d.log_prob(a_d).item()),
            float(logp_c.item()),
            float(val.item()),
        )

    def update(self, buffer, last_val):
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
                "h_mu_floor_penalty": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
            }

        maps = torch.as_tensor(np.asarray(buffer.maps), dtype=torch.float32, device=self.device)
        vecs = torch.as_tensor(np.asarray(buffer.vecs), dtype=torch.float32, device=self.device)
        a_d = torch.as_tensor(buffer.a_d, dtype=torch.long, device=self.device)
        a_exec_src = buffer.a_exec if len(buffer.a_exec) == len(buffer.a_d) else buffer.a_d
        a_exec = torch.as_tensor(a_exec_src, dtype=torch.long, device=self.device)
        a_c = torch.as_tensor(np.asarray(buffer.a_c), dtype=torch.float32, device=self.device)
        old_lp_d = torch.as_tensor(buffer.logp_d, dtype=torch.float32, device=self.device)
        old_lp_c = torch.as_tensor(buffer.logp_c, dtype=torch.float32, device=self.device)
        vals = np.asarray(buffer.vals + [last_val], dtype=np.float32)

        maps = torch.nan_to_num(maps, nan=0.0, posinf=1.0, neginf=0.0)
        vecs = torch.nan_to_num(vecs, nan=0.0, posinf=10.0, neginf=-10.0)
        a_c = torch.nan_to_num(a_c, nan=1.0, posinf=5.0, neginf=0.1)
        old_lp_d = torch.nan_to_num(old_lp_d, nan=0.0, posinf=20.0, neginf=-20.0)
        old_lp_c = torch.nan_to_num(old_lp_c, nan=0.0, posinf=20.0, neginf=-20.0)

        # Compute GAE (with optional value normalization on critic head output).
        rewards = np.asarray(buffer.rewards, dtype=np.float32)
        dones = np.asarray(buffer.dones, dtype=np.float32)
        value_scale = float(max(self.value_rms.std, 1e-6)) if self.value_norm else 1.0
        vals_un = vals * value_scale
        advs = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(buffer.rewards))):
            delta = rewards[t] + self.gamma * vals_un[t + 1] * (1.0 - dones[t]) - vals_un[t]
            last_gae = delta + self.gamma * self.lam * (1.0 - dones[t]) * last_gae
            advs[t] = last_gae

        returns_un = advs + vals_un[:-1]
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
                "h_mu_floor_penalty": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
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
            "h_mu_floor_penalty": [],
        }
        early_stop = False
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
                a_c_b = a_c[idx]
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

                    new_lp_c = self.bounded_continuous_log_prob(mu_raw, std, a_c_b)
                    mu = self.latent_to_action(mu_raw)
                    _, span = self._bounds_like(mu_raw)
                    u_mu = torch.sigmoid(mu_raw)
                    std_action = std * span * u_mu * (1.0 - u_mu)

                    # Continuous branch should only optimize where replanning
                    # was actually executed (post can_replan gate), not merely sampled.
                    mask_exec = (a_exec_b == 1).float()
                    mask_exec_den = mask_exec.sum() + 1e-8
                    has_mask_exec = float(mask_exec.sum().item()) > 0.0
                    # Keep sampled-action mask for optional regularization priors.
                    mask_sampled = (a_d_b == 1).float()
                    mask_sampled_den = mask_sampled.sum() + 1e-8

                    ratio_d = torch.exp(torch.clamp(new_lp_d - old_lp_d_b, -20.0, 20.0))
                    ratio_d = torch.nan_to_num(ratio_d, nan=1.0, posinf=10.0, neginf=0.0)
                    surr1_d = ratio_d * advs_b
                    surr2_d = torch.clamp(ratio_d, 1 - self.clip, 1 + self.clip) * advs_b
                    loss_actor_d = -torch.min(surr1_d, surr2_d).mean()
                    approx_kl_d = torch.mean(old_lp_d_b - new_lp_d)
                    clipfrac_d = torch.mean(((ratio_d - 1.0).abs() > self.clip).float())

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

                    loss_actor = loss_actor_d + loss_actor_c

                    loss_critic = nn.MSELoss()(v.squeeze(-1), targets_b)
                    entropy_d = dist_d.entropy().mean()
                    dist_c_latent = Normal(mu_raw, std)
                    if has_mask_exec:
                        entropy_c = (dist_c_latent.entropy().sum(-1) * mask_exec).sum() / mask_exec_den
                    else:
                        entropy_c = torch.zeros((), device=self.device)
                    approx_kl = torch.maximum(approx_kl_d, approx_kl_c)
                    clipfrac = torch.maximum(clipfrac_d, clipfrac_c)
                    h_mu_floor_penalty = torch.zeros((), device=self.device)
                    if self.h_mu_floor_reg_enabled and (self.h_mu_floor_coef > 0.0):
                        if self.h_mu_floor_mask_mode in {"executed", "executed_replan", "exec"}:
                            reg_mask = mask_exec
                            reg_den = mask_exec_den
                            has_reg = has_mask_exec
                        elif self.h_mu_floor_mask_mode in {"all", "global"}:
                            reg_mask = torch.ones_like(mask_sampled)
                            reg_den = reg_mask.sum() + 1e-8
                            has_reg = True
                        else:
                            reg_mask = mask_sampled
                            reg_den = mask_sampled_den
                            has_reg = float(mask_sampled.sum().item()) > 0.0
                        if has_reg:
                            h_shortfall = torch.relu(float(self.h_mu_floor_value) - mu[:, 0])
                            h_mu_floor_penalty = float(self.h_mu_floor_coef) * (
                                (h_shortfall * h_shortfall * reg_mask).sum() / reg_den
                            )

                    loss = (
                        loss_actor
                        + self.value_coef * loss_critic
                        - self.entropy_coef_d * entropy_d
                        - self.entropy_coef_c * entropy_c
                        + h_mu_floor_penalty
                    )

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
                stats["h_mu_floor_penalty"].append(float(h_mu_floor_penalty.item()))

                if (self.target_kl > 0.0) and (float(approx_kl.item()) > self.target_kl):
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
            "h_mu_floor_penalty": self._safe_mean(stats["h_mu_floor_penalty"]),
            "value_std": float(self.value_rms.std),
            "epochs_ran": int(epochs_ran),
            "early_stop": int(1 if early_stop else 0),
        }
