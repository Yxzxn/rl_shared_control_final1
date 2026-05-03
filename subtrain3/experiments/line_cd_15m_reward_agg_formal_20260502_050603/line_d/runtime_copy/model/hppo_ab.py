import copy
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .hppo import HPPO as _BaseHPPO, RolloutBuffer


class HPPO(_BaseHPPO):
    """
    Isolated A/B diagnostic variant:
    - Run1 (A): split optimizer steps (critic / discrete / continuous), shared actor encoder
    - Run2 (B): Run1 + split actor encoders (configured by split_actor_encoders=True)

    This class keeps action semantics and environment coupling unchanged.
    """

    def __init__(self, net, config):
        super().__init__(net, config)
        cfg = config["train"]
        self.split_update_enabled = bool(cfg.get("split_update_enabled", True))
        self.split_actor_encoders = bool(cfg.get("split_actor_encoders", False))
        # Keep backward compatibility with base HPPO configs that may not define this knob.
        self.discrete_action_adv_centering = bool(cfg.get("discrete_action_adv_centering", False))

        if self.split_actor_encoders and hasattr(self.net, "policy_encoder_c"):
            # Optional freeze hook for split mode.
            if bool(cfg.get("freeze_shared_policy_encoder", False)):
                for p in self.net.policy_encoder_c.parameters():
                    p.requires_grad = False

        if self.split_update_enabled:
            self._build_split_optimizers(cfg)

        mode = "Run2/B(split encoder)" if self.split_actor_encoders else "Run1/A(shared encoder)"
        print(
            "[AB-HPPO] split_update_enabled=%s | mode=%s | target_kl_d=%.4f target_kl_c=%.4f | ent_d=%.4f ent_c=%.4f"
            % (
                str(self.split_update_enabled),
                mode,
                float(self.target_kl_d),
                float(self.target_kl_c),
                float(self.entropy_coef_d),
                float(self.entropy_coef_c),
            ),
            flush=True,
        )

    def _trainable(self, params):
        return [p for p in params if p.requires_grad]

    def _make_adam(self, groups):
        gs = [g for g in groups if len(g["params"]) > 0]
        if len(gs) <= 0:
            return None
        return torch.optim.Adam(gs, eps=1e-5)

    def _build_split_optimizers(self, cfg):
        base_lr = float(cfg.get("lr", 1e-4))
        # New canonical knobs (keep backward compatibility with existing keys).
        lr_actor_d = float(cfg.get("lr_actor_d", cfg.get("discrete_lr", base_lr)))
        lr_actor_c = float(cfg.get("lr_actor_c", cfg.get("shared_policy_lr", base_lr)))
        lr_critic = float(cfg.get("lr_critic", cfg.get("critic_lr", base_lr)))

        discrete_lr = lr_actor_d
        shared_policy_lr = lr_actor_c
        critic_lr = lr_critic
        value_encoder_lr = float(cfg.get("value_encoder_lr", lr_critic))
        cnn_lr = float(cfg.get("cnn_lr", lr_actor_c))
        cont_mu_lr = float(cfg.get("continuous_mu_lr", lr_actor_c))
        cont_logstd_lr = float(cfg.get("continuous_logstd_lr", cont_mu_lr))

        cnn_params = self._trainable(list(self.net.cnn.parameters()))
        value_enc_params = self._trainable(list(self.net.value_encoder.parameters()))
        critic_params = self._trainable(list(self.net.critic.parameters()))

        if self.split_actor_encoders and hasattr(self.net, "policy_encoder_d") and hasattr(self.net, "policy_encoder_c"):
            policy_d_params = self._trainable(list(self.net.policy_encoder_d.parameters()))
            policy_c_params = self._trainable(list(self.net.policy_encoder_c.parameters()))
            policy_shared_params = []
        else:
            policy_shared_params = self._trainable(list(self.net.policy_encoder.parameters()))
            policy_d_params = []
            policy_c_params = []

        actor_d_params = self._trainable(list(self.net.actor_discrete.parameters()))
        actor_c_mu_params = self._trainable(list(self.net.actor_continuous_mu.parameters()))
        actor_c_std_params = [self.net.actor_continuous_logstd] if self.net.actor_continuous_logstd.requires_grad else []

        self._critic_clip_params = value_enc_params + critic_params
        self._actor_shared_clip_params = cnn_params + policy_shared_params
        self._actor_d_clip_params = policy_d_params + actor_d_params
        self._actor_c_clip_params = policy_c_params + actor_c_mu_params + actor_c_std_params

        self.optimizer_critic = self._make_adam(
            [
                {"params": value_enc_params, "lr": value_encoder_lr},
                {"params": critic_params, "lr": critic_lr},
            ]
        )
        self.optimizer_actor_shared = self._make_adam(
            [
                {"params": cnn_params, "lr": cnn_lr},
                {"params": policy_shared_params, "lr": shared_policy_lr},
            ]
        )
        self.optimizer_actor_d = self._make_adam(
            [
                {"params": policy_d_params, "lr": shared_policy_lr},
                {"params": actor_d_params, "lr": discrete_lr},
            ]
        )
        self.optimizer_actor_c = self._make_adam(
            [
                {"params": policy_c_params, "lr": shared_policy_lr},
                {"params": actor_c_mu_params, "lr": cont_mu_lr},
                {"params": actor_c_std_params, "lr": cont_logstd_lr},
            ]
        )

        if self.optimizer_critic is None:
            raise RuntimeError("optimizer_critic has no trainable params")
        if self.optimizer_actor_shared is None:
            raise RuntimeError("optimizer_actor_shared has no trainable params")
        if self.optimizer_actor_d is None:
            raise RuntimeError("optimizer_actor_d has no trainable params")
        if self.optimizer_actor_c is None:
            raise RuntimeError("optimizer_actor_c has no trainable params")

    @staticmethod
    def _masked_mean(x, m, eps=1e-8):
        den = m.sum() + eps
        return (x * m).sum() / den

    @staticmethod
    def _masked_std(x, m, eps=1e-8):
        den = m.sum() + eps
        mu = (x * m).sum() / den
        var = (((x - mu) ** 2) * m).sum() / den
        return torch.sqrt(torch.clamp(var, min=0.0))

    def _step_optimizer(self, optimizer, loss, clip_params):
        optimizer.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            if len(clip_params) > 0:
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=self.grad_clip_norm)
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if len(clip_params) > 0:
                torch.nn.utils.clip_grad_norm_(clip_params, max_norm=self.grad_clip_norm)
            optimizer.step()

    def _step_optimizers(self, optimizers, loss):
        # Optimizers must have disjoint parameter sets.
        used = []
        for opt, _ in optimizers:
            if opt is not None:
                opt.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            for opt, clip_params in optimizers:
                if opt is None:
                    continue
                self.scaler.unscale_(opt)
                if len(clip_params) > 0:
                    torch.nn.utils.clip_grad_norm_(clip_params, max_norm=self.grad_clip_norm)
                self.scaler.step(opt)
                used.append(opt)
            self.scaler.update()
        else:
            loss.backward()
            for opt, clip_params in optimizers:
                if opt is None:
                    continue
                if len(clip_params) > 0:
                    torch.nn.utils.clip_grad_norm_(clip_params, max_norm=self.grad_clip_norm)
                opt.step()
                used.append(opt)
        return used

    def _prepare_rollout_tensors(self, buffer, last_vals):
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
            env_ids = np.zeros((len(buffer.rewards),), dtype=np.int64)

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

        return maps, vecs, a_d, a_exec, can_replan, a_c, z_c, old_lp_d, old_lp_c, advs, targets

    def _forward_terms(self, maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b):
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

        mask_exec = (a_exec_b == 1).float()
        mask_exec_den = mask_exec.sum() + 1e-8
        has_mask_exec = float(mask_exec.sum().item()) > 0.0

        mask_can = (can_replan_b > 0.5).float()
        mask_can_den = mask_can.sum() + 1e-8
        has_mask_can = float(mask_can.sum().item()) > 0.0

        adv_d = advs_b
        if self.discrete_action_adv_centering and has_mask_can:
            mask_a1_can_for_adv = ((a_d_b == 1).float() * mask_can)
            mask_a0_can_for_adv = ((a_d_b == 0).float() * mask_can)
            mean_a1 = self._masked_mean(advs_b, mask_a1_can_for_adv)
            mean_a0 = self._masked_mean(advs_b, mask_a0_can_for_adv)
            adv_d = advs_b - mean_a1 * (a_d_b == 1).float() - mean_a0 * (a_d_b == 0).float()

        ratio_d = torch.exp(torch.clamp(new_lp_d - old_lp_d_b, -20.0, 20.0))
        ratio_d = torch.nan_to_num(ratio_d, nan=1.0, posinf=10.0, neginf=0.0)
        surr1_d = ratio_d * adv_d
        surr2_d = torch.clamp(ratio_d, 1 - self.clip, 1 + self.clip) * adv_d
        if has_mask_can:
            surr_d = torch.min(surr1_d, surr2_d)
            loss_actor_d = -((surr_d * mask_can).sum() / mask_can_den)
            approx_kl_d = ((old_lp_d_b - new_lp_d) * mask_can).sum() / mask_can_den
            clipfrac_d = ((((ratio_d - 1.0).abs() > self.clip).float() * mask_can).sum() / mask_can_den)
            entropy_d = (dist_d.entropy() * mask_can).sum() / mask_can_den
        else:
            loss_actor_d = torch.zeros((), device=self.device)
            approx_kl_d = torch.zeros((), device=self.device)
            clipfrac_d = torch.zeros((), device=self.device)
            entropy_d = torch.zeros((), device=self.device)

        if has_mask_exec:
            adv_c = advs_b.clone()
            m = mask_exec > 0.5
            adv_c_m = adv_c[m]
            if adv_c_m.numel() > 1:
                adv_c[m] = (adv_c_m - adv_c_m.mean()) / (adv_c_m.std() + 1e-8)
            else:
                adv_c[m] = 0.0

            ratio_c = torch.exp(torch.clamp(new_lp_c - old_lp_c_b, -20.0, 20.0))
            ratio_c = torch.nan_to_num(ratio_c, nan=1.0, posinf=10.0, neginf=0.0)
            surr1_c = ratio_c * adv_c
            surr2_c = torch.clamp(ratio_c, 1 - self.clip, 1 + self.clip) * adv_c
            surr_c = torch.min(surr1_c, surr2_c)
            loss_actor_c = -self.continuous_policy_coef * ((surr_c * mask_exec).sum() / mask_exec_den)
            approx_kl_c = ((old_lp_c_b - new_lp_c) * mask_exec).sum() / mask_exec_den
            clipfrac_c = ((((ratio_c - 1.0).abs() > self.clip).float() * mask_exec).sum() / mask_exec_den)
            dist_c_latent = Normal(mu_raw, std)
            entropy_c = (dist_c_latent.entropy().sum(-1) * mask_exec).sum() / mask_exec_den
        else:
            ratio_c = torch.ones_like(ratio_d)
            loss_actor_c = torch.zeros((), device=self.device)
            approx_kl_c = torch.zeros((), device=self.device)
            clipfrac_c = torch.zeros((), device=self.device)
            entropy_c = torch.zeros((), device=self.device)

        loss_critic = nn.MSELoss()(v.squeeze(-1), self._targets_b)

        probs_d = torch.softmax(logits, dim=-1)
        prob_replan = probs_d[:, 1]
        logit_gap = logits[:, 1] - logits[:, 0]
        mask_a1 = (a_d_b == 1).float()
        mask_a0 = 1.0 - mask_a1
        mask_a1_can = mask_a1 * mask_can
        mask_a0_can = mask_a0 * mask_can
        mask_keep = 1.0 - mask_exec

        out = {
            "logits": logits,
            "mu": mu,
            "std_action": std_action,
            "v": v,
            "ratio_d": ratio_d,
            "ratio_c": ratio_c,
            "new_lp_d": new_lp_d,
            "new_lp_c": new_lp_c,
            "mask_exec": mask_exec,
            "mask_can": mask_can,
            "has_mask_exec": has_mask_exec,
            "has_mask_can": has_mask_can,
            "loss_actor_d": loss_actor_d,
            "loss_actor_c": loss_actor_c,
            "loss_critic": loss_critic,
            "entropy_d": entropy_d,
            "entropy_c": entropy_c,
            "approx_kl_d": approx_kl_d,
            "approx_kl_c": approx_kl_c,
            "clipfrac_d": clipfrac_d,
            "clipfrac_c": clipfrac_c,
            "prob_replan_mean": self._masked_mean(prob_replan, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "prob_replan_std": self._masked_std(prob_replan, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "logit_gap_mean": self._masked_mean(logit_gap, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "adv_mean_all": advs_b.mean(),
            "adv_mean_a0": self._masked_mean(advs_b, mask_a0_can) if has_mask_can else torch.zeros((), device=self.device),
            "adv_mean_a1": self._masked_mean(advs_b, mask_a1_can) if has_mask_can else torch.zeros((), device=self.device),
            "adv_mean_exec": self._masked_mean(advs_b, mask_exec) if has_mask_exec else torch.zeros((), device=self.device),
            "adv_mean_keep": self._masked_mean(advs_b, mask_keep),
            "adv_std_a0": self._masked_std(advs_b, mask_a0_can) if has_mask_can else torch.zeros((), device=self.device),
            "adv_std_a1": self._masked_std(advs_b, mask_a1_can) if has_mask_can else torch.zeros((), device=self.device),
            "ratio_d_mean": self._masked_mean(ratio_d, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "ratio_d_std": self._masked_std(ratio_d, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "old_logp_d_mean": self._masked_mean(old_lp_d_b, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "new_logp_d_mean": self._masked_mean(new_lp_d, mask_can) if has_mask_can else torch.zeros((), device=self.device),
            "entropy_d_by_can": entropy_d,
        }
        return out

    def update(self, buffer, last_vals):
        if not self.split_update_enabled:
            return super().update(buffer, last_vals)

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
                "prob_replan_mean": 0.0,
                "prob_replan_std": 0.0,
                "logit_gap_mean": 0.0,
                "adv_mean_all": 0.0,
                "adv_mean_a0": 0.0,
                "adv_mean_a1": 0.0,
                "adv_mean_exec": 0.0,
                "adv_mean_keep": 0.0,
                "adv_std_a0": 0.0,
                "adv_std_a1": 0.0,
                "ratio_d_mean": 0.0,
                "ratio_d_std": 0.0,
                "old_logp_d_mean": 0.0,
                "new_logp_d_mean": 0.0,
                "entropy_d_by_can": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
                "early_stop_d": 0,
                "early_stop_c": 0,
                "epochs_ran_d": 0,
                "epochs_ran_c": 0,
                "exec_sample_count": 0,
                "exec_sample_ratio": 0.0,
                "skip_update_c_batch_count": 0,
                "kl_precheck_hits": 0,
                "kl_rollback_hits": 0,
            }

        (
            maps,
            vecs,
            a_d,
            a_exec,
            can_replan,
            a_c,
            z_c,
            old_lp_d,
            old_lp_c,
            advs,
            targets,
        ) = self._prepare_rollout_tensors(buffer, last_vals)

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
                "prob_replan_mean": 0.0,
                "prob_replan_std": 0.0,
                "logit_gap_mean": 0.0,
                "adv_mean_all": 0.0,
                "adv_mean_a0": 0.0,
                "adv_mean_a1": 0.0,
                "adv_mean_exec": 0.0,
                "adv_mean_keep": 0.0,
                "adv_std_a0": 0.0,
                "adv_std_a1": 0.0,
                "ratio_d_mean": 0.0,
                "ratio_d_std": 0.0,
                "old_logp_d_mean": 0.0,
                "new_logp_d_mean": 0.0,
                "entropy_d_by_can": 0.0,
                "value_std": float(self.value_rms.std),
                "epochs_ran": 0,
                "early_stop": 0,
                "early_stop_d": 0,
                "early_stop_c": 0,
                "epochs_ran_d": 0,
                "epochs_ran_c": 0,
                "exec_sample_count": 0,
                "exec_sample_ratio": 0.0,
                "skip_update_c_batch_count": 0,
                "kl_precheck_hits": 0,
                "kl_rollback_hits": 0,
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
            "prob_replan_mean": [],
            "prob_replan_std": [],
            "logit_gap_mean": [],
            "adv_mean_all": [],
            "adv_mean_a0": [],
            "adv_mean_a1": [],
            "adv_mean_exec": [],
            "adv_mean_keep": [],
            "adv_std_a0": [],
            "adv_std_a1": [],
            "ratio_d_mean": [],
            "ratio_d_std": [],
            "old_logp_d_mean": [],
            "new_logp_d_mean": [],
            "entropy_d_by_can": [],
        }

        early_stop_d = False
        early_stop_c = False
        epochs_ran_d = 0
        epochs_ran_c = 0
        epochs_ran_critic = 0
        kl_precheck_hits = 0
        kl_rollback_hits = 0
        skip_update_c_batch_count = 0
        exec_count_total = 0.0
        sample_count_total = 0.0

        # 1) critic update (always)
        for _ in range(self.epochs):
            epochs_ran_critic += 1
            perm = torch.randperm(n, device=self.device) if n > 1 else torch.arange(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                maps_b = maps[idx]
                vecs_b = vecs[idx]
                a_d_b = a_d[idx]
                a_exec_b = a_exec[idx]
                can_replan_b = can_replan[idx]
                z_c_b = z_c[idx]
                old_lp_d_b = old_lp_d[idx]
                old_lp_c_b = old_lp_c[idx]
                advs_b = advs[idx]
                targets_b = targets[idx]
                self._targets_b = targets_b

                with torch.cuda.amp.autocast(enabled=self.amp_enabled, dtype=self.amp_dtype):
                    terms = self._forward_terms(
                        maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b
                    )
                    loss_c = self.value_coef * terms["loss_critic"]
                self._step_optimizer(self.optimizer_critic, loss_c, self._critic_clip_params)

        # 2) discrete actor update
        for _ in range(self.epochs):
            if early_stop_d:
                break
            epochs_ran_d += 1
            perm = torch.randperm(n, device=self.device) if n > 1 else torch.arange(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                maps_b = maps[idx]
                vecs_b = vecs[idx]
                a_d_b = a_d[idx]
                a_exec_b = a_exec[idx]
                can_replan_b = can_replan[idx]
                z_c_b = z_c[idx]
                old_lp_d_b = old_lp_d[idx]
                old_lp_c_b = old_lp_c[idx]
                advs_b = advs[idx]
                targets_b = targets[idx]
                self._targets_b = targets_b

                with torch.cuda.amp.autocast(enabled=self.amp_enabled, dtype=self.amp_dtype):
                    terms = self._forward_terms(
                        maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b
                    )
                    if (self.target_kl_d > 0.0) and (float(terms["approx_kl_d"].item()) > float(self.target_kl_d)):
                        early_stop_d = True
                        kl_precheck_hits += 1
                        break
                    loss_d = terms["loss_actor_d"] - (self.entropy_coef_d * terms["entropy_d"])

                model_snapshot = None
                opt_shared_snapshot = None
                opt_d_snapshot = None
                if self.kl_rollback_enabled and self.kl_guard_enabled and (self.target_kl_d > 0.0):
                    model_snapshot = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    if self.kl_rollback_full_state:
                        opt_shared_snapshot = copy.deepcopy(self.optimizer_actor_shared.state_dict())
                        opt_d_snapshot = copy.deepcopy(self.optimizer_actor_d.state_dict())

                self._step_optimizers(
                    [
                        (self.optimizer_actor_shared, self._actor_shared_clip_params),
                        (self.optimizer_actor_d, self._actor_d_clip_params),
                    ],
                    loss_d,
                )

                with torch.no_grad():
                    terms_post = self._forward_terms(
                        maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b
                    )
                if (
                    self.kl_guard_enabled
                    and (self.target_kl_d > 0.0)
                    and (float(terms_post["approx_kl_d"].item()) > (float(self.target_kl_d) * float(self.kl_hard_stop_mult)))
                ):
                    kl_rollback_hits += 1
                    if model_snapshot is not None:
                        self.net.load_state_dict(model_snapshot)
                    if self.kl_rollback_full_state:
                        if opt_shared_snapshot is not None:
                            self.optimizer_actor_shared.load_state_dict(opt_shared_snapshot)
                        if opt_d_snapshot is not None:
                            self.optimizer_actor_d.load_state_dict(opt_d_snapshot)
                    early_stop_d = True
                    break

                approx_kl = torch.maximum(terms_post["approx_kl_d"], terms_post["approx_kl_c"])
                clipfrac = torch.maximum(terms_post["clipfrac_d"], terms_post["clipfrac_c"])
                stats["loss"].append(float((loss_d + self.value_coef * terms_post["loss_critic"]).item()))
                stats["loss_actor_d"].append(float(terms_post["loss_actor_d"].item()))
                stats["loss_actor_c"].append(float(terms_post["loss_actor_c"].item()))
                stats["loss_critic"].append(float(terms_post["loss_critic"].item()))
                stats["entropy_d"].append(float(terms_post["entropy_d"].item()))
                stats["entropy_c"].append(float(terms_post["entropy_c"].item()))
                stats["approx_kl"].append(float(approx_kl.item()))
                stats["approx_kl_d"].append(float(terms_post["approx_kl_d"].item()))
                stats["approx_kl_c"].append(float(terms_post["approx_kl_c"].item()))
                stats["clipfrac"].append(float(clipfrac.item()))
                stats["clipfrac_d"].append(float(terms_post["clipfrac_d"].item()))
                stats["clipfrac_c"].append(float(terms_post["clipfrac_c"].item()))
                stats["mu_h_mean"].append(float(terms_post["mu"][..., 0].mean().item()))
                stats["mu_r_mean"].append(float(terms_post["mu"][..., 1].mean().item()))
                stats["std_h_mean"].append(float(terms_post["std_action"][..., 0].mean().item()))
                stats["std_r_mean"].append(float(terms_post["std_action"][..., 1].mean().item()))
                stats["mask_replan_ratio"].append(float(terms_post["mask_exec"].mean().item()))
                stats["mask_can_replan_ratio"].append(float(terms_post["mask_can"].mean().item()))
                stats["prob_replan_mean"].append(float(terms_post["prob_replan_mean"].item()))
                stats["prob_replan_std"].append(float(terms_post["prob_replan_std"].item()))
                stats["logit_gap_mean"].append(float(terms_post["logit_gap_mean"].item()))
                stats["adv_mean_all"].append(float(terms_post["adv_mean_all"].item()))
                stats["adv_mean_a0"].append(float(terms_post["adv_mean_a0"].item()))
                stats["adv_mean_a1"].append(float(terms_post["adv_mean_a1"].item()))
                stats["adv_mean_exec"].append(float(terms_post["adv_mean_exec"].item()))
                stats["adv_mean_keep"].append(float(terms_post["adv_mean_keep"].item()))
                stats["adv_std_a0"].append(float(terms_post["adv_std_a0"].item()))
                stats["adv_std_a1"].append(float(terms_post["adv_std_a1"].item()))
                stats["ratio_d_mean"].append(float(terms_post["ratio_d_mean"].item()))
                stats["ratio_d_std"].append(float(terms_post["ratio_d_std"].item()))
                stats["old_logp_d_mean"].append(float(terms_post["old_logp_d_mean"].item()))
                stats["new_logp_d_mean"].append(float(terms_post["new_logp_d_mean"].item()))
                stats["entropy_d_by_can"].append(float(terms_post["entropy_d_by_can"].item()))

                exec_count_total += float(terms_post["mask_exec"].sum().item())
                sample_count_total += float(terms_post["mask_exec"].numel())

            if early_stop_d:
                break

        # 3) continuous actor update
        for _ in range(self.epochs):
            if early_stop_c:
                break
            epochs_ran_c += 1
            perm = torch.randperm(n, device=self.device) if n > 1 else torch.arange(n, device=self.device)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                maps_b = maps[idx]
                vecs_b = vecs[idx]
                a_d_b = a_d[idx]
                a_exec_b = a_exec[idx]
                can_replan_b = can_replan[idx]
                z_c_b = z_c[idx]
                old_lp_d_b = old_lp_d[idx]
                old_lp_c_b = old_lp_c[idx]
                advs_b = advs[idx]
                targets_b = targets[idx]
                self._targets_b = targets_b

                with torch.cuda.amp.autocast(enabled=self.amp_enabled, dtype=self.amp_dtype):
                    terms = self._forward_terms(
                        maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b
                    )
                    if not bool(terms["has_mask_exec"]):
                        skip_update_c_batch_count += 1
                        continue
                    if (self.target_kl_c > 0.0) and (float(terms["approx_kl_c"].item()) > float(self.target_kl_c)):
                        early_stop_c = True
                        kl_precheck_hits += 1
                        break
                    loss_c_actor = terms["loss_actor_c"] - (self.entropy_coef_c * terms["entropy_c"])

                model_snapshot = None
                opt_shared_snapshot = None
                opt_c_snapshot = None
                if self.kl_rollback_enabled and self.kl_guard_enabled and (self.target_kl_c > 0.0):
                    model_snapshot = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                    if self.kl_rollback_full_state:
                        opt_shared_snapshot = copy.deepcopy(self.optimizer_actor_shared.state_dict())
                        opt_c_snapshot = copy.deepcopy(self.optimizer_actor_c.state_dict())

                self._step_optimizers(
                    [
                        (self.optimizer_actor_shared, self._actor_shared_clip_params),
                        (self.optimizer_actor_c, self._actor_c_clip_params),
                    ],
                    loss_c_actor,
                )

                with torch.no_grad():
                    terms_post = self._forward_terms(
                        maps_b, vecs_b, a_d_b, a_exec_b, can_replan_b, z_c_b, old_lp_d_b, old_lp_c_b, advs_b
                    )
                if (
                    self.kl_guard_enabled
                    and (self.target_kl_c > 0.0)
                    and (float(terms_post["approx_kl_c"].item()) > (float(self.target_kl_c) * float(self.kl_hard_stop_mult)))
                ):
                    kl_rollback_hits += 1
                    if model_snapshot is not None:
                        self.net.load_state_dict(model_snapshot)
                    if self.kl_rollback_full_state:
                        if opt_shared_snapshot is not None:
                            self.optimizer_actor_shared.load_state_dict(opt_shared_snapshot)
                        if opt_c_snapshot is not None:
                            self.optimizer_actor_c.load_state_dict(opt_c_snapshot)
                    early_stop_c = True
                    break

                approx_kl = torch.maximum(terms_post["approx_kl_d"], terms_post["approx_kl_c"])
                clipfrac = torch.maximum(terms_post["clipfrac_d"], terms_post["clipfrac_c"])
                stats["loss"].append(float((loss_c_actor + self.value_coef * terms_post["loss_critic"]).item()))
                stats["loss_actor_d"].append(float(terms_post["loss_actor_d"].item()))
                stats["loss_actor_c"].append(float(terms_post["loss_actor_c"].item()))
                stats["loss_critic"].append(float(terms_post["loss_critic"].item()))
                stats["entropy_d"].append(float(terms_post["entropy_d"].item()))
                stats["entropy_c"].append(float(terms_post["entropy_c"].item()))
                stats["approx_kl"].append(float(approx_kl.item()))
                stats["approx_kl_d"].append(float(terms_post["approx_kl_d"].item()))
                stats["approx_kl_c"].append(float(terms_post["approx_kl_c"].item()))
                stats["clipfrac"].append(float(clipfrac.item()))
                stats["clipfrac_d"].append(float(terms_post["clipfrac_d"].item()))
                stats["clipfrac_c"].append(float(terms_post["clipfrac_c"].item()))
                stats["mu_h_mean"].append(float(terms_post["mu"][..., 0].mean().item()))
                stats["mu_r_mean"].append(float(terms_post["mu"][..., 1].mean().item()))
                stats["std_h_mean"].append(float(terms_post["std_action"][..., 0].mean().item()))
                stats["std_r_mean"].append(float(terms_post["std_action"][..., 1].mean().item()))
                stats["mask_replan_ratio"].append(float(terms_post["mask_exec"].mean().item()))
                stats["mask_can_replan_ratio"].append(float(terms_post["mask_can"].mean().item()))
                stats["prob_replan_mean"].append(float(terms_post["prob_replan_mean"].item()))
                stats["prob_replan_std"].append(float(terms_post["prob_replan_std"].item()))
                stats["logit_gap_mean"].append(float(terms_post["logit_gap_mean"].item()))
                stats["adv_mean_all"].append(float(terms_post["adv_mean_all"].item()))
                stats["adv_mean_a0"].append(float(terms_post["adv_mean_a0"].item()))
                stats["adv_mean_a1"].append(float(terms_post["adv_mean_a1"].item()))
                stats["adv_mean_exec"].append(float(terms_post["adv_mean_exec"].item()))
                stats["adv_mean_keep"].append(float(terms_post["adv_mean_keep"].item()))
                stats["adv_std_a0"].append(float(terms_post["adv_std_a0"].item()))
                stats["adv_std_a1"].append(float(terms_post["adv_std_a1"].item()))
                stats["ratio_d_mean"].append(float(terms_post["ratio_d_mean"].item()))
                stats["ratio_d_std"].append(float(terms_post["ratio_d_std"].item()))
                stats["old_logp_d_mean"].append(float(terms_post["old_logp_d_mean"].item()))
                stats["new_logp_d_mean"].append(float(terms_post["new_logp_d_mean"].item()))
                stats["entropy_d_by_can"].append(float(terms_post["entropy_d_by_can"].item()))

            if early_stop_c:
                break

        buffer.clear()

        early_stop = bool(early_stop_d or early_stop_c)
        out = {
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
            "prob_replan_mean": self._safe_mean(stats["prob_replan_mean"]),
            "prob_replan_std": self._safe_mean(stats["prob_replan_std"]),
            "logit_gap_mean": self._safe_mean(stats["logit_gap_mean"]),
            "adv_mean_all": self._safe_mean(stats["adv_mean_all"]),
            "adv_mean_a0": self._safe_mean(stats["adv_mean_a0"]),
            "adv_mean_a1": self._safe_mean(stats["adv_mean_a1"]),
            "adv_mean_exec": self._safe_mean(stats["adv_mean_exec"]),
            "adv_mean_keep": self._safe_mean(stats["adv_mean_keep"]),
            "adv_std_a0": self._safe_mean(stats["adv_std_a0"]),
            "adv_std_a1": self._safe_mean(stats["adv_std_a1"]),
            "ratio_d_mean": self._safe_mean(stats["ratio_d_mean"]),
            "ratio_d_std": self._safe_mean(stats["ratio_d_std"]),
            "old_logp_d_mean": self._safe_mean(stats["old_logp_d_mean"]),
            "new_logp_d_mean": self._safe_mean(stats["new_logp_d_mean"]),
            "entropy_d_by_can": self._safe_mean(stats["entropy_d_by_can"]),
            "value_std": float(self.value_rms.std),
            "epochs_ran": int(max(epochs_ran_d, epochs_ran_c, epochs_ran_critic)),
            "early_stop": int(1 if early_stop else 0),
            "kl_precheck_hits": int(kl_precheck_hits),
            "kl_rollback_hits": int(kl_rollback_hits),
            "early_stop_d": int(1 if early_stop_d else 0),
            "early_stop_c": int(1 if early_stop_c else 0),
            "epochs_ran_d": int(epochs_ran_d),
            "epochs_ran_c": int(epochs_ran_c),
            "exec_sample_count": float(exec_count_total),
            "exec_sample_ratio": float(exec_count_total / max(sample_count_total, 1.0)),
            "skip_update_c_batch_count": int(skip_update_c_batch_count),
        }
        return out
