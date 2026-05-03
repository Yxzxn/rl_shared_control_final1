import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal
import numpy as np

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
        self.optimizer = torch.optim.Adam(net.parameters(), lr=cfg["lr"], eps=1e-5)
        self.gamma = cfg["gamma"]
        self.lam = cfg["gae_lambda"]
        self.clip = cfg["clip_ratio"]
        self.epochs = cfg["ppo_epochs"]
        self.mini_batch_size = int(cfg.get("mini_batch_size", max(256, cfg.get("batch_size", 2048) // 2)))
        self.value_coef = float(cfg.get("value_coef", 0.5))
        self.entropy_coef_d = float(cfg.get("entropy_coef_d", 0.03))
        self.entropy_coef_c = float(cfg.get("entropy_coef_c", 0.003))
        self.h_mu_floor_reg_enabled = bool(cfg.get("h_mu_floor_reg_enabled", False))
        self.h_mu_floor_value = float(cfg.get("h_mu_floor_value", 1.1))
        self.h_mu_floor_coef = float(cfg.get("h_mu_floor_coef", 0.0))
        self.h_mu_floor_mask_mode = str(cfg.get("h_mu_floor_mask_mode", "sampled_replan")).strip().lower()
        self.amp_enabled = bool(cfg.get("use_amp", True)) and (self.device.type == "cuda")
        amp_dtype = str(cfg.get("amp_dtype", "float16")).lower()
        self.amp_dtype = torch.bfloat16 if amp_dtype in {"bf16", "bfloat16"} else torch.float16
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=(self.amp_enabled and self.amp_dtype == torch.float16)
        )

    def get_action(self, local_map, vec_state):
        with torch.no_grad():
            local_map = local_map.to(self.device)
            vec_state = vec_state.to(self.device)
            logits, mu, std, val = self.net(local_map, vec_state)
            
            dist_d = Categorical(logits=logits)
            a_d = dist_d.sample()
            
            dist_c = Normal(mu, std)
            a_c = dist_c.sample()

        return (
            int(a_d.item()),
            a_c.squeeze(0).cpu().numpy(),
            float(dist_d.log_prob(a_d).item()),
            float(dist_c.log_prob(a_c).sum(-1).item()),
            float(val.item()),
        )

    def update(self, buffer, last_val):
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
        
        # Compute GAE
        rewards = np.asarray(buffer.rewards, dtype=np.float32)
        dones = np.asarray(buffer.dones, dtype=np.float32)
        advs = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(len(buffer.rewards))):
            delta = rewards[t] + self.gamma * vals[t + 1] * (1.0 - dones[t]) - vals[t]
            last_gae = delta + self.gamma * self.lam * (1.0 - dones[t]) * last_gae
            advs[t] = last_gae
        
        advs = torch.as_tensor(advs, dtype=torch.float32, device=self.device)
        targets = advs + torch.as_tensor(buffer.vals, dtype=torch.float32, device=self.device)
        if advs.numel() > 1:
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)
        else:
            advs = advs * 0.0
        advs = torch.nan_to_num(advs, nan=0.0, posinf=10.0, neginf=-10.0)
        targets = torch.nan_to_num(targets, nan=0.0, posinf=1e3, neginf=-1e3)

        n = int(maps.shape[0])
        mb = int(max(1, min(self.mini_batch_size, n)))
        for _ in range(self.epochs):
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
                    logits, mu, std, v = self.net(maps_b, vecs_b)
                    logits = torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)
                    mu = torch.nan_to_num(mu, nan=1.0, posinf=8.0, neginf=0.05)
                    std = torch.nan_to_num(std, nan=0.2, posinf=2.0, neginf=1e-3)
                    v = torch.nan_to_num(v, nan=0.0, posinf=1e3, neginf=-1e3)

                    dist_d = Categorical(logits=logits)
                    new_lp_d = dist_d.log_prob(a_d_b)

                    dist_c = Normal(mu, std)
                    new_lp_c = dist_c.log_prob(a_c_b).sum(-1)

                    # Continuous branch should follow executed replanning action.
                    mask_exec = (a_exec_b == 1).float()
                    mask_exec_den = mask_exec.sum() + 1e-8
                    has_mask_exec = float(mask_exec.sum().item()) > 0.0
                    mask_sampled = (a_d_b == 1).float()
                    mask_sampled_den = mask_sampled.sum() + 1e-8

                    ratio_d = torch.exp(torch.clamp(new_lp_d - old_lp_d_b, -20.0, 20.0))
                    ratio_d = torch.nan_to_num(ratio_d, nan=1.0, posinf=10.0, neginf=0.0)
                    surr1_d = ratio_d * advs_b
                    surr2_d = torch.clamp(ratio_d, 1 - self.clip, 1 + self.clip) * advs_b
                    loss_actor_d = -torch.min(surr1_d, surr2_d).mean()

                    if has_mask_exec:
                        ratio_c = torch.exp(torch.clamp(new_lp_c - old_lp_c_b, -20.0, 20.0))
                        ratio_c = torch.nan_to_num(ratio_c, nan=1.0, posinf=10.0, neginf=0.0)
                        surr1_c = ratio_c * advs_b
                        surr2_c = torch.clamp(ratio_c, 1 - self.clip, 1 + self.clip) * advs_b
                        surr_c = torch.min(surr1_c, surr2_c)
                        loss_actor_c = -(surr_c * mask_exec).sum() / mask_exec_den
                    else:
                        loss_actor_c = torch.zeros((), device=self.device)

                    loss_actor = loss_actor_d + loss_actor_c

                    loss_critic = nn.MSELoss()(v.squeeze(-1), targets_b)
                    entropy_d = dist_d.entropy().mean()
                    if has_mask_exec:
                        entropy_c = (dist_c.entropy().sum(-1) * mask_exec).sum() / mask_exec_den
                    else:
                        entropy_c = torch.zeros((), device=self.device)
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
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=0.5)
                    self.optimizer.step()
            
        buffer.clear()
