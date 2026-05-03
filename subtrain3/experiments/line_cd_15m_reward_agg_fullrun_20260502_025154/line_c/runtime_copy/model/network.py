import torch
import torch.nn as nn
import numpy as np


class SharedControlNet(nn.Module):
    def __init__(
        self,
        history_len=20,
        plan_len=100,
        ppo_param_init=True,
        actor_head_scale=0.01,
        critic_head_scale=1.0,
        init_logstd=-1.0,
        logstd_min=-3.0,
        logstd_max=0.2,
        activation_fn="relu",
        activation_negative_slope=0.01,
    ):
        super().__init__()
        self.activation_fn = str(activation_fn).strip().lower()
        self.activation_negative_slope = float(activation_negative_slope)
        self.hidden_gain = self._resolve_hidden_gain()

        # CNN for Egocentric Map (resolution-adaptive input).
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            self._make_activation(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            self._make_activation(),
            # Keep flattened feature size stable (32x13x13) across local map grids.
            nn.AdaptiveAvgPool2d((13, 13)),
            nn.Flatten()
        )
        cnn_out_dim = 32 * 13 * 13  # 5408

        vec_dim = 2 + history_len * 2 + plan_len * 2 + 1

        # Policy MLP: 512 -> 256 -> 128
        self.policy_encoder = nn.Sequential(
            nn.Linear(cnn_out_dim + vec_dim, 512),
            self._make_activation(),
            nn.Linear(512, 256),
            self._make_activation(),
            nn.Linear(256, 128),
            self._make_activation(),
        )

        # Value MLP: 512 -> 256 -> 128
        self.value_encoder = nn.Sequential(
            nn.Linear(cnn_out_dim + vec_dim, 512),
            self._make_activation(),
            nn.Linear(512, 256),
            self._make_activation(),
            nn.Linear(256, 128),
            self._make_activation(),
        )

        # Branch 1: discrete actor (Replan or Not): 128 -> 64 -> 2
        self.actor_discrete = nn.Sequential(
            nn.Linear(128, 64),
            self._make_activation(),
            nn.Linear(64, 2),
        )

        # Branch 2: continuous actor (h, r): 128 -> 64 -> 2
        self.actor_continuous_mu = nn.Sequential(
            nn.Linear(128, 64),
            self._make_activation(),
            nn.Linear(64, 2),
        )

        # Narrower initial exploration on continuous head improves early validity.
        self.actor_continuous_logstd = nn.Parameter(torch.full((1, 2), float(init_logstd)))
        self.logstd_min = float(logstd_min)
        self.logstd_max = float(logstd_max)

        # Branch 3: critic
        self.critic = nn.Linear(128, 1)
        self._init_params(
            enabled=bool(ppo_param_init),
            actor_head_scale=float(actor_head_scale),
            critic_head_scale=float(critic_head_scale),
        )

    def _make_activation(self):
        if self.activation_fn in ("relu", ""):
            return nn.ReLU()
        if self.activation_fn in ("leaky_relu", "leakyrelu", "lrelu"):
            return nn.LeakyReLU(negative_slope=self.activation_negative_slope)
        if self.activation_fn in ("silu", "swish"):
            return nn.SiLU()
        raise ValueError(
            f"Unsupported activation_fn={self.activation_fn}. "
            "Expected one of: relu, leaky_relu, silu."
        )

    def _resolve_hidden_gain(self):
        if self.activation_fn in ("relu", ""):
            return float(nn.init.calculate_gain("relu"))
        if self.activation_fn in ("leaky_relu", "leakyrelu", "lrelu"):
            return float(nn.init.calculate_gain("leaky_relu", self.activation_negative_slope))
        if self.activation_fn in ("silu", "swish"):
            # PyTorch has no dedicated SiLU gain; relu gain is a stable default.
            return float(nn.init.calculate_gain("relu"))
        return float(np.sqrt(2.0))

    def _init_params(self, enabled=True, actor_head_scale=0.01, critic_head_scale=1.0):
        if not enabled:
            return

        # DI-engine style: orthogonal init on Linear layers, with a small
        # final actor-head scale to avoid unstable large early actions/logits.
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=self.hidden_gain)
                nn.init.zeros_(m.bias)

        nn.init.orthogonal_(self.actor_discrete[-1].weight, gain=max(1e-6, float(actor_head_scale)))
        nn.init.zeros_(self.actor_discrete[-1].bias)
        nn.init.orthogonal_(self.actor_continuous_mu[-1].weight, gain=max(1e-6, float(actor_head_scale)))
        nn.init.zeros_(self.actor_continuous_mu[-1].bias)
        nn.init.orthogonal_(self.critic.weight, gain=max(1e-6, float(critic_head_scale)))
        nn.init.zeros_(self.critic.bias)

    def forward(self, local_map, vec_state):
        local_map = torch.nan_to_num(local_map, nan=0.0, posinf=1.0, neginf=0.0)
        vec_state = torch.nan_to_num(vec_state, nan=0.0, posinf=10.0, neginf=-10.0)
        feat_cnn = self.cnn(local_map)
        fused = torch.cat([feat_cnn, vec_state], dim=1)

        policy_feat = self.policy_encoder(fused)
        value_feat = self.value_encoder(fused)

        logits = torch.nan_to_num(self.actor_discrete(policy_feat), nan=0.0, posinf=20.0, neginf=-20.0)
        # Output latent Gaussian mean for h/r. Action-range constraints are
        # handled inside the policy distribution (not by post-sampling clip).
        mu = torch.nan_to_num(self.actor_continuous_mu(policy_feat), nan=0.0, posinf=20.0, neginf=-20.0)
        # Keep continuous exploration range configurable to control early collapse.
        logstd = torch.clamp(
            self.actor_continuous_logstd.expand_as(mu),
            min=self.logstd_min,
            max=self.logstd_max,
        )
        std = torch.exp(logstd)
        val = torch.nan_to_num(self.critic(value_feat), nan=0.0, posinf=1e4, neginf=-1e4)
        return logits, mu, std, val
