import copy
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
        split_actor_encoders=False,
    ):
        super().__init__()
        self.activation_fn = str(activation_fn).strip().lower()
        self.activation_negative_slope = float(activation_negative_slope)
        self.hidden_gain = self._resolve_hidden_gain()
        self.split_actor_encoders = bool(split_actor_encoders)

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2),
            self._make_activation(),
            nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2),
            self._make_activation(),
            nn.AdaptiveAvgPool2d((13, 13)),
            nn.Flatten(),
        )
        cnn_out_dim = 32 * 13 * 13
        vec_dim = 2 + history_len * 2 + plan_len * 2 + 1

        base_policy_encoder = nn.Sequential(
            nn.Linear(cnn_out_dim + vec_dim, 512),
            self._make_activation(),
            nn.Linear(512, 256),
            self._make_activation(),
            nn.Linear(256, 128),
            self._make_activation(),
        )

        if self.split_actor_encoders:
            self.policy_encoder_d = base_policy_encoder
            self.policy_encoder_c = copy.deepcopy(base_policy_encoder)
            # keep compatibility path for code that still references policy_encoder
            self.policy_encoder = self.policy_encoder_d
        else:
            self.policy_encoder = base_policy_encoder
            self.policy_encoder_d = self.policy_encoder
            self.policy_encoder_c = self.policy_encoder

        self.value_encoder = nn.Sequential(
            nn.Linear(cnn_out_dim + vec_dim, 512),
            self._make_activation(),
            nn.Linear(512, 256),
            self._make_activation(),
            nn.Linear(256, 128),
            self._make_activation(),
        )

        self.actor_discrete = nn.Sequential(
            nn.Linear(128, 64),
            self._make_activation(),
            nn.Linear(64, 2),
        )

        self.actor_continuous_mu = nn.Sequential(
            nn.Linear(128, 64),
            self._make_activation(),
            nn.Linear(64, 2),
        )

        self.actor_continuous_logstd = nn.Parameter(torch.full((1, 2), float(init_logstd)))
        self.logstd_min = float(logstd_min)
        self.logstd_max = float(logstd_max)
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
            return float(nn.init.calculate_gain("relu"))
        return float(np.sqrt(2.0))

    def _init_params(self, enabled=True, actor_head_scale=0.01, critic_head_scale=1.0):
        if not enabled:
            return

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

    def _fuse(self, local_map, vec_state):
        local_map = torch.nan_to_num(local_map, nan=0.0, posinf=1.0, neginf=0.0)
        vec_state = torch.nan_to_num(vec_state, nan=0.0, posinf=10.0, neginf=-10.0)
        feat_cnn = self.cnn(local_map)
        return torch.cat([feat_cnn, vec_state], dim=1)

    def encode_policy_d(self, fused):
        return self.policy_encoder_d(fused)

    def encode_policy_c(self, fused):
        return self.policy_encoder_c(fused)

    def encode_value(self, fused):
        return self.value_encoder(fused)

    def forward(self, local_map, vec_state):
        fused = self._fuse(local_map, vec_state)
        policy_feat_d = self.encode_policy_d(fused)
        policy_feat_c = self.encode_policy_c(fused)
        value_feat = self.encode_value(fused)

        logits = torch.nan_to_num(self.actor_discrete(policy_feat_d), nan=0.0, posinf=20.0, neginf=-20.0)
        mu = torch.nan_to_num(self.actor_continuous_mu(policy_feat_c), nan=0.0, posinf=20.0, neginf=-20.0)
        logstd = torch.clamp(
            self.actor_continuous_logstd.expand_as(mu),
            min=self.logstd_min,
            max=self.logstd_max,
        )
        std = torch.exp(logstd)
        val = torch.nan_to_num(self.critic(value_feat), nan=0.0, posinf=1e4, neginf=-1e4)
        return logits, mu, std, val
