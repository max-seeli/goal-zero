# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Reference-derived portions: Copyright (c) 2026 Stefan Stojanovic, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

"""Action-free FB representations and hierarchical policies (arXiv:2605.13207)."""

import copy
import math
from typing import Literal

import torch
from torch import nn
from torch.distributions import Independent, Normal

from metamotivo.base import BaseConfig
from metamotivo.base_model import BaseModel, BaseModelConfig


class FBPiSwitchArchiConfig(BaseConfig):
    z_dim: int = 128
    hidden_dim: int = 512
    hidden_layers: int = 3


class FBPiSwitchModelConfig(BaseModelConfig):
    name: Literal["FBPiSwitchModel"] = "FBPiSwitchModel"
    archi: FBPiSwitchArchiConfig = FBPiSwitchArchiConfig()

    def build(self, obs_space, action_dim):
        return FBPiSwitchModel(obs_space, action_dim, self)


def mlp(input_dim, output_dim, cfg, *, layer_norm, actor=False):
    """Match the reference HILP-style MLP, including its first-layer tanh."""
    layers = []
    for index in range(cfg.hidden_layers):
        layer = nn.Linear(input_dim, cfg.hidden_dim)
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if index == 0:
            if layer_norm:
                layers.append(nn.LayerNorm(cfg.hidden_dim, eps=1e-6))
            layers.append(nn.Tanh())
        else:
            layers.append(nn.GELU(approximate="tanh"))
        input_dim = cfg.hidden_dim
    output = nn.Linear(input_dim, output_dim)
    nn.init.xavier_uniform_(output.weight, gain=0.1 if actor else 1.0)
    nn.init.zeros_(output.bias)
    layers.append(output)
    return nn.Sequential(*layers)


def switching_advantage(f_sw, f_ww, f_wz, f_sz, z_w, z, *, proxy=True):
    """Eq. (10), or the experimental proxy from Section 6, for every F head.

    The occupancy ratio is intentionally unmodified, as in the paper. Both
    numerator and denominator use raw B(w); only F's intent input is normalized.
    """
    ratio = (f_sw * z_w).sum(-1) / (f_ww * z_w).sum(-1)
    continuation = f_wz if proxy else f_wz - f_ww
    return ((f_sw - f_sz) * z).sum(-1) + ratio * (continuation * z).sum(-1)


class FBPiSwitchModel(BaseModel):
    config_class = FBPiSwitchModelConfig

    def __init__(self, obs_space, action_dim, cfg):
        super().__init__(obs_space, action_dim, cfg)
        if len(obs_space.shape) != 1:
            raise ValueError("FB pi-Switch requires vector state observations")
        arch = cfg.archi
        obs_dim = obs_space.shape[0]
        self._backward = mlp(obs_dim, arch.z_dim, arch, layer_norm=True)
        self._forward = nn.ModuleList([mlp(obs_dim + arch.z_dim, arch.z_dim, arch, layer_norm=True) for _ in range(2)])
        self._actor = mlp(obs_dim + arch.z_dim, action_dim, arch, layer_norm=False, actor=True)
        self._high_actor = mlp(obs_dim + arch.z_dim, arch.z_dim, arch, layer_norm=False, actor=True)
        self._prepare_for_train()
        self.to(cfg.device)
        self.train(False)
        self.requires_grad_(False)

    def _prepare_for_train(self):
        self._target_forward = copy.deepcopy(self._forward).requires_grad_(False)

    def project_z(self, z):
        return z / (z.norm(dim=-1, keepdim=True) + 1e-8) * math.sqrt(self.cfg.archi.z_dim)

    def forward_representation(self, obs, z, *, target=False):
        inputs = torch.cat([obs, self.project_z(z)], dim=-1)
        networks = self._target_forward if target else self._forward
        return torch.stack([network(inputs) for network in networks])

    def policy(self, obs, z, *, high=False):
        network = self._high_actor if high else self._actor
        mean = network(torch.cat([obs, self.project_z(z)], dim=-1))
        return Independent(Normal(mean, torch.ones_like(mean)), 1)

    @torch.no_grad()
    def reward_inference(self, obs, reward):
        """Infer one reward vector; no downstream policy or representation updates."""
        return self.project_z((self._backward(obs) * reward.reshape(-1, 1)).mean(0, keepdim=True))

    @torch.no_grad()
    def act(self, obs, z, mean=True):
        z = z.expand(obs.shape[0], -1)
        high = self.policy(obs, z, high=True)
        subgoal = high.mean if mean else high.sample()
        low = self.policy(obs, subgoal)
        return (low.mean if mean else low.sample()).clamp(-1, 1)
