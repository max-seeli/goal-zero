# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

"""Neural-network components for contrastive reinforcement learning.

The objective and architecture follow OGBench's CRL implementation at
https://github.com/seohongpark/ogbench/blob/1d4140997f60c52c6fb0702ec100dc988b18c548/impls/agents/crl.py.
"""

import math

import torch
from torch import nn

from ...base import BaseConfig
from ...nn_models import TruncatedNormal, layernorm, linear


class CRLCriticArchiConfig(BaseConfig):
    hidden_dim: int = 512
    hidden_layers: int = 3
    latent_dim: int = 512
    layer_norm: bool = True
    num_parallel: int = 2

    def build(self, state_space, goal_space, action_dim: int) -> "CRLBilinearCritic":
        return CRLBilinearCritic(state_space, goal_space, action_dim, self)


class CRLActorArchiConfig(BaseConfig):
    hidden_dim: int = 512
    hidden_layers: int = 3

    def build(self, input_space, action_dim: int) -> "CRLActor":
        return CRLActor(input_space, action_dim, self)


def _ensemble_mlp(input_dim: int, output_dim: int, cfg: CRLCriticArchiConfig) -> nn.Sequential:
    layers = []
    current_dim = input_dim
    for _ in range(cfg.hidden_layers):
        layers.append(linear(current_dim, cfg.hidden_dim, cfg.num_parallel))
        layers.append(nn.GELU())
        if cfg.layer_norm:
            layers.append(layernorm(cfg.hidden_dim, cfg.num_parallel))
        current_dim = cfg.hidden_dim
    layers.append(linear(current_dim, output_dim, cfg.num_parallel))
    return nn.Sequential(*layers)


class CRLBilinearCritic(nn.Module):
    """Ensembled bilinear critic Q(s, a, g) = phi(s, a)^T psi(g) / sqrt(d)."""

    def __init__(self, state_space, goal_space, action_dim: int, cfg: CRLCriticArchiConfig) -> None:
        super().__init__()
        assert len(state_space.shape) == 1, "Encoded state space must be one-dimensional"
        assert len(goal_space.shape) == 1, "Encoded goal space must be one-dimensional"
        if cfg.num_parallel < 2:
            raise ValueError("CRL requires at least two critics for pessimistic policy extraction")

        self.cfg = cfg
        self.latent_dim = cfg.latent_dim
        self.num_parallel = cfg.num_parallel
        self.phi = _ensemble_mlp(state_space.shape[0] + action_dim, cfg.latent_dim, cfg)
        self.psi = _ensemble_mlp(goal_space.shape[0], cfg.latent_dim, cfg)

    def representations(self, states: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        states = states.expand(self.num_parallel, -1, -1)
        actions = actions.expand(self.num_parallel, -1, -1)
        return self.phi(torch.cat([states, actions], dim=-1)), self.goal_representations(goals)

    def goal_representations(self, goals: torch.Tensor) -> torch.Tensor:
        """Return the independent state-only representation from each critic."""
        goals = goals.expand(self.num_parallel, -1, -1)
        return self.psi(goals)

    def pairwise_logits(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ebd,ecd->ebc", phi, psi) / math.sqrt(self.latent_dim)

    def value_from_representations(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        return (phi * psi).sum(dim=-1) / math.sqrt(self.latent_dim)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        phi, psi = self.representations(states, actions, goals)
        return self.value_from_representations(phi, psi)


class CRLActor(nn.Module):
    """Continuous Gaussian actor used by OGBench's DDPG+BC CRL variant."""

    def __init__(self, input_space, action_dim: int, cfg: CRLActorArchiConfig) -> None:
        super().__init__()
        assert len(input_space.shape) == 1, "Encoded actor input space must be one-dimensional"
        self.cfg = cfg

        layers = []
        current_dim = input_space.shape[0]
        for _ in range(cfg.hidden_layers):
            layers.extend([nn.Linear(current_dim, cfg.hidden_dim), nn.GELU()])
            current_dim = cfg.hidden_dim
        layers.append(nn.Linear(current_dim, action_dim))
        self.policy = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor, std: float) -> TruncatedNormal:
        mean = self.policy(inputs)
        return TruncatedNormal(mean, torch.ones_like(mean) * std)
