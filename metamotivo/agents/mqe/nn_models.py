# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream MQE/OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

"""Neural-network components for Multistep Quasimetric Estimation.

Ported from the continuous-action implementation at commit 04c2697:
https://github.com/WJ2003B/mqe-release/blob/04c2697405233e4313fab43e05bd4d95f1b3e111/impls/agents/mqe.py
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from ...base import BaseConfig
from ...nn_models import DenseParallel, ParallelLayerNorm


class MQECriticArchiConfig(BaseConfig):
    hidden_dim: int = 512
    hidden_layers: int = 3
    latent_dim: int = 512
    layer_norm: bool = True
    num_parallel: int = 2
    components: int = 8

    def model_post_init(self, context) -> None:
        del context
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative")
        if self.latent_dim <= 0:
            raise ValueError("latent_dim must be positive")
        if self.num_parallel != 2:
            raise ValueError("MQE requires exactly two critics")
        if self.components <= 0:
            raise ValueError("components must be positive")
        if self.latent_dim % self.components != 0:
            raise ValueError("MQE latent_dim must be divisible by components")
        if self.latent_dim // self.components < 2:
            raise ValueError("Each MQE component requires at least two latent dimensions")

    def build(self, state_space, goal_space, action_dim: int) -> "MQEQuasimetricCritic":
        return MQEQuasimetricCritic(state_space, goal_space, action_dim, self)


class MQEActorArchiConfig(BaseConfig):
    hidden_dim: int = 512
    hidden_layers: int = 3

    def model_post_init(self, context) -> None:
        del context
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if self.hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative")

    def build(self, input_space, action_dim: int) -> "MQEActor":
        return MQEActor(input_space, action_dim, self)


def _init_dense_parallel(module: DenseParallel) -> None:
    with torch.no_grad():
        for weight in module.weight:
            nn.init.xavier_uniform_(weight)
        if module.bias is not None:
            module.bias.zero_()


def _ensemble_mlp(input_dim: int, output_dim: int, cfg: MQECriticArchiConfig) -> nn.Sequential:
    layers: list[nn.Module] = []
    current_dim = input_dim
    for _ in range(cfg.hidden_layers):
        dense = DenseParallel(current_dim, cfg.hidden_dim, n_parallel=cfg.num_parallel)
        _init_dense_parallel(dense)
        layers.extend([dense, nn.GELU(approximate="tanh")])
        if cfg.layer_norm:
            layers.append(ParallelLayerNorm([cfg.hidden_dim], n_parallel=cfg.num_parallel, eps=1e-6))
        current_dim = cfg.hidden_dim
    output = DenseParallel(current_dim, output_dim, n_parallel=cfg.num_parallel)
    _init_dense_parallel(output)
    layers.append(output)
    return nn.Sequential(*layers)


class MQEQuasimetricCritic(nn.Module):
    """Ensembled state-action and state representations with MQE's MRN."""

    def __init__(self, state_space, goal_space, action_dim: int, cfg: MQECriticArchiConfig) -> None:
        super().__init__()
        assert len(state_space.shape) == 1, "Encoded state space must be one-dimensional"
        assert len(goal_space.shape) == 1, "Encoded goal space must be one-dimensional"
        self.cfg = cfg
        self.latent_dim = cfg.latent_dim
        self.num_parallel = cfg.num_parallel
        self.components = cfg.components
        self.phi = _ensemble_mlp(state_space.shape[0] + action_dim, cfg.latent_dim, cfg)
        self.psi = _ensemble_mlp(goal_space.shape[0], cfg.latent_dim, cfg)

    def action_representations(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        states = states.expand(self.num_parallel, -1, -1)
        actions = actions.expand(self.num_parallel, -1, -1)
        return self.phi(torch.cat([states, actions], dim=-1))

    def state_representations(self, states: torch.Tensor) -> torch.Tensor:
        return self.psi(states.expand(self.num_parallel, -1, -1))

    def representations(self, states: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.action_representations(states, actions), self.state_representations(goals)

    def mrn_distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the normalized MRN distance used by the MQE release."""
        x, y = torch.broadcast_tensors(x, y)
        component_dim = self.latent_dim // self.components
        shape = (*x.shape[:-1], self.components, component_dim)
        difference = x.reshape(shape) - y.reshape(shape)
        mask = torch.arange(component_dim, device=x.device) < component_dim // 2
        asymmetric = F.relu((difference * mask).amax(dim=-1))
        symmetric = torch.linalg.vector_norm(difference * (~mask) + 1e-8, dim=-1)
        return (asymmetric + symmetric).mean(dim=-1) / math.sqrt(self.latent_dim)

    def pairwise_distances(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        return self.mrn_distance(phi[:, :, None, :], psi[:, None, :, :])

    def value_from_representations(self, phi: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
        return -self.mrn_distance(phi, psi)

    def forward(self, states: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        phi, psi = self.representations(states, actions, goals)
        return self.value_from_representations(phi, psi)


class MQEActor(nn.Module):
    """Fixed-unit-variance Gaussian actor used by MQE's DDPG+BC objective."""

    def __init__(self, input_space, action_dim: int, cfg: MQEActorArchiConfig) -> None:
        super().__init__()
        assert len(input_space.shape) == 1, "Encoded actor input space must be one-dimensional"
        layers: list[nn.Module] = []
        current_dim = input_space.shape[0]
        for _ in range(cfg.hidden_layers):
            dense = nn.Linear(current_dim, cfg.hidden_dim)
            nn.init.xavier_uniform_(dense.weight)
            nn.init.zeros_(dense.bias)
            layers.extend([dense, nn.GELU(approximate="tanh")])
            current_dim = cfg.hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.mean = nn.Linear(current_dim, action_dim)
        nn.init.xavier_uniform_(self.mean.weight, gain=math.sqrt(0.01))
        nn.init.zeros_(self.mean.bias)

    def forward(self, inputs: torch.Tensor, std: float) -> torch.distributions.Normal:
        mean = self.mean(self.trunk(inputs))
        return torch.distributions.Normal(mean, torch.ones_like(mean) * std)
