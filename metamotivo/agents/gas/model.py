"""PyTorch GAS networks, ported from qortmdgh4141/GAS (see THIRD_PARTY_NOTICES.md)."""

import copy
import math
from typing import Literal

import pydantic
import torch
from torch import nn

from metamotivo.agents.step_distance import StepDistanceMixin
from metamotivo.base import BaseConfig
from metamotivo.base_model import BaseModel, BaseModelConfig


class GASModelArchiConfig(BaseConfig):
    hidden_dim: int = 512
    hidden_layers: int = 3
    latent_dim: int = 32

    def model_post_init(self, context):
        if min(self.hidden_dim, self.hidden_layers, self.latent_dim) <= 0:
            raise ValueError("GAS architecture dimensions must be positive")


class GASModelConfig(BaseModelConfig):
    name: Literal["GASModel"] = "GASModel"
    archi: GASModelArchiConfig = GASModelArchiConfig()
    goal_conditioning: Literal["direction", "direction_distance"] = "direction"
    distance_discount: float | None = pydantic.Field(default=None, gt=0, lt=1)

    def build(self, obs_space, action_dim):
        return GASModel(obs_space, action_dim, self)


def mlp(input_dim, output_dim, arch, *, layer_norm=True, final_scale=1.0):
    layers = []
    for _ in range(arch.hidden_layers):
        linear = nn.Linear(input_dim, arch.hidden_dim)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.GELU(approximate="tanh")])
        if layer_norm:
            # Upstream applies LayerNorm AFTER GELU, with Flax's epsilon.
            layers.append(nn.LayerNorm(arch.hidden_dim, eps=1e-6))
        input_dim = arch.hidden_dim
    final = nn.Linear(input_dim, output_dim)
    nn.init.xavier_uniform_(final.weight, gain=math.sqrt(final_scale))
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


def direction(source, target):
    delta = target - source
    return delta / (torch.linalg.vector_norm(delta, dim=-1, keepdim=True) + 1e-10)


class GASModel(StepDistanceMixin, BaseModel):
    config_class = GASModelConfig

    def _native_state_distance(self, source, target):
        return torch.linalg.vector_norm(source[0] - target[0], dim=-1)

    def _native_to_steps(self, native, beta):
        self._distance_count = getattr(self, "_distance_count", 0) + native.numel()
        self._saturated_count = getattr(self, "_saturated_count", 0) + int(((1 - beta) * native >= 1 - 1e-6).sum())
        # Invert the discounted unit cost c = (1-beta**d)/(1-beta).
        return torch.log((1 - (1 - beta) * native).clamp(1e-6, 1)) / math.log(beta)

    def distance_diagnostics(self):
        return {"distance_saturation_fraction": getattr(self, "_saturated_count", 0) / max(getattr(self, "_distance_count", 0), 1)}

    def act_goal(self, obs, goal, mean=True):
        return self.act_latent_goal(obs, goal.representations[0].to(self.device), mean=mean)

    def __init__(self, obs_space, action_dim, config):
        super().__init__(obs_space, action_dim, config)
        if len(obs_space.shape) != 1:
            raise ValueError("GAS currently supports state observations only")
        arch = config.archi
        obs_dim = obs_space.shape[0]
        self.tdr = nn.ModuleList([mlp(obs_dim, arch.latent_dim, arch) for _ in range(2)])
        goal_dim = arch.latent_dim + int(config.goal_conditioning == "direction_distance")
        self.value_net = mlp(obs_dim + goal_dim, 1, arch)
        self.critics = nn.ModuleList([mlp(obs_dim + goal_dim + action_dim, 1, arch) for _ in range(2)])
        # Unlike the value/TDR MLPs, upstream GCActor does not use LayerNorm.
        self.actor_net = mlp(obs_dim + goal_dim, action_dim, arch, layer_norm=False, final_scale=1e-2)
        self.register_buffer("tdr_updates", torch.zeros((), dtype=torch.int64))
        self._prepare_for_train()
        self.train(False).requires_grad_(False).to(config.device)

    def _prepare_for_train(self):
        self.target_tdr = copy.deepcopy(self.tdr).requires_grad_(False)
        self.target_critics = copy.deepcopy(self.critics).requires_grad_(False)

    def tdr_values(self, observations, goals, *, target=False):
        towers = self.target_tdr if target else self.tdr
        return torch.stack([-(tower(observations) - tower(goals)).square().sum(-1).clamp_min(1e-6).sqrt() for tower in towers])

    def directional_values(self, observations, skills):
        return self.value_net(torch.cat([observations, skills], -1)).squeeze(-1)

    def directional_critic(self, observations, actions, skills, *, target=False):
        inputs = torch.cat([observations, skills, actions], -1)
        return torch.stack([net(inputs).squeeze(-1) for net in (self.target_critics if target else self.critics)])

    def actor_distribution(self, observations, skills):
        means = self.actor_net(torch.cat([observations, skills], -1))
        return torch.distributions.Independent(torch.distributions.Normal(means, torch.ones_like(means)), 1)

    def goal_features(self, source, target):
        skills = direction(source, target)
        if self.cfg.goal_conditioning == "direction_distance":
            skills = torch.cat([skills, torch.linalg.vector_norm(target - source, dim=-1, keepdim=True)], -1)
        return skills

    @torch.no_grad()
    def state_representations(self, observations):
        return self.tdr[0](observations.to(self.device)).unsqueeze(0)

    @torch.no_grad()
    def state_distance(self, states, goals):
        if states.shape != goals.shape:
            raise ValueError("GAS distance requires aligned state and goal shapes")
        return torch.linalg.vector_norm(self.state_representations(states)[0] - self.state_representations(goals)[0], dim=-1)

    @torch.no_grad()
    def reachability(self, states, goals):
        return -self.state_distance(states, goals)

    @torch.no_grad()
    def pairwise_state_distances(self, states, goals, batch_size):
        if batch_size <= 0 or len(states) == 0 or len(goals) == 0 or states.shape[1:] != goals.shape[1:]:
            raise ValueError("GAS distances require non-empty compatible states and positive batch_size")

        def encode(x):
            return torch.cat([self.state_representations(batch)[0].cpu() for batch in x.split(batch_size)])

        source, target = encode(states), encode(goals)
        output = torch.empty(len(states), len(goals))
        for i in range(0, len(states), batch_size):
            for j in range(0, len(goals), batch_size):
                output[i : i + batch_size, j : j + batch_size] = torch.cdist(
                    source[i : i + batch_size], target[j : j + batch_size], compute_mode="donot_use_mm_for_euclid_dist"
                )
        return output

    @torch.no_grad()
    def critic(self, obs, actions, goals):
        skills = self.goal_features(self.tdr[0](obs), self.tdr[0](goals))
        return self.directional_critic(obs, actions, skills)

    @torch.no_grad()
    def act_latent_goal(self, obs, latent_goal, mean=True):
        skills = self.goal_features(self.tdr[0](obs), latent_goal)
        dist = self.actor_distribution(obs, skills)
        return (dist.mean if mean else dist.sample()).clamp(-1, 1)

    @torch.no_grad()
    def act(self, obs, z, mean=True):
        return self.act_latent_goal(obs, self.tdr[0](z), mean)
