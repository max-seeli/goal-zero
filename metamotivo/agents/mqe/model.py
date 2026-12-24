# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream MQE/OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

import math
import typing as tp

import gymnasium
import numpy as np
import pydantic
import torch

from metamotivo.agents.step_distance import StepDistanceMixin
from metamotivo.base import BaseConfig
from metamotivo.base_model import BaseModel, BaseModelConfig, load_model, save_model

from ...nn_models import (
    IdentityNNConfig,
    ImpalaSmallEncoderArchiConfig,
    RandomCropAugmentatorArchiConfig,
    eval_mode,
)
from ...normalizers import AVAILABLE_NORMALIZERS, IdentityNormalizerConfig
from .nn_models import MQEActorArchiConfig, MQECriticArchiConfig


class MQEModelArchiConfig(BaseConfig):
    critic: MQECriticArchiConfig = MQECriticArchiConfig()
    actor: MQEActorArchiConfig = MQEActorArchiConfig()
    rgb_encoder: IdentityNNConfig | ImpalaSmallEncoderArchiConfig = pydantic.Field(IdentityNNConfig(), discriminator="name")
    augmentator: IdentityNNConfig | RandomCropAugmentatorArchiConfig = pydantic.Field(IdentityNNConfig(), discriminator="name")


class MQEModelConfig(BaseModelConfig):
    name: tp.Literal["MQEModel"] = "MQEModel"
    archi: MQEModelArchiConfig = MQEModelArchiConfig()
    actor_std: float = 1.0
    distance_discount: float | None = pydantic.Field(default=None, gt=0, lt=1)
    obs_normalizer: AVAILABLE_NORMALIZERS = pydantic.Field(IdentityNormalizerConfig(), discriminator="name")

    def model_post_init(self, context) -> None:
        del context
        if self.actor_std <= 0:
            raise ValueError("actor_std must be positive")

    def build(self, obs_space, action_dim) -> "MQEModel":
        return MQEModel(obs_space, action_dim, self)


def _concatenate_space(space: gymnasium.spaces.Box) -> gymnasium.spaces.Box:
    return gymnasium.spaces.Box(
        low=np.concatenate([space.low, space.low], axis=0),
        high=np.concatenate([space.high, space.high], axis=0),
        dtype=space.dtype,
    )


class MQEModel(StepDistanceMixin, BaseModel):
    config_class = MQEModelConfig

    def _native_state_distance(self, source, target):
        return self._critic.mrn_distance(source, target).max(dim=0).values

    def _native_to_steps(self, native, beta):
        # Stationary backup: beta**k * exp(c(s,g)-c(s',g)) = 1.
        return native / -math.log(beta)

    def act_goal(self, obs, goal, mean=True):
        return self.act(obs, goal.observations.to(self.device), mean=mean)

    def __init__(self, obs_space, action_dim, cfg: MQEModelConfig):
        super().__init__(obs_space, action_dim, cfg)
        assert isinstance(obs_space, gymnasium.spaces.Box)
        self.cfg: MQEModelConfig = cfg
        self.device = cfg.device
        goal_space = obs_space
        actor_space = _concatenate_space(obs_space)
        self._obs_normalizer = cfg.obs_normalizer.build(obs_space)
        self._augmentator = cfg.archi.augmentator.build(obs_space)
        self._phi_encoder = cfg.archi.rgb_encoder.build(obs_space)
        self._psi_encoder = cfg.archi.rgb_encoder.build(goal_space)
        self._actor_encoder = cfg.archi.rgb_encoder.build(actor_space)
        self._critic = cfg.archi.critic.build(
            self._phi_encoder.output_space,
            self._psi_encoder.output_space,
            action_dim,
        )
        self._actor = cfg.archi.actor.build(self._actor_encoder.output_space, action_dim)
        self.train(False)
        self.requires_grad_(False)
        self.to(cfg.device)

    def _normalize(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad(), eval_mode(self._obs_normalizer):
            return self._obs_normalizer(obs)

    def encode_actor(self, obs: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        channel_dim = 1 if obs.ndim == 4 else -1
        return self._actor_encoder(torch.cat([obs, goals], dim=channel_dim))

    def encode_goals(self, goals: torch.Tensor) -> torch.Tensor:
        """Encode full goal observations for every critic branch."""
        return self._psi_encoder(goals)

    @torch.no_grad()
    def actor(self, obs: torch.Tensor, goals: torch.Tensor, std: float):
        obs = self._normalize(obs)
        goals = self._normalize(goals)
        return self._actor(self.encode_actor(obs, goals), std)

    @torch.no_grad()
    def critic(self, obs: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        obs = self._phi_encoder(self._normalize(obs))
        goals = self.encode_goals(self._normalize(goals))
        return self._critic(obs, actions, goals)

    @torch.no_grad()
    def state_representations(self, observations: torch.Tensor) -> torch.Tensor:
        states = self.encode_goals(self._normalize(observations))
        return self._critic.state_representations(states)

    @torch.no_grad()
    def reachability(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        if states.shape[0] != goals.shape[0]:
            raise ValueError(f"Expected equally sized state and goal batches, got {states.shape[0]} and {goals.shape[0]}")
        states = self._normalize(states)
        goals = self._normalize(goals)
        actions = self._actor(self.encode_actor(states, goals), self.cfg.actor_std).mean.clamp(-1.0, 1.0)
        return (
            self._critic(
                self._phi_encoder(states),
                actions,
                self.encode_goals(goals),
            )
            .min(dim=0)
            .values
        )

    @torch.no_grad()
    def state_distance(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """Return MQE's psi-to-psi state distance (Eq. 6), maximized over critics."""
        if states.shape != goals.shape:
            raise ValueError(f"Expected aligned state and goal tensors with the same shape, got {states.shape} and {goals.shape}")
        psi_states = self.state_representations(states)
        psi_goals = self.state_representations(goals)
        return self._critic.mrn_distance(psi_states, psi_goals).max(dim=0).values

    @torch.no_grad()
    def pairwise_state_distances(
        self,
        states: torch.Tensor,
        goals: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute Cartesian psi-to-psi state distances, maximized over critics."""
        if states.ndim != goals.ndim or states.shape[1:] != goals.shape[1:]:
            raise ValueError(f"State and goal observation shapes do not match: {states.shape} and {goals.shape}")
        if states.shape[0] == 0 or goals.shape[0] == 0:
            raise ValueError("State-distance inputs must be non-empty")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        psi_states = self.state_representations(states.to(self.device))
        psi_goals = self.state_representations(goals.to(self.device))
        num_states, num_goals = states.shape[0], goals.shape[0]
        output = torch.empty(num_states * num_goals, dtype=torch.float32)
        for start in range(0, output.numel(), batch_size):
            stop = min(start + batch_size, output.numel())
            flat_indices = torch.arange(start, stop, device=self.device)
            state_indices = torch.div(flat_indices, num_goals, rounding_mode="floor")
            goal_indices = flat_indices.remainder(num_goals)
            distances = self._critic.mrn_distance(psi_states[:, state_indices], psi_goals[:, goal_indices]).max(dim=0).values
            output[start:stop] = distances.to(device="cpu", dtype=torch.float32)
        return output.reshape(num_states, num_goals)

    def act(self, obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        dist = self.actor(obs, z, self.cfg.actor_std)
        action = dist.mean if mean else dist.sample()
        return action.clamp(-1.0, 1.0)

    @classmethod
    def load(
        cls,
        path: str,
        device: str | None = None,
        strict: bool = True,
        build_kwargs: dict[str, tp.Any] | None = None,
    ) -> "MQEModel":
        return load_model(path, device, strict=strict, config_class=MQEModelConfig, build_kwargs=build_kwargs)

    def save(self, output_folder: str) -> None:
        return save_model(output_folder, self, build_kwargs={"obs_space": self.obs_space, "action_dim": self.action_dim})
