# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

import math
import typing as tp
from dataclasses import dataclass

import gymnasium
import numpy as np
import pydantic
import torch

from metamotivo.agents.step_distance import EncodedStates, StepDistanceMixin
from metamotivo.base import BaseConfig
from metamotivo.base_model import BaseModel, BaseModelConfig, load_model, save_model

from ...nn_models import AugmentatorArchiConfig, DrQEncoderArchiConfig, IdentityNNConfig, eval_mode
from ...normalizers import AVAILABLE_NORMALIZERS, IdentityNormalizerConfig
from .nn_models import CRLActorArchiConfig, CRLCriticArchiConfig


class CRLModelArchiConfig(BaseConfig):
    critic: CRLCriticArchiConfig = CRLCriticArchiConfig()
    actor: CRLActorArchiConfig = CRLActorArchiConfig()
    rgb_encoder: IdentityNNConfig | DrQEncoderArchiConfig = pydantic.Field(IdentityNNConfig(), discriminator="name")
    augmentator: IdentityNNConfig | AugmentatorArchiConfig = pydantic.Field(IdentityNNConfig(), discriminator="name")


class CRLModelConfig(BaseModelConfig):
    name: tp.Literal["CRLModel"] = "CRLModel"
    archi: CRLModelArchiConfig = CRLModelArchiConfig()
    actor_std: float = 1.0
    distance_discount: float | None = pydantic.Field(default=None, gt=0, lt=1)
    obs_normalizer: AVAILABLE_NORMALIZERS = pydantic.Field(IdentityNormalizerConfig(), discriminator="name")

    def build(self, obs_space, action_dim) -> "CRLModel":
        return CRLModel(obs_space, action_dim, self)


@dataclass(frozen=True)
class CRLEncodedStates(EncodedStates):
    """Checkpoint-specific inputs and self-goal logits for distance queries."""

    normalized: torch.Tensor
    critic_states: torch.Tensor
    self_scores: torch.Tensor

    def __getitem__(self, index):
        if isinstance(index, int):
            index = slice(index, index + 1)
        return CRLEncodedStates(
            self.observations[index],
            self.representations[:, index],
            self.normalized[index],
            self.critic_states[index],
            self.self_scores[index],
        )

    def to(self, device):
        return CRLEncodedStates(
            self.observations,
            self.representations.to(device),
            self.normalized.to(device),
            self.critic_states.to(device),
            self.self_scores.to(device),
        )


def _concatenate_space(space: gymnasium.spaces.Box) -> gymnasium.spaces.Box:
    return gymnasium.spaces.Box(
        low=np.concatenate([space.low, space.low], axis=0),
        high=np.concatenate([space.high, space.high], axis=0),
        dtype=space.dtype,
    )


class CRLModel(StepDistanceMixin, BaseModel):
    config_class = CRLModelConfig

    def act_goal(self, obs, goal, mean=True):
        return self.act(obs, goal.observations.to(self.device), mean=mean)

    def _native_to_steps(self, native, beta):
        # The trained classifier logit estimates log discounted occupancy.
        # Its 1/sqrt(latent_dim) parametrization is already part of that logit.
        return native / -math.log(beta)

    def _planning_distances(self, distances):
        if not torch.isfinite(distances).all():
            raise ValueError("Nonfinite CRL step distance")
        self._distance_count = getattr(self, "_distance_count", 0) + distances.numel()
        self._negative_count = getattr(self, "_negative_count", 0) + int((distances < 0).sum())
        # Approximation errors can make the signed score difference negative.
        # Keep state_distance exact; graph durations must be nonnegative.
        return distances.cpu().double().clamp_min(0)

    @torch.no_grad()
    def step_distance(self, states, goals):
        if states.observations.shape != goals.observations.shape:
            raise ValueError("Aligned distances require equal observation shapes")
        states, goals = states.to(self.device), goals.to(self.device)
        distances = self._encoded_step_distances(states, goals, slice(None), slice(None))
        return self._planning_distances(distances)

    @torch.no_grad()
    def pairwise_step_distances(self, states, goals, batch_size=4096):
        return self._planning_distances(self._pairwise_encoded_distances(states, goals, batch_size))

    @torch.no_grad()
    def cluster_centroids(self, states, assignments):
        """Use the member nearest each psi mean: F(g,g) needs a real observation."""
        representatives = []
        for cluster in range(int(assignments.max()) + 1):
            indices = torch.where(assignments == cluster)[0]
            features = states.representations[:, indices]
            residual = features - features.mean(1, keepdim=True)
            representatives.append(indices[residual.square().mean((0, 2)).argmin().cpu()])
        representatives = torch.stack(representatives)
        return states[representatives], representatives

    def centroid_member_distances(self, members, centers):
        return (members.representations - centers).square().mean((0, 2))

    def encode_centroids(self, observations, means, batch_size):
        # CRL needs real goal observations and their self-goal scores.
        return self.encode_states(observations, batch_size)

    def distance_diagnostics(self):
        return {"distance_negative_fraction": getattr(self, "_negative_count", 0) / max(getattr(self, "_distance_count", 0), 1)}

    def __init__(self, obs_space, action_dim, cfg: CRLModelConfig):
        super().__init__(obs_space, action_dim, cfg)
        assert isinstance(obs_space, gymnasium.spaces.Box)
        self.cfg: CRLModelConfig = cfg
        self.device = cfg.device

        self._obs_normalizer = cfg.obs_normalizer.build(obs_space)
        self._augmentator = cfg.archi.augmentator.build(obs_space)

        # OGBench uses separate encoders for the critic state, critic goal, and
        # early-fused actor input. Building the same config three times preserves
        # that parameter independence while using this repository's DrQ stack.
        self._critic_state_encoder = cfg.archi.rgb_encoder.build(obs_space)
        self._critic_goal_encoder = cfg.archi.rgb_encoder.build(obs_space)
        self._actor_encoder = cfg.archi.rgb_encoder.build(_concatenate_space(obs_space))

        self._critic = cfg.archi.critic.build(
            self._critic_state_encoder.output_space,
            self._critic_goal_encoder.output_space,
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
        return self._actor_encoder(torch.cat([obs, goals], dim=1))

    @torch.no_grad()
    def actor(self, obs: torch.Tensor, goals: torch.Tensor, std: float):
        obs = self._normalize(obs)
        goals = self._normalize(goals)
        return self._actor(self.encode_actor(obs, goals), std)

    @torch.no_grad()
    def critic(self, obs: torch.Tensor, actions: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        obs = self._critic_state_encoder(self._normalize(obs))
        goals = self._critic_goal_encoder(self._normalize(goals))
        return self._critic(obs, actions, goals)

    @torch.no_grad()
    def state_representations(self, observations: torch.Tensor) -> torch.Tensor:
        """Encode every psi head, preserving their independent coordinate systems."""
        goals = self._critic_goal_encoder(self._normalize(observations))
        return self._critic.goal_representations(goals)

    @torch.no_grad()
    def encode_states(self, observations, batch_size=4096):
        return self._encode_distance_states(observations.detach().cpu().float(), batch_size)

    def _encode_distance_states(self, observations, batch_size):
        if batch_size <= 0 or not len(observations):
            raise ValueError("Encoding requires states and a positive batch size")
        batches = []
        for batch in observations.split(batch_size):
            normalized = self._normalize(batch.to(self.device))
            critic_states = self._critic_state_encoder(normalized)
            goals = self._critic.goal_representations(self._critic_goal_encoder(normalized))
            self_scores = self._score_pairs(normalized, normalized, critic_states, goals)
            batches.append((goals.cpu(), normalized.cpu(), critic_states.cpu(), self_scores.cpu()))
        goals, normalized, critic_states, self_scores = zip(*batches)
        representations = torch.cat(goals, dim=1)
        if not torch.isfinite(representations).all():
            raise ValueError("Nonfinite state representations")
        return CRLEncodedStates(
            observations.cpu(), representations, torch.cat(normalized), torch.cat(critic_states), torch.cat(self_scores)
        )

    def _score_pairs(self, states, goals, critic_states, goal_representations):
        actions = self._actor(self.encode_actor(states, goals), self.cfg.actor_std).mean.clamp(-1.0, 1.0)
        phi = self._critic.phi(
            torch.cat(
                [
                    critic_states.expand(self._critic.num_parallel, -1, -1),
                    actions.expand(self._critic.num_parallel, -1, -1),
                ],
                dim=-1,
            )
        )
        return self._critic.value_from_representations(phi, goal_representations).min(dim=0).values

    @torch.no_grad()
    def reachability(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """Return pessimistic actor-induced CRL logits for aligned pairs."""
        if states.shape[0] != goals.shape[0]:
            raise ValueError(f"Expected equally sized state and goal batches, got {states.shape[0]} and {goals.shape[0]}")

        states = self._normalize(states)
        goals = self._normalize(goals)
        critic_states = self._critic_state_encoder(states)
        goal_representations = self._critic.goal_representations(self._critic_goal_encoder(goals))
        return self._score_pairs(states, goals, critic_states, goal_representations)

    @torch.no_grad()
    def state_distance(self, states: torch.Tensor, goals: torch.Tensor) -> torch.Tensor:
        """Return (F(g,g) - F(s,g)) / -log(gamma), without clipping.

        F is the trained logit phi(s,a)^T psi(g) / sqrt(latent_dim), using
        the deterministic goal-conditioned actor and pessimistic ensemble.
        This estimates discounted occupancy decay, not exact hitting time.
        """
        if states.shape != goals.shape:
            raise ValueError(f"Expected aligned state and goal tensors with the same shape, got {states.shape} and {goals.shape}")
        beta = self._distance_beta()
        states, goals = states.to(self.device), goals.to(self.device)
        native = self.reachability(goals, goals) - self.reachability(states, goals)
        return self._native_to_steps(native, beta)

    @torch.no_grad()
    def pairwise_state_distances(
        self,
        states: torch.Tensor,
        goals: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        """Compute the same self-goal-normalized step distance for all pairs."""
        if states.ndim != goals.ndim or states.shape[1:] != goals.shape[1:]:
            raise ValueError(f"State and goal observation shapes do not match: {states.shape} and {goals.shape}")
        self._distance_beta()
        return self._pairwise_encoded_distances(
            self._encode_distance_states(states, batch_size),
            self._encode_distance_states(goals, batch_size),
            batch_size,
        )

    def _encoded_step_distances(self, states, goals, state_indices, goal_indices):
        source = states.normalized[state_indices]
        target = goals.normalized[goal_indices]
        scores = self._score_pairs(source, target, states.critic_states[state_indices], goals.representations[:, goal_indices])
        distances = self._native_to_steps(goals.self_scores[goal_indices] - scores, self._distance_beta())
        identical = (source == target).flatten(1).all(1)
        return torch.where(identical, 0.0, distances)

    def _pairwise_encoded_distances(self, states, goals, batch_size):
        if states.observations.shape[1:] != goals.observations.shape[1:]:
            raise ValueError("State and goal observation shapes do not match")
        if min(len(states), len(goals), batch_size) <= 0:
            raise ValueError("Pairwise distances require nonempty states and a positive batch size")
        states, goals = states.to(self.device), goals.to(self.device)
        num_states, num_goals = len(states), len(goals)
        output = torch.empty(num_states * num_goals, dtype=torch.float32)
        for start in range(0, output.numel(), batch_size):
            stop = min(start + batch_size, output.numel())
            flat_indices = torch.arange(start, stop, device=self.device)
            state_indices = torch.div(flat_indices, num_goals, rounding_mode="floor")
            goal_indices = flat_indices.remainder(num_goals)
            distances = self._encoded_step_distances(states, goals, state_indices, goal_indices)
            output[start:stop] = distances.to(device="cpu", dtype=torch.float32)
        return output.reshape(num_states, num_goals)

    def act(self, obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        """Act on observation ``obs`` conditioned on raw goal observation ``z``."""
        dist = self.actor(obs, z, self.cfg.actor_std)
        if mean:
            return dist.mean.clamp(-1.0, 1.0)
        return dist.sample()

    @classmethod
    def load(cls, path: str, device: str | None = None, strict: bool = True, build_kwargs: dict[str, tp.Any] | None = None) -> "CRLModel":
        return load_model(path, device, strict=strict, config_class=CRLModelConfig, build_kwargs=build_kwargs)

    def save(self, output_folder: str) -> None:
        return save_model(output_folder, self, build_kwargs={"obs_space": self.obs_space, "action_dim": self.action_dim})
