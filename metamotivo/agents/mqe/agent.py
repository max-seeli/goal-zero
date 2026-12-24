# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream MQE/OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

import json
import math
from pathlib import Path
from typing import Dict, Literal

import safetensors
import torch
import torch.nn.functional as F

from metamotivo.base import BaseConfig
from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json

from ...nn_models import eval_mode
from .model import MQEModel, MQEModelConfig


class MQEAgentTrainConfig(BaseConfig):
    lr: float = 3e-4
    batch_size: int = 256
    discount: float = 0.995
    next_state_sample: float = 0.2
    alpha: float = 0.1
    backup_threshold: float = 5.0
    diag_backup: float = 0.5
    normalize_q_loss: bool = True
    actor_goal_sampling: Literal["uniform_future", "geometric_future"] = "uniform_future"
    actor_random_goal_prob: float = 0.0
    augmentation_probability: float = 0.0

    def model_post_init(self, context) -> None:
        del context
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.batch_size < 2:
            raise ValueError("MQE requires batch_size >= 2")
        if not 0.0 < self.discount < 1.0:
            raise ValueError("discount must be in (0, 1)")
        if not 0.0 <= self.next_state_sample <= 1.0:
            raise ValueError("next_state_sample must be in [0, 1]")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        if self.backup_threshold <= 0:
            raise ValueError("backup_threshold must be positive")
        if not 0.0 <= self.diag_backup <= 1.0:
            raise ValueError("diag_backup must be in [0, 1]")
        if not 0.0 <= self.actor_random_goal_prob <= 1.0:
            raise ValueError("actor_random_goal_prob must be in [0, 1]")
        if not 0.0 <= self.augmentation_probability <= 1.0:
            raise ValueError("augmentation_probability must be in [0, 1]")


class MQEAgentConfig(BaseConfig):
    name: Literal["MQEAgent"] = "MQEAgent"
    model: MQEModelConfig = MQEModelConfig()
    train: MQEAgentTrainConfig = MQEAgentTrainConfig()
    cudagraphs: bool = True
    compile: bool = True

    def build(self, obs_space, action_dim):
        return MQEAgent(obs_space, action_dim, self)

    @property
    def object_class(self):
        return MQEAgent


class MQEAgent:
    config_class = MQEAgentConfig

    def __init__(self, obs_space, action_dim, cfg: MQEAgentConfig):
        self.obs_space = obs_space
        self.action_dim = action_dim
        self.cfg = cfg
        self._model: MQEModel = cfg.model.model_copy(update={"distance_discount": cfg.train.discount}).build(obs_space, action_dim)
        self.setup_training()
        self.setup_compile()
        self._actor_goal_rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed() + 1)

    @property
    def device(self):
        return self._model.device

    @property
    def optimizer_dict(self):
        return {
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }

    @property
    def critic_modules(self):
        return (self._model._phi_encoder, self._model._psi_encoder, self._model._critic)

    def setup_training(self) -> None:
        self._model.train(True)
        self._model.requires_grad_(True)
        critic_parameters = (
            list(self._model._phi_encoder.parameters())
            + list(self._model._psi_encoder.parameters())
            + list(self._model._critic.parameters())
        )
        actor_parameters = list(self._model._actor_encoder.parameters()) + list(self._model._actor.parameters())
        # Explicit capture must also work when Dynamo leaves an optimizer step eager.
        capturable = self.cfg.cudagraphs and torch.device(self.device).type == "cuda"
        self.critic_optimizer = torch.optim.Adam(critic_parameters, lr=self.cfg.train.lr, capturable=capturable)
        self.actor_optimizer = torch.optim.Adam(actor_parameters, lr=self.cfg.train.lr, capturable=capturable)

    def setup_compile(self) -> None:
        print(f"compile {self.cfg.compile}")
        if self.cfg.compile:
            mode = None if self.cfg.cudagraphs and torch.device(self.device).type == "cuda" else "reduce-overhead"
            print(f"compiling with mode '{mode}'")
            self.update_critic = torch.compile(self.update_critic, mode=mode)
            self.update_actor = torch.compile(self.update_actor, mode=mode)
        print(f"cudagraphs {self.cfg.cudagraphs}")
        if self.cfg.cudagraphs and torch.device(self.device).type == "cuda":
            from tensordict.nn import CudaGraphModule

            self.update_critic = CudaGraphModule(self.update_critic, warmup=5)
            self.update_actor = CudaGraphModule(self.update_actor, warmup=5)

    def act(self, obs: torch.Tensor, z: torch.Tensor, mean: bool = True) -> torch.Tensor:
        return self._model.act(obs, z, mean)

    @torch.no_grad()
    def mix_actor_goals(self, future_goals: torch.Tensor, random_goals: torch.Tensor | None) -> torch.Tensor:
        probability = self.cfg.train.actor_random_goal_prob
        if probability == 0.0:
            return future_goals
        if random_goals is None:
            raise ValueError("Random actor goals must be sampled independently from the replay buffer")
        if random_goals.shape != future_goals.shape:
            raise ValueError(f"Actor goal shapes do not match: {future_goals.shape} and {random_goals.shape}")
        if probability == 1.0:
            return random_goals
        mask_shape = (future_goals.shape[0],) + (1,) * (future_goals.ndim - 1)
        mask = torch.rand(mask_shape, device=future_goals.device, generator=self._actor_goal_rng) < probability
        return torch.where(mask, random_goals, future_goals)

    @torch.no_grad()
    def select_waypoints(
        self,
        next_obs: torch.Tensor,
        sampled_waypoints: torch.Tensor,
        sampled_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        use_next = torch.rand(sampled_offsets.shape, device=sampled_offsets.device) < self.cfg.train.next_state_sample
        obs_mask = use_next.reshape((use_next.shape[0],) + (1,) * (sampled_waypoints.ndim - 1))
        waypoints = torch.where(obs_mask, next_obs, sampled_waypoints)
        offsets = torch.where(use_next, torch.ones_like(sampled_offsets), sampled_offsets)
        return waypoints, offsets, use_next

    @torch.no_grad()
    def augment(
        self,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        value_goals: torch.Tensor,
        actor_goals: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # The release applies one shared crop to these four fields. Sampled
        # multistep waypoints are deliberately not augmented.
        tensors = (obs, next_obs, value_goals, actor_goals)
        if obs.ndim != 4 or self.cfg.train.augmentation_probability == 0.0:
            return tensors
        if torch.rand((), device=obs.device) >= self.cfg.train.augmentation_probability:
            return tensors
        tensors = tuple(tensor.float() for tensor in tensors)
        channels = [tensor.shape[1] for tensor in tensors]
        augmented = self._model._augmentator(torch.cat(tensors, dim=1))
        return torch.split(augmented, channels, dim=1)

    def update(self, replay_buffer, step: int) -> Dict[str, torch.Tensor]:
        batch = replay_buffer["train"].sample(self.cfg.train.batch_size)
        actor_goal_key = {
            "uniform_future": "uniform_future_observation",
            "geometric_future": "actor_future_observation",
        }[self.cfg.train.actor_goal_sampling]
        required = {
            "observation",
            "action",
            "future_observation",
            "intermediate_future_observation",
            "intermediate_future_offset",
            actor_goal_key,
        }
        missing = required - batch.keys()
        if "next" not in batch or "observation" not in batch["next"]:
            missing.add("next.observation")
        if missing:
            raise ValueError(
                "MQE requires transitions plus trajectory-aware critic, waypoint, and actor goals from ParallelBuffer; "
                f"missing batch keys: {sorted(missing)}"
            )

        obs = batch["observation"].to(self.device)
        action = batch["action"].to(self.device)
        next_obs = batch["next"]["observation"].to(self.device)
        value_goals = batch["future_observation"].to(self.device)
        waypoints = batch["intermediate_future_observation"].to(self.device)
        offsets = batch["intermediate_future_offset"].to(self.device)
        actor_goals = batch[actor_goal_key].to(self.device)
        random_goals = None
        if self.cfg.train.actor_random_goal_prob > 0.0:
            random_goals = replay_buffer["train"].sample_random_observations(self.cfg.train.batch_size).to(self.device)
        actor_goals = self.mix_actor_goals(actor_goals, random_goals)

        self._model._obs_normalizer(obs)
        with torch.no_grad(), eval_mode(self._model._obs_normalizer):
            obs = self._model._obs_normalizer(obs)
            next_obs = self._model._obs_normalizer(next_obs)
            waypoints = self._model._obs_normalizer(waypoints)
            value_goals = self._model._obs_normalizer(value_goals)
            actor_goals = self._model._obs_normalizer(actor_goals)

        obs, next_obs, value_goals, actor_goals = self.augment(obs, next_obs, value_goals, actor_goals)
        # In the release, next observations are augmented by the dataset
        # before the Bernoulli one-step/multistep waypoint choice is made.
        waypoints, offsets, _ = self.select_waypoints(next_obs, waypoints, offsets)
        torch.compiler.cudagraph_mark_step_begin()
        for module in self.critic_modules:
            module.requires_grad_(False)
        actor_metrics = self.update_actor(obs, action, actor_goals)
        for module in self.critic_modules:
            module.requires_grad_(True)
        critic_metrics = self.update_critic(obs, action, waypoints, value_goals, offsets)
        metrics = actor_metrics | critic_metrics
        if not torch.isfinite(torch.stack(tuple(metrics.values()))).all():
            raise FloatingPointError(f"MQE produced non-finite training metrics at update {step + 1}")
        return metrics

    def update_actor(self, obs: torch.Tensor, action: torch.Tensor, goals: torch.Tensor) -> Dict[str, torch.Tensor]:
        dist = self._model._actor(self._model.encode_actor(obs, goals), self._model.cfg.actor_std)
        proposed_action = dist.mean.clamp(-1.0, 1.0)
        qs = self._model._critic(
            self._model._phi_encoder(obs),
            proposed_action,
            self._model.encode_goals(goals),
        )
        q = qs.min(dim=0).values
        q_abs_mean = q.abs().mean()
        q_loss = -q.mean()
        if self.cfg.train.normalize_q_loss:
            q_loss = q_loss / (q_abs_mean.detach() + 1e-6)
        log_prob = dist.log_prob(action).sum(dim=-1)
        bc_loss = -self.cfg.train.alpha * log_prob.mean()
        actor_loss = q_loss + bc_loss

        self.actor_optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_optimizer.step()
        with torch.no_grad():
            return {
                "actor_loss": actor_loss.detach(),
                "q_loss": q_loss.detach(),
                "bc_loss": bc_loss.detach(),
                "q_mean": q.mean().detach(),
                "q_abs_mean": q_abs_mean.detach(),
                "bc_log_prob": log_prob.mean().detach(),
                "action_mse": F.mse_loss(dist.mean, action).detach(),
                "actor_std": dist.scale.mean().detach(),
            }

    def critic_terms_from_representations(
        self,
        phi: torch.Tensor,
        psi_states: torch.Tensor,
        psi_waypoints: torch.Tensor,
        psi_goals: torch.Tensor,
        waypoint_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        critic = self._model._critic
        distances = critic.pairwise_distances(phi, psi_goals)
        waypoint_distances = critic.mrn_distance(psi_waypoints[:, :, None, :], psi_goals[:, None, :, :]).detach()
        delta = distances - waypoint_distances
        mask = delta > self.cfg.train.backup_threshold
        clipped = torch.where(mask, torch.full_like(delta, self.cfg.train.backup_threshold), delta)
        steps = waypoint_offsets.to(distances.dtype)[None, :, None]
        discounts = self.cfg.train.discount**steps
        divergence = torch.where(mask, delta, discounts * torch.exp(clipped) - distances)
        diagonal = torch.diagonal(divergence, dim1=1, dim2=2).unsqueeze(-1)
        mixed = divergence * (1.0 - self.cfg.train.diag_backup) + diagonal * self.cfg.train.diag_backup
        backup_loss = mixed.mean()

        optim_value = 1.0 - waypoint_distances + math.log(self.cfg.train.discount) * steps
        optim_diagonal = torch.diagonal(optim_value, dim1=1, dim2=2).unsqueeze(-1)
        optim_mixed = optim_value * (1.0 - self.cfg.train.diag_backup) + optim_diagonal * self.cfg.train.diag_backup
        optim_backup = optim_mixed.mean()

        action_distance = critic.mrn_distance(psi_states, phi)
        action_invariance_loss = (torch.exp(-action_distance) - 1.0).square().mean()
        intermediates = {
            "distances": distances,
            "waypoint_distances": waypoint_distances,
            "delta": delta,
            "optim_backup": optim_backup,
        }
        return backup_loss, action_invariance_loss, intermediates

    def critic_loss(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        waypoints: torch.Tensor,
        goals: torch.Tensor,
        waypoint_offsets: torch.Tensor,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        critic = self._model._critic
        phi = critic.action_representations(self._model._phi_encoder(obs), action)
        psi_states = critic.state_representations(self._model.encode_goals(obs))
        psi_waypoints = critic.state_representations(self._model.encode_goals(waypoints))
        psi_goals = critic.state_representations(self._model.encode_goals(goals))
        backup_loss, invariance_loss, intermediates = self.critic_terms_from_representations(
            phi, psi_states, psi_waypoints, psi_goals, waypoint_offsets
        )
        critic_loss = backup_loss + invariance_loss

        with torch.no_grad():
            distances = intermediates["distances"]
            waypoint_distances = intermediates["waypoint_distances"]
            logits = -distances.mean(dim=0)
            batch_size = obs.shape[0]
            identity = torch.eye(batch_size, device=obs.device, dtype=torch.bool)
            negative_logits = (logits.sum() - logits.diagonal().sum()) / (batch_size * (batch_size - 1))
            categorical_accuracy = (logits.argmax(dim=1) == torch.arange(batch_size, device=obs.device)).float().mean()
            metrics = {
                "critic_loss": critic_loss.detach(),
                "backup_loss": backup_loss.detach(),
                "backup_optim_loss": (backup_loss - intermediates["optim_backup"]).detach(),
                "action_invariance_loss": invariance_loss.detach(),
                "binary_accuracy": ((logits > 0) == identity).float().mean().detach(),
                "categorical_accuracy": categorical_accuracy.detach(),
                "logits_pos": logits.diagonal().mean().detach(),
                "logits_neg": negative_logits.detach(),
                "logits_mean": logits.mean().detach(),
                "distance_mean": distances.mean().detach(),
                "phi_magnitude": phi.abs().mean().detach(),
                "psi_state_magnitude": psi_states.abs().mean().detach(),
                "biggest_diff_in_distance": (distances - waypoint_distances).max().detach(),
            }
        return critic_loss, metrics

    def update_critic(
        self,
        obs: torch.Tensor,
        action: torch.Tensor,
        waypoints: torch.Tensor,
        goals: torch.Tensor,
        waypoint_offsets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        critic_loss, metrics = self.critic_loss(obs, action, waypoints, goals, waypoint_offsets)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()
        return metrics

    @classmethod
    def load(cls, path: str, device: str | None = None):
        path = Path(path)
        with (path / "config.json").open() as file:
            loaded_config = json.load(file)
        if device is not None:
            loaded_config["model"]["device"] = device
        with (path / "init_kwargs.json").open() as file:
            args = json.load(file)
        config = cls.config_class(**loaded_config)
        agent = config.build(json_to_space(args["obs_space"]), args["action_dim"])
        optimizers = torch.load(str(path / "optimizers.pth"), weights_only=True)
        for key, state_dict in optimizers.items():
            getattr(agent, key).load_state_dict(state_dict)
        safetensors.torch.load_model(agent._model, path / "model/model.safetensors", device=device)
        agent._model.train()
        agent._model.requires_grad_(True)
        return agent

    def save(self, output_folder: str) -> None:
        output_folder = Path(output_folder)
        output_folder.mkdir(exist_ok=True, parents=True)
        with (output_folder / "config.json").open("w+") as file:
            json.dump(self.cfg.model_dump(), file, indent=4)
        torch.save(self.optimizer_dict, output_folder / "optimizers.pth")
        model_folder = output_folder / "model"
        model_folder.mkdir(exist_ok=True)
        self._model.save(str(model_folder))
        init_kwargs = {"obs_space": space_to_json(self.obs_space), "action_dim": self.action_dim}
        with (output_folder / "init_kwargs.json").open("w") as file:
            json.dump(init_kwargs, file, indent=4)
