# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Reference-derived portions: Copyright (c) 2026 Stefan Stojanovic, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

"""Two-stage FB pi-Switch training from reward-free offline replay.

Equations (9), (11), (12) of https://arxiv.org/abs/2605.13207. Sampling,
double critics, AWR clipping, and the proxy follow the authors' experiments:
https://github.com/stestoKTH/switching-successor-measures.
"""

import json
from pathlib import Path
from typing import Literal

import pydantic
import safetensors.torch
import torch

from metamotivo.base import BaseConfig
from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json

from .model import FBPiSwitchModelConfig, switching_advantage


class FBPiSwitchTrainConfig(BaseConfig):
    lr: float = 3e-4
    batch_size: int = pydantic.Field(default=1024, gt=1)
    discount: float = pydantic.Field(default=0.99, gt=0, lt=1)
    target_tau: float = 0.005
    expectile: float = pydantic.Field(default=0.7, ge=0.5, lt=1)
    ortho_coef: float = 1e-4
    alpha: float = 3.0
    high_alpha: float = 0.1
    latent_random_prob: float = pydantic.Field(default=0.5, ge=0, le=1)
    covariance_regularization: float = pydantic.Field(default=0.0, ge=0)
    advantage_proxy: bool = True
    reference_direction_broadcast: bool = True
    pretrain_steps: int = pydantic.Field(default=1_000_000, gt=0)
    stage: Literal["representation", "hierarchy"] = "representation"


class FBPiSwitchAgentConfig(BaseConfig):
    name: Literal["FBPiSwitchAgent"] = "FBPiSwitchAgent"
    model: FBPiSwitchModelConfig = FBPiSwitchModelConfig()
    train: FBPiSwitchTrainConfig = FBPiSwitchTrainConfig()
    compile: bool = True

    def build(self, obs_space, action_dim):
        return FBPiSwitchAgent(obs_space, action_dim, self)

    @property
    def object_class(self):
        return FBPiSwitchAgent


def expectile_loss(residual, advantage, expectile):
    return (torch.where(advantage >= 0, expectile, 1 - expectile) * residual.square()).mean()


def awr_loss(dist, targets, advantage, alpha):
    # Average heads after exponentiation, matching the reference implementation.
    weights = (alpha * advantage).clamp(max=5).exp()
    return -(weights * dist.log_prob(targets)).mean()


class FBPiSwitchAgent:
    config_class = FBPiSwitchAgentConfig

    def __init__(self, obs_space, action_dim, cfg):
        self.cfg, self.obs_space, self.action_dim = cfg, obs_space, action_dim
        self._model = cfg.model.build(obs_space, action_dim)
        self.optimizer = torch.optim.Adam(
            list(self._model._forward.parameters()) + list(self._model._backward.parameters()) + list(self._model._actor.parameters()),
            lr=cfg.train.lr,
        )
        self.high_optimizer = torch.optim.Adam(self._model._high_actor.parameters(), lr=cfg.train.lr)
        self.set_stage(cfg.train.stage)
        if cfg.compile:
            self.representation_loss = torch.compile(self.representation_loss)
            self.low_actor_loss = torch.compile(self.low_actor_loss)
            self.high_actor_loss = torch.compile(self.high_actor_loss)

    @property
    def device(self):
        return self._model.device

    def set_stage(self, stage):
        self.cfg = self.cfg.model_copy(update={"train": self.cfg.train.model_copy(update={"stage": stage})})
        self._model.train(True)
        self._model.requires_grad_(False)
        modules = (self._model._high_actor,) if stage == "hierarchy" else (self._model._forward, self._model._backward, self._model._actor)
        for module in modules:
            module.requires_grad_(True)

    @torch.no_grad()
    def mix_goals(self, obs, future):
        """Current/future/random state probabilities 0.2/0.5/0.3."""
        draw = torch.rand(len(obs), 1, device=self.device)
        random_goals = obs[torch.randperm(len(obs), device=self.device)]
        return torch.where(draw < 0.2, obs, torch.where(draw < 0.7, future, random_goals))

    @torch.no_grad()
    def sample_latents(self, goals):
        z = self._model._backward(goals)
        random = torch.randn_like(z)
        mask = torch.rand(len(z), 1, device=self.device) < self.cfg.train.latent_random_prob
        return torch.where(mask, random, z)

    def representation_loss(self, obs, next_obs, goals, z):
        model, cfg = self._model, self.cfg.train
        goal_b = model._backward(goals)
        b = model._backward(obs)
        f = model.forward_representation(obs, z)
        estimates = (f * goal_b).sum(-1)
        with torch.no_grad():
            target_f = model.forward_representation(next_obs, z, target=True)
            indicator = (obs == goals).all(-1).float()
            targets = indicator + cfg.discount * (target_f * goal_b.detach()).sum(-1)
            covariance = b.T @ b / len(obs)
            covariance = covariance + cfg.covariance_regularization * torch.eye(covariance.shape[0], device=self.device)
            # The reference scales the covariance-normalized intrinsic reward by d.
            reward_z = (torch.linalg.solve(covariance, b.T).T * z).sum(-1) / model.cfg.archi.z_dim
            next_v = (model.forward_representation(next_obs, z) * z).sum(-1).min(0).values
            v = (f.detach() * z).sum(-1).mean(0)
            # The upstream implementation uses reward_z[:, None], broadcasting
            # the direction weights over every reward/transition pair. Keep this
            # behavior explicit; the paper's per-transition formula uses vectors.
            direction_reward = reward_z[:, None] if cfg.reference_direction_broadcast else reward_z
            advantage = direction_reward + cfg.discount * next_v - v
        residual = targets - estimates
        if cfg.reference_direction_broadcast:
            residual = residual[:, None, :]
        rep_loss = 2 * expectile_loss(residual, advantage, cfg.expectile)
        gram = b @ b.T
        off_diagonal = gram.square().sum() - gram.diagonal().square().sum()
        ortho_loss = off_diagonal / len(obs) ** 2 - 2 * b.square().sum(-1).mean()
        return rep_loss, ortho_loss

    def low_actor_loss(self, obs, next_obs, action, z):
        with torch.no_grad():
            f = self._model.forward_representation(obs, z)
            next_f = self._model.forward_representation(next_obs, z)
            advantage = ((next_f - f) * z).sum(-1).mean(0)
        return awr_loss(self._model.policy(obs, z), action, advantage, self.cfg.train.alpha)

    def high_actor_loss(self, obs, subgoals, z):
        model = self._model
        with torch.no_grad():
            z_w = model._backward(subgoals)
            advantage = switching_advantage(
                model.forward_representation(obs, z_w),
                model.forward_representation(subgoals, z_w),
                model.forward_representation(subgoals, z),
                model.forward_representation(obs, z),
                z_w,
                z,
                proxy=self.cfg.train.advantage_proxy,
            )
        return awr_loss(model.policy(obs, z, high=True), model.project_z(z_w), advantage, self.cfg.train.high_alpha)

    def update(self, replay_buffer, step):
        del step
        cfg = self.cfg.train
        batch = replay_buffer["train"].sample(cfg.batch_size)
        obs = batch["observation"].to(self.device)
        future = batch["future_observation"].to(self.device)
        uniform_future = batch["uniform_future_observation"].to(self.device)
        if cfg.stage == "hierarchy":
            z = self.sample_latents(uniform_future)
            loss = self.high_actor_loss(obs, future, z)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FB pi-Switch high-level loss")
            self.high_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.high_optimizer.step()
            return {"high_actor_loss": loss.detach()}

        next_obs = batch["next"]["observation"].to(self.device)
        action = batch["action"].to(self.device)
        # Geometric value goals include offset zero; ParallelBuffer starts at one.
        future = torch.where(torch.rand(len(obs), 1, device=self.device) < 1 - cfg.discount, obs, future)
        goals = self.mix_goals(obs, future)
        # Intention goals come from an independent replay batch (Appendix C).
        intentions = replay_buffer["train"].sample(cfg.batch_size)
        intent_obs = intentions["observation"].to(self.device)
        intent_future = intentions["future_observation"].to(self.device)
        intent_future = torch.where(torch.rand(len(obs), 1, device=self.device) < 1 - cfg.discount, intent_obs, intent_future)
        z = self.sample_latents(self.mix_goals(intent_obs, intent_future))
        rep_loss, ortho_loss = self.representation_loss(obs, next_obs, goals, z)
        actor_z = self.sample_latents(self.mix_goals(obs, uniform_future))
        actor_loss = self.low_actor_loss(obs, next_obs, action, actor_z)
        loss = rep_loss + cfg.ortho_coef * ortho_loss + actor_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite FB pi-Switch representation/low-level loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            for source, target in zip(self._model._forward.parameters(), self._model._target_forward.parameters()):
                target.lerp_(source, cfg.target_tau)
        return {"representation_loss": rep_loss.detach(), "ortho_loss": ortho_loss.detach(), "actor_loss": actor_loss.detach()}

    def save(self, output_folder):
        path = Path(output_folder)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(self.cfg.model_dump_json(indent=2))
        (path / "init_kwargs.json").write_text(json.dumps({"obs_space": space_to_json(self.obs_space), "action_dim": self.action_dim}))
        torch.save({"optimizer": self.optimizer.state_dict(), "high_optimizer": self.high_optimizer.state_dict()}, path / "optimizers.pth")
        (path / "model").mkdir(exist_ok=True)
        self._model.save(str(path / "model"))

    @classmethod
    def load(cls, path, device=None):
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        if device is not None:
            config["model"]["device"] = device
        args = json.loads((path / "init_kwargs.json").read_text())
        agent = cls.config_class.model_validate(config).build(json_to_space(args["obs_space"]), args["action_dim"])
        safetensors.torch.load_model(agent._model, path / "model" / "model.safetensors", device=agent.device)
        for key, state in torch.load(path / "optimizers.pth", map_location=agent.device, weights_only=True).items():
            getattr(agent, key).load_state_dict(state)
        return agent
