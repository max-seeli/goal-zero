# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Repository contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# Upstream OGBench portions: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

import json
from pathlib import Path
from typing import Dict, Literal

import safetensors
import torch
import torch.nn.functional as F

from metamotivo.base import BaseConfig
from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json

from ...nn_models import eval_mode, weight_init
from .model import CRLModel, CRLModelConfig


class CRLAgentTrainConfig(BaseConfig):
    lr: float = 3e-4
    batch_size: int = 1024
    discount: float = 0.99
    alpha: float = 0.1
    actor_goal_sampling: Literal["uniform_future", "geometric_future"] = "uniform_future"
    actor_random_goal_prob: float = 0.0

    def model_post_init(self, context) -> None:
        del context
        if self.batch_size < 2:
            raise ValueError("CRL requires batch_size >= 2 to form contrastive negatives")
        if not 0.0 < self.discount < 1.0:
            raise ValueError("discount must be in (0, 1)")
        if self.alpha < 0:
            raise ValueError("alpha must be non-negative")
        if not 0.0 <= self.actor_random_goal_prob <= 1.0:
            raise ValueError("actor_random_goal_prob must be in [0, 1]")


class CRLAgentConfig(BaseConfig):
    name: Literal["CRLAgent"] = "CRLAgent"
    model: CRLModelConfig = CRLModelConfig()
    train: CRLAgentTrainConfig = CRLAgentTrainConfig()
    cudagraphs: bool = True
    compile: bool = True

    def build(self, obs_space, action_dim):
        return CRLAgent(obs_space, action_dim, self)

    @property
    def object_class(self):
        return CRLAgent


class CRLAgent:
    config_class = CRLAgentConfig

    def __init__(self, obs_space, action_dim, cfg: CRLAgentConfig):
        self.obs_space = obs_space
        self.action_dim = action_dim
        self.cfg = cfg
        self._model: CRLModel = cfg.model.model_copy(update={"distance_discount": cfg.train.discount}).build(obs_space, action_dim)
        self.setup_training()
        self.setup_compile()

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
        return (
            self._model._critic_state_encoder,
            self._model._critic_goal_encoder,
            self._model._critic,
        )

    def setup_training(self) -> None:
        self._model.train(True)
        self._model.requires_grad_(True)
        self._model.apply(weight_init)

        critic_parameters = (
            list(self._model._critic_state_encoder.parameters())
            + list(self._model._critic_goal_encoder.parameters())
            + list(self._model._critic.parameters())
        )
        actor_parameters = list(self._model._actor_encoder.parameters()) + list(self._model._actor.parameters())
        self.critic_optimizer = torch.optim.Adam(
            critic_parameters,
            lr=self.cfg.train.lr,
            capturable=self.cfg.cudagraphs and torch.device(self.device).type == "cuda",
        )
        self.actor_optimizer = torch.optim.Adam(
            actor_parameters,
            lr=self.cfg.train.lr,
            capturable=self.cfg.cudagraphs and torch.device(self.device).type == "cuda",
        )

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
    def mix_actor_goals(self, obs: torch.Tensor, future_goals: torch.Tensor) -> torch.Tensor:
        probability = self.cfg.train.actor_random_goal_prob
        if probability == 0.0:
            return future_goals
        random_goals = obs[torch.randperm(obs.shape[0], device=obs.device)]
        if probability == 1.0:
            return random_goals
        mask_shape = (obs.shape[0],) + (1,) * (obs.ndim - 1)
        mask = torch.rand(mask_shape, device=obs.device) < probability
        return torch.where(mask, random_goals, future_goals)

    @torch.no_grad()
    def augment(self, obs: torch.Tensor, value_goals: torch.Tensor, actor_goals: torch.Tensor):
        return (
            self._model._augmentator(obs),
            self._model._augmentator(value_goals),
            self._model._augmentator(actor_goals),
        )

    def update(self, replay_buffer, step: int) -> Dict[str, torch.Tensor]:
        del step
        batch = replay_buffer["train"].sample(self.cfg.train.batch_size)
        actor_goal_key = {
            "uniform_future": "uniform_future_observation",
            "geometric_future": "actor_future_observation",
        }[self.cfg.train.actor_goal_sampling]
        missing = {"future_observation", actor_goal_key} - batch.keys()
        if missing:
            raise ValueError(
                "CRL requires trajectory-aware critic and actor future goals from ParallelBuffer; "
                f"missing batch keys: {sorted(missing)}"
            )

        obs = batch["observation"].to(self.device)
        action = batch["action"].to(self.device)
        value_goals = batch["future_observation"].to(self.device)
        actor_goals = batch[actor_goal_key].to(self.device)
        actor_goals = self.mix_actor_goals(obs, actor_goals)

        self._model._obs_normalizer(obs)
        with torch.no_grad(), eval_mode(self._model._obs_normalizer):
            obs = self._model._obs_normalizer(obs)
            value_goals = self._model._obs_normalizer(value_goals)
            actor_goals = self._model._obs_normalizer(actor_goals)

        obs, value_goals, actor_goals = self.augment(obs, value_goals, actor_goals)
        torch.compiler.cudagraph_mark_step_begin()

        # Freeze critic parameters only while optimizing the actor. Autograd still
        # differentiates Q with respect to the proposed actions.
        for module in self.critic_modules:
            module.requires_grad_(False)
        actor_metrics = self.update_actor(obs, action, actor_goals)
        for module in self.critic_modules:
            module.requires_grad_(True)
        critic_metrics = self.update_critic(obs, action, value_goals)

        return actor_metrics | critic_metrics

    def update_actor(self, obs: torch.Tensor, action: torch.Tensor, goals: torch.Tensor) -> Dict[str, torch.Tensor]:
        actor_inputs = self._model.encode_actor(obs, goals)
        dist = self._model._actor(actor_inputs, self._model.cfg.actor_std)
        proposed_action = dist.mean.clamp(-1.0, 1.0)

        critic_obs = self._model._critic_state_encoder(obs)
        critic_goals = self._model._critic_goal_encoder(goals)
        qs = self._model._critic(critic_obs, proposed_action, critic_goals)
        q = qs.min(dim=0).values
        q_abs_mean = q.abs().mean()
        q_loss = -q.mean() / (q_abs_mean.detach() + 1e-6)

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

    def update_critic(self, obs: torch.Tensor, action: torch.Tensor, goals: torch.Tensor) -> Dict[str, torch.Tensor]:
        critic_obs = self._model._critic_state_encoder(obs)
        critic_goals = self._model._critic_goal_encoder(goals)
        phi, psi = self._model._critic.representations(critic_obs, action, critic_goals)
        logits = self._model._critic.pairwise_logits(phi, psi)

        batch_size = obs.shape[0]
        labels = torch.eye(batch_size, device=obs.device, dtype=logits.dtype)
        critic_loss = F.binary_cross_entropy_with_logits(logits, labels.expand_as(logits))

        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            mean_logits = logits.mean(dim=0)
            positive_logits = mean_logits.diagonal().mean()
            negative_logits = (mean_logits.sum() - mean_logits.diagonal().sum()) / (batch_size * (batch_size - 1))
            categorical_accuracy = (mean_logits.argmax(dim=1) == torch.arange(batch_size, device=obs.device)).float().mean()
            binary_accuracy = ((mean_logits > 0) == labels.bool()).float().mean()
            return {
                "contrastive_loss": critic_loss.detach(),
                "binary_accuracy": binary_accuracy.detach(),
                "categorical_accuracy": categorical_accuracy.detach(),
                "logits_pos": positive_logits.detach(),
                "logits_neg": negative_logits.detach(),
                "logits_mean": mean_logits.mean().detach(),
            }

    @classmethod
    def load(cls, path: str, device: str | None = None):
        path = Path(path)
        with (path / "config.json").open() as f:
            loaded_config = json.load(f)
        if device is not None:
            loaded_config["model"]["device"] = device

        with (path / "init_kwargs.json").open() as f:
            args = json.load(f)
        obs_space = json_to_space(args["obs_space"])
        action_dim = args["action_dim"]

        config = cls.config_class(**loaded_config)
        agent = config.build(obs_space, action_dim)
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
        with (output_folder / "config.json").open("w+") as f:
            json.dump(self.cfg.model_dump(), f, indent=4)
        torch.save(self.optimizer_dict, output_folder / "optimizers.pth")

        model_folder = output_folder / "model"
        model_folder.mkdir(exist_ok=True)
        self._model.save(str(model_folder))

        init_kwargs = {"obs_space": space_to_json(self.obs_space), "action_dim": self.action_dim}
        with (output_folder / "init_kwargs.json").open("w") as f:
            json.dump(init_kwargs, f, indent=4)
