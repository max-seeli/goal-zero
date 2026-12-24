"""GAS learning objectives and native checkpoints (see THIRD_PARTY_NOTICES.md)."""

import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from metamotivo.agents.step_distance import checkpoint_distance_discount
from metamotivo.base import BaseConfig
from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json

from .dataset import GASDataset
from .model import GASModel, GASModelConfig, direction


class GASAgentTrainConfig(BaseConfig):
    stage: Literal["pipeline", "tdr", "policy"] = "pipeline"
    pretrain_steps: int = 1_000_000
    lr: float = 3e-4
    batch_size: int = 1024
    discount: float = 0.99
    tdr_expectile: float = 0.999
    expectile: float = 0.7
    tau: float = 0.005
    alpha: float = 1.0
    horizon: int = 8
    te_threshold: float = 0.99
    policy_objective: Literal["directional", "goal_iql"] = "directional"
    goal_success_radius: float = 1.0
    iql_temperature: float = 3.0
    iql_max_weight: float = 100.0
    retain_checkpoints: list[int] = []

    def model_post_init(self, context):
        if self.pretrain_steps <= 0 or self.batch_size <= 0 or self.horizon <= 0:
            raise ValueError("GAS steps, batch size, and horizon must be positive")
        if not math.isfinite(self.lr) or self.lr <= 0 or not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("Invalid GAS learning rate or BC coefficient")
        if not all(0 < x < 1 for x in (self.discount, self.tdr_expectile, self.expectile, self.tau)):
            raise ValueError("GAS discount, expectiles, and tau must be in (0, 1)")
        if not -1 <= self.te_threshold <= 1:
            raise ValueError("TE threshold must be in [-1, 1]")
        if not all(math.isfinite(x) and x > 0 for x in (self.goal_success_radius, self.iql_temperature, self.iql_max_weight)):
            raise ValueError("Goal IQL radius, temperature and maximum weight must be positive")


class GASAgentConfig(BaseConfig):
    name: Literal["GASAgent"] = "GASAgent"
    model: GASModelConfig = GASModelConfig()
    train: GASAgentTrainConfig = GASAgentTrainConfig()
    tdr_checkpoint: str | None = None
    cache_dir: str | None = None
    compile: bool = True
    cudagraphs: bool = False

    def model_post_init(self, context):
        if self.cudagraphs:
            raise ValueError("GAS does not support explicit CUDA graph capture; use compile instead")
        if (self.train.policy_objective == "goal_iql") != (self.model.goal_conditioning == "direction_distance"):
            raise ValueError("goal_iql requires direction_distance conditioning, and vice versa")

    def build(self, obs_space, action_dim):
        return GASAgent(obs_space, action_dim, self)

    @property
    def object_class(self):
        return GASAgent


def expectile_loss(advantage, difference, expectile):
    return torch.where(advantage >= 0, expectile, 1 - expectile) * difference.square()


class GASAgent:
    config_class = GASAgentConfig

    def __init__(self, obs_space, action_dim, cfg, *, restore=False):
        beta = cfg.model.distance_discount
        if beta is None:
            beta = (
                checkpoint_distance_discount(cfg.tdr_checkpoint) if cfg.tdr_checkpoint is not None and not restore else cfg.train.discount
            )
        self.cfg, self.obs_space, self.action_dim = cfg, obs_space, action_dim
        self._model = cfg.model.model_copy(update={"distance_discount": beta}).build(obs_space, action_dim)
        if cfg.tdr_checkpoint is not None and not restore:
            pretrained = GASModel.load(cfg.tdr_checkpoint, device=cfg.model.device)
            if pretrained.cfg.model_dump(exclude={"distance_discount"}) == cfg.model.model_dump(exclude={"distance_discount"}):
                self._model.load_state_dict(pretrained.state_dict())
            else:
                # A new controller head must not inherit incompatible policy tensors.
                self._model.tdr.load_state_dict(pretrained.tdr.state_dict(), strict=True)
                self._model.target_tdr.load_state_dict(pretrained.target_tdr.state_dict(), strict=True)
                self._model.tdr_updates.copy_(pretrained.tdr_updates)
        self._model.train()
        self._model.requires_grad_(True)
        self._model.target_tdr.requires_grad_(False)
        self._model.target_critics.requires_grad_(False)
        self._model.tdr.requires_grad_(cfg.train.stage != "policy")
        parameters = (
            list(self._model.tdr.parameters())
            if cfg.train.stage != "policy"
            else (
                list(self._model.value_net.parameters()) + list(self._model.critics.parameters()) + list(self._model.actor_net.parameters())
            )
        )
        self.optimizer = torch.optim.Adam(parameters, lr=cfg.train.lr)
        if cfg.train.stage == "policy" and not restore:
            # Upstream restores a global Optax Adam counter after TDR pretraining.
            # Low-level moments are still zero, but bias correction starts at that counter.
            updates = int(self._model.tdr_updates)
            if updates:
                for parameter in parameters:
                    self.optimizer.state[parameter] = {
                        "step": torch.tensor(float(updates)),
                        "exp_avg": torch.zeros_like(parameter),
                        "exp_avg_sq": torch.zeros_like(parameter),
                    }
        self.dataset = None
        self.expected_dataset_identity = None
        self.completed_updates = 0
        if cfg.compile:
            self.tdr_loss = torch.compile(self.tdr_loss, mode="reduce-overhead")
            self.policy_loss = torch.compile(self.policy_loss, mode="reduce-overhead")

    @property
    def device(self):
        return self._model.device

    def act(self, obs, z, mean=True):
        return self._model.act(obs, z, mean)

    def prepare_dataset(self, replay_buffer):
        if self.dataset is None:
            self.dataset = GASDataset.from_replay(replay_buffer["train"])
            if self.expected_dataset_identity is not None and self.dataset.identity != self.expected_dataset_identity:
                raise ValueError("GAS resume replay identity differs from the checkpoint's ordered episode selection")
            if self.cfg.train.stage == "policy":
                self.dataset.prepare(self._model, self.cfg.train.horizon, cache_dir=self.cfg.cache_dir)
        return self.dataset

    def tdr_loss(self, batch):
        model, cfg = self._model, self.cfg.train
        with torch.no_grad():
            next_values = model.tdr_values(batch["next_observations"], batch["goals"], target=True)
            targets = batch["rewards"] + cfg.discount * batch["masks"] * next_values
            pessimistic = batch["rewards"] + cfg.discount * batch["masks"] * next_values.min(0).values
            baseline = model.tdr_values(batch["observations"], batch["goals"], target=True).mean(0)
            advantage = pessimistic - baseline
        values = model.tdr_values(batch["observations"], batch["goals"])
        loss = expectile_loss(advantage, targets - values, cfg.tdr_expectile).mean(1).sum()
        return loss, {
            "tdr_loss": loss.detach(),
            "tdr_value_mean": values.mean().detach(),
            "tdr_accept_probability": (advantage >= 0).float().mean(),
        }

    def policy_loss(self, batch, skills=None):
        if self.cfg.train.policy_objective == "goal_iql":
            return self.goal_iql_loss(batch)
        model, cfg = self._model, self.cfg.train
        obs, actions, next_obs = batch["observations"], batch["actions"], batch["next_observations"]
        if skills is None:
            random = torch.randn_like(batch["phi_obs"])
            skills = random / (torch.linalg.vector_norm(random, dim=-1, keepdim=True) + 1e-10)
        rewards = ((batch["phi_next_obs"] - batch["phi_obs"]) * skills).sum(-1)
        with torch.no_grad():
            target_q = model.directional_critic(obs, actions, skills, target=True).min(0).values
            # Reference GAS deliberately bootstraps all low-level transitions, including episode ends.
            backup = rewards + cfg.discount * model.directional_values(next_obs, skills)
        value = model.directional_values(obs, skills)
        value_loss = expectile_loss(target_q - value, target_q - value, cfg.expectile).mean()
        q = model.directional_critic(obs, actions, skills)
        critic_loss = (q - backup).square().mean(1).sum()
        actor_skills = direction(batch["phi_obs"], batch["phi_goals"])
        distribution = model.actor_distribution(obs, actor_skills)
        # Keep the action gradient through Q without giving the actor loss a critic-parameter gradient.
        critic_params = {key: value.detach() for key, value in model.critics.named_parameters()}
        inputs = torch.cat([obs, actor_skills, distribution.mean.clamp(-1, 1)], -1)
        actor_q = (
            torch.stack(
                [
                    torch.func.functional_call(
                        net, {k.removeprefix(f"{i}."): v for k, v in critic_params.items() if k.startswith(f"{i}.")}, (inputs,)
                    ).squeeze(-1)
                    for i, net in enumerate(model.critics)
                ]
            )
            .min(0)
            .values
        )
        q_loss = -actor_q.mean() / (actor_q.abs().mean().detach() + 1e-6)
        bc_loss = -cfg.alpha * distribution.log_prob(actions).mean()
        actor_loss = q_loss + bc_loss
        return value_loss + critic_loss + actor_loss, {
            "value_loss": value_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "actor_q_loss": q_loss.detach(),
            "bc_loss": bc_loss.detach(),
            "intrinsic_reward_mean": rewards.mean().detach(),
        }

    def goal_iql_loss(self, batch):
        """Experimental goal-reaching IQL; the absolute latent goal stays fixed in backups."""
        model, cfg = self._model, self.cfg.train
        obs, actions, next_obs = batch["observations"], batch["actions"], batch["next_observations"]
        goal = batch["phi_goals"].detach()
        skills = model.goal_features(batch["phi_obs"].detach(), goal)
        next_skills = model.goal_features(batch["phi_next_obs"].detach(), goal)
        reached = torch.linalg.vector_norm(goal - batch["phi_next_obs"], dim=-1) <= cfg.goal_success_radius
        with torch.no_grad():
            target_q = model.directional_critic(obs, actions, skills, target=True).min(0).values
            continuation = (~reached).float() * batch["episode_masks"]
            backup = -torch.ones_like(target_q) + cfg.discount * continuation * model.directional_values(next_obs, next_skills)
            advantage = target_q - model.directional_values(obs, skills)
            weights = (cfg.iql_temperature * advantage).clamp(max=math.log(cfg.iql_max_weight)).exp()
        value = model.directional_values(obs, skills)
        value_loss = expectile_loss(target_q - value, target_q - value, cfg.expectile).mean()
        q = model.directional_critic(obs, actions, skills)
        critic_loss = (q - backup).square().mean(1).sum()
        actor_loss = -(weights * model.actor_distribution(obs, skills).log_prob(actions)).mean()
        return value_loss + critic_loss + actor_loss, {
            "value_loss": value_loss.detach(),
            "critic_loss": critic_loss.detach(),
            "actor_loss": actor_loss.detach(),
            "goal_backup_mean": backup.mean(),
            "goal_success_fraction": reached.float().mean(),
            "iql_weight_mean": weights.mean(),
        }

    def update(self, replay_buffer, step):
        del step
        if self.cfg.train.stage == "pipeline":
            raise ValueError("Use TrainConfig.build().train() for the staged GAS pipeline")
        dataset = self.prepare_dataset(replay_buffer)
        is_tdr = self.cfg.train.stage == "tdr"
        sample = dataset.sample_tdr if is_tdr else dataset.sample_policy
        batch = {k: v.to(self.device) for k, v in sample(self.cfg.train.batch_size, self.cfg.train.discount).items()}
        torch.compiler.cudagraph_mark_step_begin()
        loss, metrics = self.tdr_loss(batch) if is_tdr else self.policy_loss(batch)
        if not torch.isfinite(loss):
            raise RuntimeError("GAS produced a non-finite training loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Upstream target_update uses the online parameters BEFORE this optimizer step.
        with torch.no_grad():
            source = self._model.tdr if is_tdr else self._model.critics
            target = self._model.target_tdr if is_tdr else self._model.target_critics
            for online, delayed in zip(source.parameters(), target.parameters()):
                delayed.lerp_(online, self.cfg.train.tau)
        self.optimizer.step()
        if is_tdr:
            self._model.tdr_updates.add_(1)
        self.completed_updates += 1
        metrics["stage_tdr"] = torch.tensor(float(is_tdr), device=self.device)
        return metrics

    def save(self, output_folder):
        path = Path(output_folder)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(self.cfg.model_dump_json(indent=2))
        (path / "init_kwargs.json").write_text(json.dumps({"obs_space": space_to_json(self.obs_space), "action_dim": self.action_dim}))
        self._model.save(path / "model")
        numpy_state = np.random.get_state()
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "completed_updates": self.completed_updates,
                "dataset_identity": self.dataset.identity if self.dataset is not None else None,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                "numpy_rng": [numpy_state[0], torch.from_numpy(numpy_state[1].astype(np.int64)), *numpy_state[2:]],
            },
            path / "training.pt",
        )

    @classmethod
    def load(cls, path, device=None):
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        if device is not None:
            config["model"]["device"] = device
        cfg = GASAgentConfig(**config)
        kwargs = json.loads((path / "init_kwargs.json").read_text())
        agent = cls(json_to_space(kwargs["obs_space"]), kwargs["action_dim"], cfg, restore=True)
        restored_model = GASModel.load(path / "model", device=device)
        agent._model.load_state_dict(restored_model.state_dict())
        agent._model.cfg = restored_model.cfg.model_copy(
            update={
                "distance_discount": checkpoint_distance_discount(path / "model"),
            }
        )
        state = torch.load(path / "training.pt", map_location="cpu", weights_only=True)
        agent.optimizer.load_state_dict(state["optimizer"])
        agent.completed_updates = state["completed_updates"]
        agent.expected_dataset_identity = state.get("dataset_identity")
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] and agent.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        numpy_state = state["numpy_rng"]
        np.random.set_state((numpy_state[0], numpy_state[1].numpy().astype(np.uint32), *numpy_state[2:]))
        return agent
