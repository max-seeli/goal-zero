"""Evaluate a policy after inferring one task vector from labelled replay transitions."""

import typing as tp

import numpy as np
import pydantic
import torch

from metamotivo.base import BaseConfig
from metamotivo.base_model import extract_model
from metamotivo.envs.manipulation_custom import ManipulationRewardTaskConfig
from metamotivo.envs.maze_custom import MazeRewardTaskConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.reward_examples import label_reward_examples, sample_reward_examples
from metamotivo.nn_models import eval_mode
from metamotivo.utils import set_seed_everywhere

RewardTask = str | MazeRewardTaskConfig | ManipulationRewardTaskConfig


class RewardInferenceEvalConfig(BaseConfig):
    name: tp.Literal["reward_inference_eval"] = "reward_inference_eval"
    name_in_logs: str = "reward_inference"
    env: OGBenchEnvConfig
    tasks: list[RewardTask]
    num_episodes: int = pydantic.Field(default=10, gt=0)
    num_reward_examples: int = pydantic.Field(default=10_000, gt=0)
    reward_scale: float = pydantic.Field(default=1.0, gt=0)
    reward_shift: float = 0.0

    def model_post_init(self, context):
        del context
        if not self.tasks:
            raise ValueError("Provide at least one evaluation task")
        self.env.validate_evaluation_tasks(self.tasks)

    def build(self):
        return RewardInferenceEvaluation(self)


class RewardInferenceEvaluation:
    def __init__(self, config: RewardInferenceEvalConfig):
        self.cfg = config

    def _run_episode(self, env, model, context, seed):
        set_seed_everywhere(seed)
        observation, info = env.reset(seed=seed)
        result = {"reward": 0.0, "length": 0.0, "success": float(bool(info.get("success", False))), "evaluation_seed": float(seed)}
        terminated = truncated = False
        while not (terminated or truncated or result["success"]):
            obs = torch.as_tensor(observation, device=model.device, dtype=torch.float32).unsqueeze(0)
            action = model.act(obs, context, mean=True).cpu().numpy()[0]
            observation, reward, terminated, truncated, info = env.step(action)
            result["reward"] += float(reward)
            result["length"] += 1
            result["success"] = float(bool(result["success"] or info.get("success", False)))
            result.update(info.get("goal_zero/episode_metrics", {}))
        return result

    @torch.no_grad()
    def prepare_task(self, model, examples, task):
        """Label replay examples and infer the task context used by the policy."""
        rewards = label_reward_examples(self.cfg.env, task, examples, self.cfg.reward_scale, self.cfg.reward_shift)
        context = model.reward_inference(
            examples.observations.to(model.device), rewards.to(device=model.device, dtype=torch.float32).unsqueeze(1)
        ).reshape(1, -1)
        if not torch.isfinite(context).all():
            raise ValueError(f"Nonfinite reward inference for {self.cfg.env.task_id(task)}")
        return context

    @torch.no_grad()
    def run(self, *, timestep, agent_or_model, replay_buffer, logger, **kwargs):
        del kwargs
        model = extract_model(agent_or_model)
        examples = sample_reward_examples(replay_buffer, self.cfg.num_reward_examples, self.cfg.env.seed)
        metrics, scalars = {}, {}
        with eval_mode(model):
            for task in self.cfg.tasks:
                task_id = self.cfg.env.task_id(task)
                context = self.prepare_task(model, examples, task)
                env = self.cfg.env.evaluation_task(task)
                try:
                    episodes = [self._run_episode(env, model, context, self.cfg.env.seed + i) for i in range(self.cfg.num_episodes)]
                finally:
                    env.close()
                values = {key: [episode[key] for episode in episodes] for key in episodes[0]}
                metrics[task_id] = values
                scalars.update({f"{task_id}/{key}": float(np.mean(value)) for key, value in values.items()})
                if logger is not None:
                    logger.log({**values, "task": [task_id] * len(episodes), "timestep": [timestep] * len(episodes)})
        for key in ("reward", "success"):
            scalars[f"eval/{key}"] = float(np.mean([np.mean(values[key]) for values in metrics.values()]))
        return metrics, scalars
