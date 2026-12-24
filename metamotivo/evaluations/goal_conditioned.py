"""Evaluate goal-conditioned policies on environment or maximum-reward replay goals."""

import typing as tp

import numpy as np
import pydantic
import torch

from metamotivo.agents.gas.goal_conditioned import GASGoalController
from metamotivo.agents.gas.graph import GASRadiusGraphConfig, GASTEDiscretizerConfig, build_gas_graph
from metamotivo.base import BaseConfig
from metamotivo.base_model import extract_model
from metamotivo.envs.manipulation_custom import MANIPULATION_TASK_TYPES, ManipulationRewardTaskConfig
from metamotivo.envs.maze_custom import MAZE_TASK_TYPES, MazeRewardTaskConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.reward_examples import RewardExamples, label_reward_examples, sample_reward_examples
from metamotivo.nn_models import eval_mode
from metamotivo.utils import set_seed_everywhere


class GoalConditionedEvalConfig(BaseConfig):
    name: tp.Literal["goal_conditioned_eval"] = "goal_conditioned_eval"
    name_in_logs: str = "goal_conditioned"
    env: OGBenchEnvConfig
    tasks: list[str | MazeRewardTaskConfig | ManipulationRewardTaskConfig]
    num_episodes: int = pydantic.Field(default=10, gt=0)
    goal_source: tp.Literal["environment", "max_reward_example"] = "environment"
    num_reward_examples: int = pydantic.Field(default=10_000, gt=0)
    search: bool = False
    discretizer: GASTEDiscretizerConfig | None = None
    graph: GASRadiusGraphConfig | None = None

    def model_post_init(self, context):
        del context
        if not self.tasks:
            raise ValueError("Provide at least one evaluation task")
        self.env.validate_evaluation_tasks(self.tasks)
        if any(isinstance(task, MAZE_TASK_TYPES + MANIPULATION_TASK_TYPES) for task in self.tasks):
            if self.goal_source != "max_reward_example":
                raise ValueError("Custom reward tasks require goal_source='max_reward_example'")
        if self.goal_source == "max_reward_example" and self.env.obs_type != "state":
            raise ValueError("Reward-example goals require state observations")
        if self.search:
            if self.env.obs_type != "state" or self.discretizer is None or self.graph is None:
                raise ValueError("GAS search requires state observations, a discretizer, and a graph")
            if self.discretizer.horizon != self.graph.horizon:
                raise ValueError("GAS discretization and graph horizons must match")
        elif self.discretizer is not None or self.graph is not None:
            raise ValueError("Graph configuration requires search=True")

    def build(self):
        return GoalConditionedEvaluation(self)


class GoalConditionedEvaluation:
    def __init__(self, config: GoalConditionedEvalConfig):
        self.cfg = config

    def _select_reward_goal(
        self, task: str | MazeRewardTaskConfig | ManipulationRewardTaskConfig, examples: RewardExamples
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Select the full replay observation; ties choose the first maximum."""
        rewards = label_reward_examples(self.cfg.env, task, examples, scale=1.0, shift=0.0)
        index = int(rewards.argmax())
        return examples.observations[index], {
            "selected_goal_example_index": float(index),
            "selected_goal_reward": float(rewards[index]),
        }

    def _run_episode(self, env, model, controller, seed: int, *, goal: torch.Tensor | None = None) -> dict[str, float]:
        set_seed_everywhere(seed)
        observation, info = env.reset(seed=seed)
        if goal is None:
            goal = self.cfg.env.goal_observation(info["goal"])
        context = torch.as_tensor(goal, device=model.device, dtype=torch.float32).unsqueeze(0)
        if controller is not None:
            initial = torch.as_tensor(observation, device=model.device, dtype=torch.float32).unsqueeze(0)
            controller.reset(
                model.state_representations(initial)[0, 0].cpu().numpy(),
                model.state_representations(context)[0, 0].cpu().numpy(),
            )
        result = {"reward": 0.0, "length": 0.0, "success": float(bool(info.get("success", False))), "evaluation_seed": float(seed)}
        result.update(info.get("goal_zero/episode_metrics", {}))
        terminated = truncated = False
        while not (terminated or truncated or result["success"]):
            obs = torch.as_tensor(observation, device=model.device, dtype=torch.float32).unsqueeze(0)
            if controller is None:
                action = model.act(obs, context, mean=True)
            else:
                target = controller.plan(model.state_representations(obs)[0, 0].cpu().numpy())
                action = model.act_latent_goal(
                    obs, torch.as_tensor(target, device=model.device, dtype=torch.float32).unsqueeze(0), mean=True
                )
            observation, reward, terminated, truncated, info = env.step(action.cpu().numpy()[0])
            result["reward"] += float(reward)
            result["length"] += 1
            result["success"] = float(bool(result["success"] or info.get("success", False)))
            result.update(info.get("goal_zero/episode_metrics", {}))
        return result

    @torch.no_grad()
    def run(self, *, timestep, agent_or_model, replay_buffer, logger, **kwargs):
        del kwargs
        model = extract_model(agent_or_model)
        controller = None
        metrics, scalars = {}, {}
        examples = None
        if self.cfg.goal_source == "max_reward_example":
            examples = sample_reward_examples(replay_buffer, self.cfg.num_reward_examples, self.cfg.env.seed)
        with eval_mode(model):
            if self.cfg.search:
                nodes = self.cfg.discretizer.build().discretize(replay_buffer, model)
                graph = build_gas_graph(nodes, self.cfg.graph)
                controller = GASGoalController(graph, self.cfg.graph.horizon)
            for task in self.cfg.tasks:
                task_id = self.cfg.env.task_id(task)
                goal, goal_metrics = None, {}
                if examples is not None:
                    goal, goal_metrics = self._select_reward_goal(task, examples)
                env = self.cfg.env.evaluation_task(task)
                try:
                    episodes = [
                        self._run_episode(env, model, controller, self.cfg.env.seed + i, goal=goal) for i in range(self.cfg.num_episodes)
                    ]
                finally:
                    env.close()
                values = {key: [episode[key] for episode in episodes] for key in episodes[0]}
                values.update({key: [value] * len(episodes) for key, value in goal_metrics.items()})
                metrics[task_id] = values
                scalars.update({f"{task_id}/{key}": float(np.mean(value)) for key, value in values.items()})
                if logger is not None:
                    logger.log({**values, "task": [task_id] * len(episodes), "timestep": [timestep] * len(episodes)})
        for key in ("reward", "success"):
            scalars[f"eval/{key}"] = float(np.mean([np.mean(values[key]) for values in metrics.values()]))
        return metrics, scalars
