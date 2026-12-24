# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.
# Goal-Zero modifications: see THIRD_PARTY_NOTICES.md; the Meta notice covers
# inherited evaluation structure, not authorship of the Goal-Zero method.

import math
import typing as tp
from dataclasses import dataclass, replace

import numpy as np
import pydantic
import torch
import tqdm

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.base import BaseConfig
from metamotivo.base_model import extract_model
from metamotivo.envs.manipulation_custom import ManipulationRewardTaskConfig
from metamotivo.envs.maze_custom import MazeRewardTaskConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.reward_examples import RewardExamples, label_reward_examples, sample_reward_examples
from metamotivo.goal_zero import (
    GoalZeroBackend,
    GoalZeroController,
    GoalZeroGraphConfig,
    MDPPlannerConfig,
    PolicyExecutionConfig,
    RBFRewardModelConfig,
    ReachabilityGraph,
    TemporalGraphConfig,
    TemporalLocalGraphConfig,
    build_graph,
    require_goal_zero_backend,
    symmetric_step_distances,
)
from metamotivo.goal_zero.discretization import high_reward_states
from metamotivo.goal_zero.graph import extend_graph
from metamotivo.nn_models import eval_mode
from metamotivo.utils import set_seed_everywhere


@dataclass(frozen=True)
class GoalZeroEvaluationProblem:
    """Checkpoint-specific tensors that can be reused across evaluation ablations."""

    offline_graph: ReachabilityGraph
    reward_examples: RewardExamples
    reward_states: EncodedStates
    reward_distances: torch.Tensor
    node_examples: RewardExamples | None = None

    @property
    def offline_nodes(self):
        return self.offline_graph.nodes

    def to(self, device):
        """Return a copy with graph and reward representations on device.

        Observations, graph matrices, reward distances and diagnostics stay shared.
        """
        return replace(
            self,
            offline_graph=replace(self.offline_graph, states=self.offline_graph.states.to(device)),
            reward_states=self.reward_states.to(device),
        )


class GoalZeroEvalConfig(BaseConfig):
    name: tp.Literal["goal_zero_eval"] = "goal_zero_eval"
    name_in_logs: str = "goal_zero"
    env: OGBenchEnvConfig
    tasks: list[str | MazeRewardTaskConfig | ManipulationRewardTaskConfig] = pydantic.Field(default_factory=list)
    num_episodes: int = 10
    num_reward_examples: int = 10_000
    num_high_reward_nodes: int = pydantic.Field(default=0, ge=0)
    reward_scale: float = 1.0
    reward_shift: float = 0.0
    node_reward_source: tp.Literal["kernel", "exact"] = "kernel"
    representation_batch_size: int = 4096
    reward_model: RBFRewardModelConfig = RBFRewardModelConfig()
    graph: GoalZeroGraphConfig = TemporalLocalGraphConfig()
    planner: MDPPlannerConfig = MDPPlannerConfig()
    execution: PolicyExecutionConfig | None = None
    disable_tqdm: bool = True

    def model_post_init(self, context) -> None:
        del context
        if self.env.obs_type != "state":
            raise ValueError("The initial Goal Zero implementation supports state observations only")
        if self.num_episodes <= 0 or self.num_reward_examples <= 0 or self.representation_batch_size <= 0:
            raise ValueError("Episode, reward-example, and representation batch sizes must be positive")
        if not math.isfinite(self.reward_scale) or self.reward_scale <= 0.0:
            raise ValueError("reward_scale must be positive and finite")
        if not math.isfinite(self.reward_shift):
            raise ValueError("reward_shift must be finite")
        if self.node_reward_source == "exact" and self.num_high_reward_nodes:
            raise ValueError("Exact node rewards require the unextended discretization")
        self.env.validate_evaluation_tasks(self.tasks)

    def build(self) -> "GoalZeroEvaluation":
        return GoalZeroEvaluation(self)

    @property
    def execution_config(self) -> PolicyExecutionConfig:
        execution = self.execution if self.execution is not None else PolicyExecutionConfig()
        return execution.resolve(self.graph)


def _reported_success(info: dict) -> bool:
    return bool(np.asarray(info.get("success", False)).any())


class GoalZeroEvaluation:
    def __init__(self, config: GoalZeroEvalConfig):
        self.cfg = config

    def label_reward_examples(self, task, examples):
        return label_reward_examples(self.cfg.env, task, examples, self.cfg.reward_scale, self.cfg.reward_shift)

    def _run_episode(
        self,
        env,
        model: GoalZeroBackend,
        controller: GoalZeroController,
        *,
        seed: int | None = None,
    ) -> dict[str, float]:
        if seed is not None:
            # OGBench reset also uses global random generators.
            set_seed_everywhere(seed)
        observation, info = env.reset(seed=seed) if seed is not None else env.reset()
        result = {"reward": 0.0, "length": 0.0, "success": float(_reported_success(info))}
        if seed is not None:
            result["evaluation_seed"] = float(seed)
        result.update(info.get("goal_zero/episode_metrics", {}))
        terminated = truncated = False
        while not (terminated or truncated or result["success"]):
            decision = controller.plan(torch.as_tensor(observation, dtype=torch.float32))
            for _ in range(self.cfg.execution_config.low_level_steps):
                obs = torch.as_tensor(observation, device=model.device, dtype=torch.float32).unsqueeze(0)
                action = model.act_goal(obs, decision.goal, mean=True).cpu().numpy()[0]
                observation, reward, terminated, truncated, info = env.step(action)
                result["reward"] += float(reward)
                result["length"] += 1
                result["success"] = float(bool(result["success"] or _reported_success(info)))
                result.update(info.get("goal_zero/episode_metrics", {}))
                if terminated or truncated or result["success"]:
                    break
        return result

    def prepare_problem(self, model: GoalZeroBackend, replay_buffer):
        graph = build_graph(model, replay_buffer, self.cfg.graph, self.cfg.representation_batch_size)
        examples = sample_reward_examples(replay_buffer, self.cfg.num_reward_examples, self.cfg.env.seed)
        reward_states = model.encode_states(examples.observations, self.cfg.representation_batch_size)
        distances = symmetric_step_distances(
            model, graph.states, reward_states, self.cfg.reward_model.distance_batch_size
        )
        node_examples = None
        if self.cfg.node_reward_source == "exact":
            data = replay_buffer["train"].get_ordered_transitions()
            indices = graph.diagnostics["representative_indices"]
            # Temporal representatives index source states; uniform nodes index next states.
            physics_key = "physics" if isinstance(self.cfg.graph, TemporalGraphConfig) else "next_physics"
            node_examples = RewardExamples(graph.nodes, data[physics_key][indices].detach().cpu())
        return GoalZeroEvaluationProblem(graph, examples, reward_states, distances, node_examples)

    @torch.no_grad()
    def prepare_task(self, model, problem: GoalZeroEvaluationProblem, task):
        """Label rewards and solve a task using the shared checkpoint geometry."""
        rewards = self.label_reward_examples(task, problem.reward_examples)
        reward_model = self.cfg.reward_model.build()
        reward_model.fit(problem.reward_states, rewards)
        offline_rewards = (
            self.label_reward_examples(task, problem.node_examples)
            if self.cfg.node_reward_source == "exact"
            else reward_model.predict_distances(problem.reward_distances)
        )
        graph = problem.offline_graph
        if self.cfg.num_high_reward_nodes:
            extra = high_reward_states(problem.reward_states, rewards, graph.nodes, self.cfg.num_high_reward_nodes)
            graph = extend_graph(model, graph, extra, self.cfg.graph)
            offline_rewards = torch.cat([offline_rewards, reward_model.predict(model, extra)])
        return GoalZeroController(
            model=model,
            offline_graph=graph,
            reward_model=reward_model,
            graph_cfg=self.cfg.graph,
            planner_cfg=self.cfg.planner,
            offline_rewards=offline_rewards,
            execution=self.cfg.execution_config,
        )

    def _validate_problem(self, problem: GoalZeroEvaluationProblem):
        graph = problem.offline_graph
        n = len(graph.nodes)
        if n < 2 or graph.adjacency.shape != (n, n) or graph.edge_distances.shape != (n, n):
            raise ValueError("Invalid cached graph shapes")
        if np.diag(graph.adjacency).any() or not graph.adjacency.any(1).all():
            raise ValueError("Cached graph has self edges or missing outgoing edges")
        if not np.isfinite(graph.edge_distances).all() or (graph.edge_distances < 0).any():
            raise ValueError("Invalid cached step distances")
        if not isinstance(self.cfg.graph, TemporalGraphConfig) and n != self.cfg.graph.num_states:
            raise ValueError("Cached uniform node count differs from configuration")
        if len(problem.reward_states) != self.cfg.num_reward_examples or problem.reward_distances.shape != (
            n, self.cfg.num_reward_examples
        ):
            raise ValueError("Cached reward example counts or distances differ")
        if not torch.isfinite(problem.reward_distances).all() or (problem.reward_distances < 0).any():
            raise ValueError("Invalid cached reward distances")
        if self.cfg.node_reward_source == "exact":
            if problem.node_examples is None or not torch.equal(problem.node_examples.observations, graph.nodes):
                raise ValueError("Exact node rewards require matching representative examples")

    @torch.no_grad()
    def run(self, *, timestep, agent_or_model, replay_buffer, logger, prepared_problem: GoalZeroEvaluationProblem | None = None):
        if not self.cfg.tasks:
            raise ValueError("Goal Zero evaluation requires at least one task")
        model = require_goal_zero_backend(extract_model(agent_or_model))
        metrics, scalars = {}, {}
        with eval_mode(model):
            if prepared_problem is None:
                problem = self.prepare_problem(model, replay_buffer)
            else:
                self._validate_problem(prepared_problem)
                problem = prepared_problem
            problem = problem.to(model.device)
            for task in tqdm.tqdm(self.cfg.tasks, leave=False, disable=self.cfg.disable_tqdm):
                task_id = self.cfg.env.task_id(task)
                controller = self.prepare_task(model, problem, task)
                env = self.cfg.env.evaluation_task(task)
                try:
                    episodes = [
                        self._run_episode(env, model, controller, seed=self.cfg.env.seed + index)
                        for index in range(self.cfg.num_episodes)
                    ]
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
