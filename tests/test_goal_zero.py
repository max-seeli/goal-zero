import numpy as np
import pytest
import torch

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.buffers.transition import DictBuffer
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.goal_zero import (
    GoalZeroEvalConfig,
    GoalZeroEvaluation,
    GoalZeroEvaluationProblem,
)
from metamotivo.evaluations.reward_examples import label_reward_examples, sample_reward_examples
from metamotivo.goal_zero import (
    PlanningDecision,
    PolicyExecutionConfig,
    ReachabilityGraph,
    RewardExamples,
    UniformTrustGraphConfig,
)


@pytest.mark.parametrize("starts, expected", [([1], [1, 2]), ([0, 3], [0, 1, 2, 3]), ([], [])])
def test_graph_reachable_from_follows_directed_edges(starts, expected):
    observations = torch.arange(5.0).reshape(-1, 1)
    states = EncodedStates(observations, observations[None])
    adjacency = np.zeros((5, 5), dtype=bool)
    adjacency[[0, 1, 2, 4], [1, 2, 1, 0]] = True
    graph = ReachabilityGraph(states, adjacency, np.ones((5, 5)), {})
    start_mask = np.isin(np.arange(5), starts)
    np.testing.assert_array_equal(graph.reachable_from(start_mask), np.isin(np.arange(5), expected))
    np.testing.assert_array_equal(start_mask, np.isin(np.arange(5), starts))


def test_goal_zero_execution_defaults_and_explicit_override():
    env = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="antmaze-medium-navigate-singletask-task1-v0")
    default = GoalZeroEvalConfig(env=env, tasks=[env.task])
    assert default.execution_config.planning_strategy == "local_graph_value"
    assert default.execution_config.local_radius == 12.0
    assert default.execution_config.goal_lookahead == 5
    explicit = GoalZeroEvalConfig(
        env=env, tasks=[env.task], execution=PolicyExecutionConfig(planning_strategy="nearest_graph", local_radius=7.0, goal_lookahead=2)
    )
    assert explicit.execution_config.planning_strategy == "nearest_graph"
    assert explicit.execution_config.local_radius == 7.0
    assert explicit.execution_config.goal_lookahead == 2


@pytest.mark.parametrize("execution", [None, PolicyExecutionConfig(low_level_steps=3)])
def test_goal_zero_default_radius_tracks_graph_horizon(execution):
    env = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="antmaze-medium-navigate-singletask-task1-v0")
    config = GoalZeroEvalConfig(env=env, tasks=[env.task], graph={"name": "temporal_local", "horizon": 24}, execution=execution)
    assert config.execution_config.local_radius == 36.0
    restored = GoalZeroEvalConfig.model_validate_json(config.model_dump_json())
    assert restored.execution_config.local_radius == 36.0
    assert execution is None or execution.local_radius is None


def test_goal_zero_uniform_trust_default_radius():
    env = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="antmaze-medium-navigate-singletask-task1-v0")
    config = GoalZeroEvalConfig(env=env, tasks=[env.task], graph=UniformTrustGraphConfig())
    assert config.execution_config.local_radius == 8.0


@pytest.mark.parametrize("reward_scale", [0.0, -1.0, float("inf"), float("nan")])
def test_goal_zero_config_rejects_invalid_reward_scale(reward_scale):
    env_config = OGBenchEnvConfig(
        domain="antmaze-medium-navigate-v0",
        task="antmaze-medium-navigate-singletask-task1-v0",
    )
    with pytest.raises(ValueError, match="reward_scale"):
        GoalZeroEvalConfig(env=env_config, tasks=[env_config.task], reward_scale=reward_scale)


def test_prepared_problem_validates_graph_config_and_reward_distances():
    config = GoalZeroEvalConfig(
        env={"name": "ogbench", "domain": "antmaze-medium-navigate-v0", "task": "task"},
        graph={"name": "uniform_trust", "num_states": 3},
        num_reward_examples=2,
    )
    assert isinstance(config.graph, UniformTrustGraphConfig)

    nodes = torch.zeros(3, 2)
    examples = torch.zeros(2, 2)
    problem = GoalZeroEvaluationProblem(
        ReachabilityGraph(
            EncodedStates(nodes, torch.zeros(1, 3, 2)),
            ~np.eye(3, dtype=bool),
            np.ones((3, 3)),
            {},
        ),
        RewardExamples(examples, examples),
        EncodedStates(examples, torch.zeros(1, 2, 2)),
        torch.ones(3, 2),
    )
    evaluation = GoalZeroEvaluation(config)
    evaluation._validate_problem(problem)
    mismatched_config = config.model_copy(update={"graph": UniformTrustGraphConfig(num_states=4)})
    with pytest.raises(ValueError, match="node count"):
        GoalZeroEvaluation(mismatched_config)._validate_problem(problem)


class FakeRelabelConfig:
    def reward_labels(self, task, examples):
        assert task == "task"
        return examples.physics[:, :1]


def test_reward_examples_are_sampled_once_and_relabelled_with_scale_and_shift():
    batch = {
        "observation": torch.zeros(3, 2),
        "action": torch.tensor([[1.0], [2.0], [3.0]]),
        "reward": torch.tensor([[4.0], [5.0], [6.0]]),
        "next": {
            "observation": torch.arange(6, dtype=torch.float32).reshape(3, 2),
            "physics": torch.tensor([[10.0], [20.0], [30.0]]),
        },
    }
    replay = DictBuffer(batch)
    examples = sample_reward_examples({"train": replay}, 3, seed=0)
    torch.testing.assert_close(examples.physics[:, 0], torch.tensor([30.0, 20.0, 20.0]))
    rewards = label_reward_examples(
        FakeRelabelConfig(),
        "task",
        examples,
        shift=0.5,
        scale=0.1,
    )
    torch.testing.assert_close(rewards, torch.tensor([3.5, 2.5, 2.5], dtype=torch.float64))


class RecordingPolicy:
    device = "cpu"

    def __init__(self):
        self.goals = []

    def act_goal(self, obs, goal, mean=True):
        return self.act(obs, goal.observations, mean)

    def act(self, obs, z, mean=True):
        del obs, mean
        self.goals.append(z.clone())
        return torch.zeros((1, 1))


class RecordingController:
    def __init__(self):
        self.plan_calls = 0

    def plan(self, observation):
        del observation
        self.plan_calls += 1
        metrics = {
            "graph_num_nodes": 3.0,
            "graph_num_edges": 9.0,
            "graph_density": 1.0,
            "graph_strongly_connected": 1.0,
            "value_iterations": 1.0,
            "value_residual": 0.0,
            "selected_goal_reward": float(self.plan_calls),
            "selected_edge_score": 0.0,
        }
        return PlanningDecision(
            EncodedStates(torch.tensor([[float(self.plan_calls)]]), torch.tensor([[[float(self.plan_calls)]]])), 0, metrics
        )


class FixedLengthEnv:
    def __init__(self, length, success_step=None):
        self.max_length = length
        self.success_step = success_step
        self.reset_seed = None
        self.reset_random_value = None

    def reset(self, *, seed=None):
        self.reset_seed = seed
        self.reset_random_value = float(np.random.random())
        self.step_count = 0
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        del action
        self.step_count += 1
        success = self.step_count == self.success_step
        return (
            np.array([self.step_count], dtype=np.float32),
            1.0,
            False,
            self.step_count >= self.max_length,
            {"success": success},
        )


def test_goal_zero_rollout_holds_subgoal_and_stops_on_success():
    env_config = OGBenchEnvConfig(
        domain="antmaze-medium-navigate-v0",
        task="antmaze-medium-navigate-singletask-task1-v0",
    )
    evaluation = GoalZeroEvaluation(
        GoalZeroEvalConfig(
            env=env_config,
            tasks=[env_config.task],
            execution=PolicyExecutionConfig(low_level_steps=3, goal_lookahead=2),
        )
    )
    policy = RecordingPolicy()
    controller = RecordingController()
    env = FixedLengthEnv(7)
    result = evaluation._run_episode(env, policy, controller, seed=123)
    assert env.reset_seed == 123
    assert env.reset_random_value == pytest.approx(np.random.RandomState(123).random_sample())
    assert result == {"reward": 7.0, "length": 7.0, "success": 0.0, "evaluation_seed": 123.0}
    assert controller.plan_calls == 3
    assert [goal.item() for goal in policy.goals] == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0]

    policy = RecordingPolicy()
    controller = RecordingController()
    result = evaluation._run_episode(FixedLengthEnv(7, success_step=2), policy, controller)
    assert result == {"reward": 2.0, "length": 2.0, "success": 1.0}
    assert controller.plan_calls == 1
