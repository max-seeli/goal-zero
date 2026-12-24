from types import SimpleNamespace

import numpy as np
import pytest
import torch

from metamotivo.envs.maze_custom import ANTMAZE_REWARD_TASKS, ij_to_xy, raw_task_rewards
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.envs.utils.rollout import rollout
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.reward_examples import RewardExamples


class OneStepGoalEnv:
    def __init__(self):
        self.episode = 0

    def reset(self):
        self.episode += 1
        return np.array([0.0], dtype=np.float32), {"goal": np.array([self.episode], dtype=np.float32)}

    def step(self, action):
        del action
        return np.array([0.0], dtype=np.float32), 0.0, True, False, {"success": True}


class GoalRecordingAgent:
    device = "cpu"

    def __init__(self):
        self.goals = []

    def act(self, obs, z, mean=True):
        del obs, mean
        self.goals.append(z.clone())
        return torch.zeros((1, 1))


def test_rollout_recomputes_callable_context_after_every_reset():
    agent = GoalRecordingAgent()
    stats, _ = rollout(
        OneStepGoalEnv(),
        agent=agent,
        num_episodes=2,
        ctx=lambda observation, info: torch.as_tensor(info["goal"])[None],
    )
    assert stats["length"] == [1, 1]
    assert [goal.item() for goal in agent.goals] == [1.0, 2.0]


def test_prepare_goal_observation_for_state_and_pixels():
    state_config = OGBenchEnvConfig(
        domain="antmaze-medium-navigate-v0",
        task="antmaze-medium-navigate-singletask-task1-v0",
    )
    state_goal = np.arange(29, dtype=np.float32)
    torch.testing.assert_close(torch.from_numpy(state_config.goal_observation(state_goal)), torch.from_numpy(state_goal))

    pixel_config = state_config.model_copy(update={"obs_type": "pixels", "frame_stack": 3})
    pixel_goal = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    prepared = pixel_config.goal_observation(pixel_goal)
    assert prepared.shape == (9, 64, 64)
    np.testing.assert_array_equal(prepared[:3], prepared[3:6])
    np.testing.assert_array_equal(prepared[:3], prepared[6:9])


def test_native_policy_evaluation_uses_reset_goal_and_stops_on_success():
    env_config = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="task")
    evaluator = GoalConditionedEvalConfig(env=env_config, tasks=["task"]).build()

    class Env:
        def reset(self, *, seed):
            assert seed == 17
            return np.zeros(2, dtype=np.float32), {"goal": np.array([2, 3], dtype=np.float32)}

        def step(self, action):
            np.testing.assert_array_equal(action, [0])
            return np.zeros(2, dtype=np.float32), 1.0, False, False, {"success": True}

    class Model:
        device = "cpu"

        def act(self, observation, goal, mean):
            assert mean
            torch.testing.assert_close(observation, torch.zeros(1, 2))
            torch.testing.assert_close(goal, torch.tensor([[2.0, 3.0]]))
            return torch.zeros(1, 1)

    assert evaluator._run_episode(Env(), Model(), None, 17) == {
        "reward": 1.0,
        "length": 1.0,
        "success": 1.0,
        "evaluation_seed": 17,
    }
    with pytest.raises(ValueError, match="must be unique"):
        GoalConditionedEvalConfig(env=env_config, tasks=["task", "task"])


def test_custom_goal_evaluation_selects_max_reward_once_per_task_and_preserves_metrics(monkeypatch):
    tasks = list(ANTMAZE_REWARD_TASKS["medium"])
    observations = torch.tensor(
        [
            [0.0, 0.0],
            ij_to_xy(tasks[1].goal_ijs[0]),
            ij_to_xy(tasks[1].goal_ijs[1]),
            ij_to_xy(tasks[2].goal_ij),
            ij_to_xy(tasks[3].goal_ij),
        ],
        dtype=torch.float32,
    )

    class Replay:
        calls = 0

        def get_ordered_transitions(self):
            self.calls += 1
            return {"next_observations": observations, "next_physics": observations, "actions": torch.zeros(5, 1)}

    class Env:
        closed = False

        def reset(self, *, seed):
            assert seed in (17, 18)
            self.steps = 0
            return np.zeros(2, dtype=np.float32), {"goal_zero/episode_metrics": {"no_go_zone_steps": 0.0}}

        def step(self, action):
            self.steps += 1
            return (
                np.zeros(2, dtype=np.float32),
                -1.0,
                False,
                self.steps == 2,
                {"success": False, "goal_zero/episode_metrics": {"no_go_zone_steps": float(self.steps)}},
            )

        def close(self):
            self.closed = True

    class Model(torch.nn.Module):
        device = "cpu"

        def __init__(self):
            super().__init__()
            self.goals = []

        def act(self, obs, goal, mean=True):
            self.goals.append(goal.clone())
            return torch.zeros(1, 1)

    environments = []

    def evaluation_task(self, task):
        env = Env()
        environments.append(env)
        return env

    monkeypatch.setattr(OGBenchEnvConfig, "evaluation_task", evaluation_task)
    config = GoalConditionedEvalConfig(
        env=OGBenchEnvConfig(domain="antmaze-medium-stitch-v0", task="task", seed=17),
        tasks=tasks,
        goal_source="max_reward_example",
        num_reward_examples=12,
        num_episodes=2,
    )
    replay, model = Replay(), Model()
    metrics, scalars = config.build().run(
        timestep=0, agent_or_model=SimpleNamespace(_model=model), replay_buffer={"train": replay}, logger=None
    )
    bank = observations[np.random.default_rng(17).integers(len(observations), size=12)]
    assert replay.calls == 1
    assert len(model.goals) == len(tasks) * 4
    assert all(env.closed for env in environments)
    assert set(metrics) == {task.task_id for task in tasks}
    for task_index, task in enumerate(tasks):
        rewards = raw_task_rewards(task, bank)
        index = int(rewards.argmax())
        for goal in model.goals[task_index * 4 : (task_index + 1) * 4]:
            torch.testing.assert_close(goal, bank[index].unsqueeze(0))
        result = metrics[task.task_id]
        assert result["selected_goal_example_index"] == [float(index)] * 2
        assert result["selected_goal_reward"] == [float(rewards[index])] * 2
        assert result["reward"] == [-2.0, -2.0]
        assert result["length"] == [2.0, 2.0]
        assert result["evaluation_seed"] == [17.0, 18.0]
        assert result["no_go_zone_steps"] == [2.0, 2.0]
    assert scalars["eval/reward"] == -2.0
    assert GoalConditionedEvalConfig.model_validate_json(config.model_dump_json()) == config


def test_custom_goal_config_requires_replay_goal_source_and_matching_state_maze():
    env = OGBenchEnvConfig(domain="antmaze-medium-stitch-v0", task="task")
    task = ANTMAZE_REWARD_TASKS["medium"][0]
    with pytest.raises(ValueError, match="at least one"):
        GoalConditionedEvalConfig(env=env, tasks=[])
    with pytest.raises(ValueError, match="max_reward_example"):
        GoalConditionedEvalConfig(env=env, tasks=[task])
    with pytest.raises(ValueError, match="must match"):
        GoalConditionedEvalConfig(env=env, tasks=[ANTMAZE_REWARD_TASKS["large"][0]], goal_source="max_reward_example")
    with pytest.raises(ValueError, match="state observations"):
        GoalConditionedEvalConfig(env=env.model_copy(update={"obs_type": "pixels"}), tasks=["task"], goal_source="max_reward_example")


@pytest.mark.parametrize(
    "task_name,observations,expected_index",
    [
        ("GoEast", [[0.0, 0.0, 1.0], [20.0, 0.0, 2.0], [20.0, 4.0, 3.0]], 1),
        ("Multigoal", [[0.0, 0.0, 1.0], [4.0, 8.0, 2.0], [20.0, 0.0, 3.0]], 1),
        ("NoGoZones", [[0.0, 0.0, 1.0], [8.0, 8.0, 2.0], [12.0, 16.0, 3.0]], 2),
        ("Path", [[4.0, 4.0, 1.0], [0.0, 0.0, 2.0], [8.0, 20.0, 3.0]], 2),
    ],
)
def test_reward_goal_selection_preserves_full_state_and_breaks_ties_by_example_order(task_name, observations, expected_index):
    task = next(task for task in ANTMAZE_REWARD_TASKS["medium"] if task.name == task_name)
    config = GoalConditionedEvalConfig(
        env=OGBenchEnvConfig(domain="antmaze-medium-stitch-v0", task="task"), tasks=[task], goal_source="max_reward_example"
    )
    observations = torch.tensor(observations)
    examples = RewardExamples(observations, observations)
    goal, metrics = config.build()._select_reward_goal(task, examples)
    torch.testing.assert_close(goal, observations[expected_index])
    assert metrics == {"selected_goal_example_index": float(expected_index), "selected_goal_reward": 0.0}
