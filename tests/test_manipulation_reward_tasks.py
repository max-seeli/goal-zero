import gymnasium
import mujoco
import numpy as np
import pytest
import torch

from metamotivo.envs.manipulation_custom import (
    MANIPULATION_REWARD_TASKS,
    ManipulationRewardTaskWrapper,
    raw_task_rewards,
)
from metamotivo.envs.ogbench import ALL_TASKS, OGBenchEnvConfig
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.evaluations.reward_examples import RewardExamples, label_reward_examples
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig
from scripts.experiments.profiles import evaluation_modes


def test_reward_formulas_and_maximum_replay_goals():
    domain = "scene-play-v0"
    tasks = MANIPULATION_REWARD_TASKS
    observations = torch.zeros(5, 40, dtype=torch.float64)
    observations[:, 21] = torch.tensor([0.0, 0.2, 1.1, 2.0, 3.0])
    observations[:, 12:15] = observations[:, 19:22] - 10 * torch.tensor(
        [[0, 0, 0], [0.03, 0.04, 0], [0.3, 0, 0.4], [1.2, 0, 0.5], [0, 0, 0]], dtype=torch.float64
    )
    examples = RewardExamples(observations, torch.empty(5, 0))
    env = OGBenchEnvConfig(domain=domain, task=ALL_TASKS[domain][0])
    evaluator = GoalConditionedEvalConfig(env=env, tasks=list(tasks), goal_source="max_reward_example").build()
    expected_rewards = ([0, 0, 0.5, 1, 1], [0, 0.05, 0.5, 1.3, 0])
    for task, expected in zip(tasks, expected_rewards):
        expected = torch.tensor(expected, dtype=torch.float64)
        torch.testing.assert_close(raw_task_rewards(task, observations), expected)
        torch.testing.assert_close(label_reward_examples(env, task, examples, scale=2.0, shift=-1.0), 2 * expected - 1)
        goal, metrics = evaluator._select_reward_goal(task, examples)
        torch.testing.assert_close(goal, observations[3])  # First maximum, including the saturated height reward.
        assert metrics["selected_goal_example_index"] == 3


@pytest.mark.parametrize("task_index", [0, 1])
def test_real_environment_rewards_match_physics_and_replay(task_index):
    domain = "scene-play-v0"
    config = OGBenchEnvConfig(domain=domain, task=ALL_TASKS[domain][0])
    task = MANIPULATION_REWARD_TASKS[task_index]
    env = config.evaluation_task(task)
    try:
        _, info = env.reset(seed=17)
        assert env.spec.max_episode_steps == 750
        assert info["success"] == 0.0
        assert not env.unwrapped._terminate_at_goal
        for height in (0.02, 0.11, 0.30):
            data = env.unwrapped._data
            data.joint("object_joint_0").qpos[2] = height
            mujoco.mj_forward(env.unwrapped._model, data)
            observation, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            cube = data.joint("object_joint_0").qpos[:3]
            pinch = data.site("ur5e/robotiq/pinch").xpos
            expected = np.clip((cube[2] - 0.02) / 0.18, 0, 1) if task_index == 0 else np.linalg.norm(cube - pinch)
            assert reward == pytest.approx(expected, abs=1e-7)
            examples = RewardExamples(torch.as_tensor(observation)[None], torch.empty(1, 0))
            assert config.reward_labels(task, examples).item() == reward
            assert info["goal_zero/task_id"] == task.task_id == config.task_id(task)
            assert info["success"] == 0.0
            assert not (terminated or truncated)
    finally:
        env.close()


def test_native_success_is_ignored_and_time_limit_is_preserved():
    class NativeGoalEnv(gymnasium.Env):
        _terminate_at_goal = True
        observation_space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(40,))
        action_space = gymnasium.spaces.Box(-1, 1, shape=(5,))

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(40), {"success": True}

        def step(self, action):
            return np.zeros(40), -1.0, self._terminate_at_goal, False, {"success": True}

    task = MANIPULATION_REWARD_TASKS[0]
    env = ManipulationRewardTaskWrapper(gymnasium.wrappers.TimeLimit(NativeGoalEnv(), max_episode_steps=2), task)
    assert env.reset()[1]["success"] == 0.0
    for step in range(2):
        _, reward, terminated, truncated, info = env.step(np.zeros(5))
        assert reward == 0.0
        assert info["goal_zero/base_reward"] == -1.0
        assert info["success"] == 0.0
        assert not terminated
        assert truncated == (step == 1)


@pytest.mark.parametrize("config_type", [GoalZeroEvalConfig, GoalConditionedEvalConfig, RewardInferenceEvalConfig])
def test_serialization_and_domain_validation(config_type):
    domain = "scene-play-v0"
    tasks = list(MANIPULATION_REWARD_TASKS)
    env = OGBenchEnvConfig(domain=domain, task=ALL_TASKS[domain][0])
    kwargs = {"goal_source": "max_reward_example"} if config_type is GoalConditionedEvalConfig else {}
    config = config_type(env=env, tasks=tasks, **kwargs)
    assert config_type.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValueError, match="must be unique"):
        config_type(env=env, tasks=[tasks[0], tasks[0]], **kwargs)
    other = "antmaze-large-stitch-v0"
    with pytest.raises(ValueError, match="must match"):
        config_type(env=OGBenchEnvConfig(domain=other, task=ALL_TASKS[other][0]), tasks=tasks, **kwargs)
    with pytest.raises(ValueError, match="state observations"):
        config_type(env=env.model_copy(update={"obs_type": "pixels"}), tasks=tasks, **kwargs)


def test_custom_goals_require_max_reward_examples():
    domain = "scene-play-v0"
    env = OGBenchEnvConfig(domain=domain, task=ALL_TASKS[domain][0])
    with pytest.raises(ValueError, match="max_reward_example"):
        GoalConditionedEvalConfig(env=env, tasks=list(MANIPULATION_REWARD_TASKS))


@pytest.mark.parametrize("method", ["gas", "mqe", "hilp", "fb", "td_jepa"])
def test_campaign_custom_modes(method):
    domain = "scene-play-v0"
    modes = evaluation_modes(method, domain)
    custom_modes = [mode for mode in modes if mode.endswith("_custom")]
    assert custom_modes == (["goal_zero_custom", "goal_conditioned_custom"] if method in {"gas", "mqe"} else ["reward_inference_custom"])
    assert all(modes[mode] == list(MANIPULATION_REWARD_TASKS) for mode in custom_modes)


def scene_observation(cube, drawer, window, buttons):
    observation = torch.zeros(40, dtype=torch.float64)
    observation[19:22] = 10 * (observation.new_tensor(cube) - observation.new_tensor([0.425, 0.0, 0.0]))
    observation[28 + buttons[0]] = observation[32 + buttons[1]] = 1
    observation[36], observation[38] = 18 * drawer, 15 * window
    return observation


def test_sequence_window_must_precede_drawer_opening_and_remain_open_after_insertion():
    task = MANIPULATION_REWARD_TASKS[2]
    initial, goal = [0.35, 0.15, 0.02], [0.33, -0.356, 0.065986]
    states = torch.stack(
        [
            scene_observation(initial, 0.0, 0.0, [0, 0]),  # Initial closed drawer is allowed.
            scene_observation(initial, -0.06, 0.0, [0, 0]),  # Penalize partial opening too.
            scene_observation(initial, -0.16, 0.2, [1, 0]),
            scene_observation([0.33, -0.24, 0.066], -0.16, 0.2, [1, 0]),
            scene_observation(goal, 0.0, 0.2, [0, 0]),
            scene_observation(goal, 0.0, 0.0, [0, 0]),  # Closing the window again is forbidden.
        ]
    )
    assert raw_task_rewards(task, states).tolist() == [-2.0, -13.0, -3.0, -3.0, 0.0, -11.0]


@pytest.mark.parametrize("task", MANIPULATION_REWARD_TASKS[2:])
def test_ordered_scene_reset_online_reward_and_replay(task):
    # The campaign config defaults to task 1; ordered tasks must select their own native reset.
    config = OGBenchEnvConfig(domain="scene-play-v0", task=ALL_TASKS["scene-play-v0"][0])
    env = config.evaluation_task(task)
    try:
        observation, info = env.reset(seed=17)
        assert env.unwrapped.cur_task_info["task_name"] == "task5_rearrange_hard"
        assert env.spec.max_episode_steps == 750
        assert raw_task_rewards(task, observation[None]).item() == -2.0
        for window in (0.0, 0.2):
            data = env.unwrapped._data
            data.joint("drawer_slide").qpos[0] = -0.16
            data.joint("window_slide").qpos[0] = window
            env.unwrapped._cur_button_states[:] = 1
            env.unwrapped._apply_button_states()
            mujoco.mj_forward(env.unwrapped._model, data)
            observation, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            cubes, buttons, drawer, window = env.unwrapped._compute_successes()
            components = sum(cubes) + sum(buttons) + int(drawer) + int(window)
            cube_inside = env.unwrapped._is_in_drawer(data.joint("object_joint_0").qpos[:3])
            expected_violations = int((data.joint("drawer_slide").qpos[0] < -0.04 or cube_inside) and not window)
            assert reward == components - 5 - 10 * expected_violations
            examples = RewardExamples(torch.as_tensor(observation)[None], torch.empty(1, 0))
            assert config.reward_labels(task, examples).item() == reward
            assert info["success"] == 0.0
            assert not (terminated or truncated)
        goal = env.unwrapped.cur_task_info["goal"]
        data.joint("object_joint_0").qpos[:3] = goal["block_xyzs"][0]
        data.joint("drawer_slide").qpos[0] = goal["drawer_pos"]
        data.joint("window_slide").qpos[0] = goal["window_pos"]
        env.unwrapped._cur_button_states[:] = goal["button_states"]
        env.unwrapped._apply_button_states()
        mujoco.mj_forward(env.unwrapped._model, data)
        _, reward, terminated, _, info = env.step(np.zeros(env.action_space.shape))
        assert reward == 0.0
        assert info["success"] == 0.0
        assert not terminated
    finally:
        env.close()
