import json

import numpy as np
import pytest
import torch

from metamotivo.envs.maze_custom import (
    ANTMAZE_REWARD_TASKS,
    HUMANOIDMAZE_REWARD_TASKS,
    MAZE_MAPS,
    ij_to_xy,
    raw_task_rewards,
)
from metamotivo.envs.ogbench import ALL_TASKS, OGBenchEnvConfig
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.evaluations.reward_examples import label_reward_examples
from metamotivo.goal_zero import RewardExamples
from scripts.experiments.workflow import GRID_DIR, build_manifest, evaluation_config, train_config_for

DOMAIN = "humanoidmaze-large-stitch-v0"
TASKS = HUMANOIDMAZE_REWARD_TASKS["large"]


@pytest.mark.parametrize("task, ant_task", list(zip(TASKS, ANTMAZE_REWARD_TASKS["large"])))
def test_humanoid_rewards_match_antmaze_at_every_free_cell(task, ant_task):
    assert task.task_id == ant_task.task_id.replace("antmaze-", "humanoidmaze-", 1)
    assert task.model_dump(exclude={"task_id"}) == ant_task.model_dump(exclude={"task_id"})
    xy = [ij_to_xy((i, j)) for i, row in enumerate(MAZE_MAPS["large"]) for j, value in enumerate(row) if value == "0"]
    observations = torch.zeros(len(xy), 69)
    observations[:, :2] = torch.tensor(xy)
    examples = RewardExamples(observations=observations, physics=torch.zeros(len(xy), 28))
    env = OGBenchEnvConfig(domain=DOMAIN, task=ALL_TASKS[DOMAIN][0])
    torch.testing.assert_close(
        label_reward_examples(env, task, examples, scale=1.0, shift=1.0),
        raw_task_rewards(ant_task, observations[:, :2]) + 1.0,
    )


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task.task_id)
def test_humanoid_custom_environment_reset_step_and_replay_agree(task):
    config = OGBenchEnvConfig(domain=DOMAIN, task=ALL_TASKS[DOMAIN][0])
    config.validate_evaluation_tasks([task])
    with config.evaluation_task(task) as env:
        observation, _ = env.reset(seed=0)
        assert observation.shape == (69,)
        assert env.action_space.shape == (21,)
        assert env.spec.max_episode_steps == 2000
        np.testing.assert_array_equal(env.unwrapped.maze_map, [[int(value) for value in row] for row in MAZE_MAPS["large"]])
        np.testing.assert_allclose(observation[:2], env.unwrapped.get_xy())
        np.testing.assert_allclose(env.unwrapped.ij_to_xy(task.start_ij), ij_to_xy(task.start_ij))
        assert not env.unwrapped._terminate_at_goal
        observation, reward, terminated, truncated, info = env.step(np.zeros(21))
        assert reward == float(raw_task_rewards(task, observation[None])[0])
        assert not terminated and not truncated
        assert "goal_zero/episode_metrics" in info


def test_humanoid_native_relabeling_uses_native_goal():
    config = OGBenchEnvConfig(domain=DOMAIN, task=ALL_TASKS[DOMAIN][0])
    with config.build()[0] as env:
        env.reset(seed=0)
        goal = env.unwrapped.get_oracle_rep()
    qpos = np.zeros((2, 28))
    qpos[:, :2] = [goal, goal + np.array([1.0, 0.0])]
    rewards = config.get_relabel_fn(config.task)(qpos)
    np.testing.assert_array_equal(rewards, [[0.0], [-1.0]])


def test_humanoid_custom_validation_rejects_wrong_size_and_pixels():
    env = OGBenchEnvConfig(domain=DOMAIN, task=ALL_TASKS[DOMAIN][0])
    with pytest.raises(ValueError, match="must match"):
        GoalZeroEvalConfig(env=env, tasks=list(ANTMAZE_REWARD_TASKS["medium"]))
    with pytest.raises(ValueError, match="state observations"):
        GoalZeroEvalConfig(env=env.model_copy(update={"obs_type": "pixels"}), tasks=list(TASKS))


@pytest.mark.parametrize("method", ["hilp", "fb", "td_jepa", "mqe", "gas", "crl"])
def test_humanoid_launchers_build_and_round_trip_all_evaluation_modes(method, tmp_path):
    grid = json.loads((GRID_DIR / "ogbench_humanoidmaze.json").read_text())
    assert DOMAIN in grid["datasets"]
    manifest = build_manifest(method, DOMAIN, grid, tmp_path)
    config = train_config_for(manifest["training"], 0, 0, "training")
    assert config.data.domain == DOMAIN
    assert len(ALL_TASKS[DOMAIN]) == 5
    expected_modes = (
        {"reward_inference", "reward_inference_custom"}
        if method in {"hilp", "fb", "td_jepa"}
        else {"goal_conditioned", "goal_zero_native", "goal_zero_custom", "goal_conditioned_custom"}
    )
    assert set(manifest["evaluation"]) == expected_modes
    for mode, evaluation_manifest in manifest["evaluation"].items():
        evaluation = evaluation_config(evaluation_manifest, config, evaluation_manifest["planning"][0], 0, 1)
        restored = type(evaluation).model_validate_json(evaluation.model_dump_json())
        assert restored.tasks == (list(TASKS) if mode.endswith("_custom") else ALL_TASKS[DOMAIN])
