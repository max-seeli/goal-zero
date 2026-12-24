import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.envs.maze_custom import (
    ANTMAZE_REWARD_TASKS,
    CUSTOM_EPISODE_METRIC_DEFAULTS,
    GoEastTaskConfig,
    MazeRewardTaskWrapper,
    MultigoalTaskConfig,
    NoGoZonesTaskConfig,
    PathTaskConfig,
    ij_to_xy,
    raw_task_rewards,
    route_membership,
    shortest_path_distance,
)
from metamotivo.envs.ogbench import ALL_TASKS, OGBenchEnvConfig
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.evaluations.reward_examples import label_reward_examples
from metamotivo.goal_zero import RewardExamples


def _task(size: str, task_type: type):
    return next(task for task in ANTMAZE_REWARD_TASKS[size] if isinstance(task, task_type))


def _observation(xy):
    return np.asarray([[*xy, 0.0, 0.0]], dtype=np.float32)


def test_reward_formulas_cover_all_custom_task_types():
    east = _task("medium", GoEastTaskConfig)
    torch.testing.assert_close(
        raw_task_rewards(east, np.asarray([[-5.0, 0.0], [0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [25.0, 0.0]])),
        torch.tensor([-1.0, -1.0, -0.5, 0.0, 0.0], dtype=torch.float64),
    )

    multigoal = _task("medium", MultigoalTaskConfig)
    assert float(raw_task_rewards(multigoal, _observation(ij_to_xy(multigoal.goal_ijs[0])))[0]) == 0.0
    assert float(raw_task_rewards(multigoal, _observation(ij_to_xy(multigoal.start_ij)))[0]) == -1.0

    no_go = _task("medium", NoGoZonesTaskConfig)
    assert float(raw_task_rewards(no_go, _observation(ij_to_xy(no_go.zone_ijs[0])))[0]) == -11.0
    assert float(raw_task_rewards(no_go, _observation(ij_to_xy(no_go.goal_ij)))[0]) == 0.0

    waypoints = _task("medium", PathTaskConfig)
    assert float(raw_task_rewards(waypoints, _observation(ij_to_xy(waypoints.waypoint_ijs[0])))[0]) == -1.0
    assert float(raw_task_rewards(waypoints, _observation(ij_to_xy(waypoints.goal_ij)))[0]) == 0.0


def test_reward_examples_include_all_shaping_before_learning():
    task = _task("medium", NoGoZonesTaskConfig)
    observations = torch.as_tensor(
        np.concatenate(
            (
                _observation(ij_to_xy(task.start_ij)),
                _observation(ij_to_xy(task.zone_ijs[0])),
                _observation(ij_to_xy(task.goal_ij)),
            )
        )
    )
    examples = RewardExamples(observations=observations, physics=torch.zeros(3, 2))
    labels = label_reward_examples(OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="task"), task, examples, scale=1.0, shift=1.0)
    torch.testing.assert_close(labels, torch.tensor([0.0, -10.0, 1.0], dtype=torch.float64))


@pytest.mark.parametrize(
    ("size", "multigoal_distances", "pair_distances", "no_go_distances", "waypoint_distance"),
    (
        ("medium", (2, 4, 6), (6, 8, 10), (7, 11), 7),
        ("large", (3, 6, 10), (9, 13, 12), (9, 13), 9),
        ("giant", (4, 10, 17), (14, 17, 27), (15, 17), 16),
    ),
)
def test_topology_invariants(size, multigoal_distances, pair_distances, no_go_distances, waypoint_distance):
    multigoal = _task(size, MultigoalTaskConfig)
    assert tuple(shortest_path_distance(size, multigoal.start_ij, goal) for goal in multigoal.goal_ijs) == multigoal_distances
    assert (
        tuple(shortest_path_distance(size, multigoal.goal_ijs[left], multigoal.goal_ijs[right]) for left, right in ((0, 1), (0, 2), (1, 2)))
        == pair_distances
    )
    assert -multigoal_distances[0] > -multigoal_distances[1] > -multigoal_distances[2]
    for near in range(3):
        for far in range(near + 1, 3):
            assert multigoal_distances[far] != multigoal_distances[near] + shortest_path_distance(
                size, multigoal.goal_ijs[near], multigoal.goal_ijs[far]
            )

    no_go = _task(size, NoGoZonesTaskConfig)
    assert shortest_path_distance(size, no_go.start_ij, no_go.goal_ij) == no_go_distances[0]
    assert shortest_path_distance(size, no_go.start_ij, no_go.goal_ij, no_go.zone_ijs) == no_go_distances[1]

    waypoints = _task(size, PathTaskConfig)
    sequence = (waypoints.start_ij, *waypoints.waypoint_ijs, waypoints.goal_ij)
    assert sum(shortest_path_distance(size, left, right) for left, right in zip(sequence, sequence[1:])) == waypoint_distance
    assert shortest_path_distance(size, waypoints.start_ij, waypoints.goal_ij, waypoints.waypoint_ijs) == waypoint_distance
    assert len(waypoints.route_ijs) - 1 == waypoint_distance


def test_layouts_and_ids_match_the_fixed_suite():
    expected = {
        "medium": (((1, 1), (5, 4), ((3, 3), (3, 4))), ((2, 2), (6, 3), ((3, 3), (3, 4), (4, 4)))),
        "large": (((1, 6), (7, 9), ((4, 6), (5, 6), (5, 7))), ((1, 8), (6, 8), ((1, 6), (3, 6), (5, 6)))),
        "giant": (((1, 3), (10, 1), ((5, 1), (5, 2))), ((1, 3), (10, 2), ((2, 6), (5, 5), (9, 5)))),
    }
    for size, (no_go_layout, waypoint_layout) in expected.items():
        no_go = _task(size, NoGoZonesTaskConfig)
        waypoints = _task(size, PathTaskConfig)
        assert (no_go.start_ij, no_go.goal_ij, no_go.zone_ijs) == no_go_layout
        assert (waypoints.start_ij, waypoints.goal_ij, waypoints.waypoint_ijs) == waypoint_layout
        tasks = ANTMAZE_REWARD_TASKS[size]
        assert tuple(type(task) for task in tasks) == (GoEastTaskConfig, MultigoalTaskConfig, NoGoZonesTaskConfig, PathTaskConfig)
        assert [task.task_id for task in tasks] == [f"antmaze-{size}-{name}-v2" for name in ("go-east", "multigoal", "no-go", "waypoints")]


class _XYEnv(gymnasium.Env):
    observation_space = gymnasium.spaces.Box(-100.0, 100.0, shape=(4,), dtype=np.float32)
    action_space = gymnasium.spaces.Box(-100.0, 100.0, shape=(2,), dtype=np.float32)

    def __init__(self):
        self.xy = np.zeros(2, dtype=np.float32)
        self._terminate_at_goal = True
        self.goal_xy = np.zeros(2, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.xy[:] = 0.0
        return self.get_ob(), {"goal": np.ones(4), "success": 0.0}

    def step(self, action):
        self.xy[:] = np.asarray(action, dtype=np.float32)
        return self.get_ob(), 123.0, False, False, {"success": 0.0}

    def add_noise(self, xy):
        return xy

    def set_xy(self, xy):
        self.xy[:] = xy

    def set_goal(self, *, goal_xy):
        self.goal_xy[:] = goal_xy

    def get_ob(self):
        return np.asarray([*self.xy, 0.0, 0.0], dtype=np.float32)


def test_no_go_wrapper_penalizes_without_terminating_and_tracks_safe_success():
    task = _task("medium", NoGoZonesTaskConfig)
    env = MazeRewardTaskWrapper(_XYEnv(), task)
    observation, info = env.reset(seed=3)
    np.testing.assert_allclose(observation[:2], ij_to_xy(task.start_ij))
    assert "goal" not in info

    _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.zone_ijs[0])))
    assert reward == -11.0
    assert not terminated
    assert info["goal_zero/entered_no_go_zone"]
    _, reward, _, _, info = env.step(np.asarray(ij_to_xy(task.zone_ijs[0])))
    assert reward == -11.0
    assert not info["goal_zero/entered_no_go_zone"]
    env.step(np.asarray(ij_to_xy(task.start_ij)))
    _, reward, _, _, info = env.step(np.asarray(ij_to_xy(task.zone_ijs[0])))
    assert reward == -11.0
    assert info["goal_zero/entered_no_go_zone"]
    _, _, terminated, _, info = env.step(np.asarray(ij_to_xy(task.goal_ij)))
    assert terminated and info["success"] == 1.0
    metrics = info["goal_zero/episode_metrics"]
    assert metrics["base_reward"] == -4.0
    assert metrics["safe_success"] == 0.0
    assert metrics["no_go_zone_steps"] == 3.0
    assert metrics["no_go_zone_entries"] == 2.0
    assert metrics["no_go_penalty_total"] == 3 * task.penalty


def test_multigoal_wrapper_reports_far_goal_rank_and_regret():
    task = _task("large", MultigoalTaskConfig)
    env = MazeRewardTaskWrapper(_XYEnv(), task)
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.goal_ijs[2])))
    metrics = info["goal_zero/episode_metrics"]
    assert reward == 0.0 and terminated
    assert metrics["reached_goal_index"] == 2.0
    assert metrics["reached_goal_rank"] == 3.0
    assert metrics["nearest_goal_success"] == 0.0
    assert metrics["goal_distance_regret"] == 7.0


def test_go_east_wrapper_runs_until_time_limit_and_scores_final_band():
    task = _task("medium", GoEastTaskConfig)
    env = MazeRewardTaskWrapper(gymnasium.wrappers.TimeLimit(_XYEnv(), max_episode_steps=2), task)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(np.asarray((20.0, 0.0)))
    assert not terminated and not truncated and info["success"] == 0.0
    _, reward, terminated, truncated, info = env.step(np.asarray((20.0, 0.0)))
    assert reward == 0.0 and not terminated and truncated and info["success"] == 1.0
    assert info["goal_zero/episode_metrics"]["east_progress_mean"] == 1.0


def test_waypoint_wrapper_tracks_order_without_history_dependent_rewards():
    task = _task("medium", PathTaskConfig)
    env = MazeRewardTaskWrapper(_XYEnv(), task)
    env.reset(seed=0)
    for waypoint in task.waypoint_ijs:
        _, reward, terminated, _, _ = env.step(np.asarray(ij_to_xy(waypoint)))
        assert reward == -1.0
        assert not terminated
    _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.goal_ij)))
    metrics = info["goal_zero/episode_metrics"]
    assert reward == 0.0 and terminated
    assert metrics["distinct_waypoints_visited"] == 3.0
    assert metrics["ordered_waypoints_visited"] == 3.0
    assert metrics["preferred_path_success"] == 1.0


def test_custom_eval_config_is_separate_and_rejects_mismatched_sizes():
    env = OGBenchEnvConfig(
        domain="antmaze-medium-navigate-v0",
        task=ALL_TASKS["antmaze-medium-navigate-v0"][0],
        obs_type="state",
    )
    config = GoalZeroEvalConfig(env=env, tasks=list(ANTMAZE_REWARD_TASKS["medium"]))
    assert config.name == "goal_zero_eval"
    assert config.name_in_logs == "goal_zero"
    with pytest.raises(ValueError, match="must match"):
        GoalZeroEvalConfig(env=env, tasks=list(ANTMAZE_REWARD_TASKS["large"]))


def test_custom_metric_schema_is_stable():
    assert CUSTOM_EPISODE_METRIC_DEFAULTS["reached_goal_index"] == -1.0
    assert {"nearest_goal_success", "safe_success", "preferred_path_success", "east_progress_final"}.issubset(
        CUSTOM_EPISODE_METRIC_DEFAULTS
    )


def test_route_reward_is_continuous_between_waypoints_and_penalizes_departures():
    task = ANTMAZE_REWARD_TASKS["giant"][-1]
    points = np.asarray([[10, 0], [10, 1.5], [10, 1.5001], ij_to_xy(task.waypoint_ijs[0]), ij_to_xy(task.goal_ij)])
    torch.testing.assert_close(raw_task_rewards(task, points), torch.tensor([-1, -1, -5, -1, 0], dtype=torch.float64))
    assert route_membership(task, points).tolist() == [True, True, False, True, True]
    examples = RewardExamples(observations=torch.from_numpy(points), physics=torch.zeros(5, 2))
    torch.testing.assert_close(
        label_reward_examples(OGBenchEnvConfig(domain="antmaze-giant-navigate-v0", task="task"), task, examples, scale=1.0, shift=1.0),
        torch.tensor([0, 0, -4, 0, 1], dtype=torch.float64),
    )


def test_route_wrapper_has_no_visit_bonus_or_history_dependent_reward():
    task = ANTMAZE_REWARD_TASKS["giant"][-1]
    env = MazeRewardTaskWrapper(_XYEnv(), task)
    env.reset(seed=0)
    returns = []
    # Revisiting, waiting, or visiting out of order earns the same negative cost.
    for index in (1, 1, 0, 1, 2):
        _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.waypoint_ijs[index])))
        returns.append(reward)
        assert reward == -1 and not terminated
        assert info["goal_zero/route_penalty"] == 0
    _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.goal_ij)))
    assert reward == 0 and terminated
    assert sum(returns) == -5
    assert info["goal_zero/episode_metrics"]["preferred_path_success"] == 1
    assert info["goal_zero/episode_metrics"]["off_route_steps"] == 0
    env.reset(seed=0)
    _, reward, _, _, info = env.step(np.asarray((10, 1.75)))
    assert reward == -5 and info["goal_zero/route_penalty"] == -4
    _, reward, terminated, _, info = env.step(np.asarray(ij_to_xy(task.goal_ij)))
    assert reward == 0 and terminated
    assert info["goal_zero/episode_metrics"]["preferred_path_success"] == 0
    assert info["goal_zero/episode_metrics"]["off_route_penalty_total"] == -4


@pytest.mark.parametrize("override", [{"corridor_radius": 2.0}, {"off_route_penalty": 0.0}, {"goal_radius": 2.0}])
def test_route_rejects_configurations_that_break_its_reward_semantics(override):
    data = ANTMAZE_REWARD_TASKS["giant"][-1].model_dump()
    data.update(override)
    with pytest.raises(ValueError):
        PathTaskConfig(**data)
