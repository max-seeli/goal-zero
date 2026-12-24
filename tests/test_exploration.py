from dataclasses import replace

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box
from ogbench.utils import make_env_and_datasets

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.exploration.experiment import ExplorationConfig, StartState, episode_policy, make_start, rollout
from metamotivo.exploration.frank_wolfe import FrankWolfeConfig, solve_frank_wolfe
from metamotivo.goal_zero.controller import GoalZeroController, PolicyExecutionConfig
from metamotivo.goal_zero.graph import MDPPlannerConfig, ReachabilityGraph, UniformDenseGraphConfig
from scripts.analysis.plot_exploration import LABELS, MazeBins, create_figure, report


def config(**updates):
    return ExplorationConfig(env={"domain": "antmaze-large-stitch-v0", "task": "antmaze-large-stitch-singletask-task1-v0"}, **updates)


class Model:
    device = "cpu"

    def __init__(self):
        self.goals = []
        self.latent_goals = []

    def encode_states(self, observations, batch_size=4096):
        return EncodedStates(observations, observations[None])

    def act_goal(self, observations, goal, mean=True):
        assert mean
        self.goals.append(goal)
        return torch.zeros((1, 2))

    def state_representations(self, observations):
        return observations[None]

    def act_latent_goal(self, observations, target, mean=True):
        assert mean
        self.latent_goals.append(target.clone())
        return torch.zeros((1, 2))

    def pairwise_step_distances(self, states, goals, batch_size=4096):
        return (states.observations[:, None, 0] - goals.observations[None, :, 0]).abs().double()

    def distance_diagnostics(self):
        return {}


class Env:
    unwrapped = property(lambda self: self)
    action_space = Box(np.array([-1.0, -2.0], dtype=np.float32), np.array([1.0, 2.0], dtype=np.float32))

    def reset(self, seed=None):
        self.actions, self.node = [], 0
        return self.get_ob(), {}

    def set_state(self, qpos, qvel):
        self.node = int(qpos[0])

    def get_ob(self):
        return np.array([self.node, 0.0], dtype=np.float32)

    def step(self, action):
        self.actions.append(action.copy())
        self.node = (self.node + 1) % 3
        return self.get_ob(), 0.0, False, len(self.actions) == 5, {"success": True}


def test_fixed_goal_and_random_actions_use_the_same_full_length_rollout():
    env, model = Env(), Model()
    states = model.encode_states(torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))
    start = StartState(np.array([2.0]), np.zeros(1), np.array([2.0, 0.0]))

    class NativeController:
        def __init__(self):
            self.resets = []
            self.sources = []

        def reset(self, source, goal):
            self.resets.append((source.copy(), goal.copy()))

        def plan(self, source):
            self.sources.append(source.copy())
            return source + 0.25

    controller = NativeController()
    act, metadata = episode_policy("random_goal", model, None, states, None, config(), env, np.random.default_rng(7), controller)
    positions = rollout(env, act, start, 4, 5)
    assert model.goals == []
    assert len(controller.resets) == 1 and len(controller.sources) == 5
    assert metadata["goal_node"] == np.random.default_rng(7).integers(3)
    np.testing.assert_array_equal(controller.resets[0][0], start.observation)
    np.testing.assert_array_equal(controller.resets[0][1], states.observations[metadata["goal_node"]])
    np.testing.assert_array_equal(positions, [[2, 0], [0, 0], [1, 0], [2, 0], [0, 0]])
    np.testing.assert_allclose(torch.cat(model.latent_goals).numpy(), positions + 0.25)
    next_act, next_metadata = episode_policy("random_goal", model, None, states, None, config(), env, np.random.default_rng(8), controller)
    rollout(env, next_act, start, 5, 5)
    assert len(controller.resets) == 2
    np.testing.assert_array_equal(controller.resets[1][0], start.observation)
    np.testing.assert_array_equal(controller.resets[1][1], states.observations[next_metadata["goal_node"]])
    model.latent_goals.clear()
    act, metadata = episode_policy("random_actions", model, None, states, None, config(), env, np.random.default_rng(7))
    np.testing.assert_array_equal(rollout(env, act, start, 4, 5), positions)
    rng = np.random.default_rng(7)
    expected = [rng.uniform(env.action_space.low, env.action_space.high).astype(np.float32) for _ in range(5)]
    np.testing.assert_array_equal(env.actions, expected)
    assert all(env.action_space.contains(action) for action in env.actions)
    assert model.goals == []
    assert model.latent_goals == []


def test_random_goal_requires_native_gas_search():
    with pytest.raises(ValueError, match="native graph controller"):
        episode_policy("random_goal", Model(), None, None, None, config(), Env(), np.random.default_rng(7))


def test_rollout_fails_on_early_termination():
    class TerminatingEnv(Env):
        def step(self, action):
            ob, reward, _, truncated, info = super().step(action)
            return ob, reward, True, truncated, info

    start = StartState(np.array([2.0]), np.zeros(1), np.array([2.0, 0.0]))
    with pytest.raises(RuntimeError, match="unexpectedly at step 1"):
        rollout(TerminatingEnv(), lambda obs: np.zeros(2), start, 4, 5)


def graph_problem():
    model = Model()
    states = model.encode_states(torch.arange(3.0).reshape(-1, 1))
    graph = ReachabilityGraph(states, ~np.eye(3, dtype=bool), np.ones((3, 3)), {"bridge_edges": torch.empty((0, 2), dtype=torch.long)})
    return model, graph, UniformDenseGraphConfig(num_states=3)


@pytest.mark.parametrize("hold", [1, 5, 10, 20])
@pytest.mark.parametrize("strategy, lookahead", [("local_graph_value", 5), ("nearest_graph", 3), ("nearest_graph", 5)])
def test_fw_selects_one_component_and_holds_goals_between_replans(monkeypatch, hold, strategy, lookahead):
    model, graph, graph_config = graph_problem()
    cfg = config(
        graph=graph_config,
        frank_wolfe=FrankWolfeConfig(max_components=2),
        execution={"low_level_steps": hold, "planning_strategy": strategy, "goal_lookahead": lookahead},
    )
    solution = solve_frank_wolfe(graph, graph_config, cfg.planner, cfg.frank_wolfe)
    rng = np.random.default_rng(17)
    expected_index = int(np.random.default_rng(17).choice(len(solution.components), p=solution.weights))
    calls = []
    original = GoalZeroController.plan

    def plan(self, observation):
        calls.append(self.offline_solution)
        return original(self, observation)

    monkeypatch.setattr(GoalZeroController, "plan", plan)
    act, selection = episode_policy("frank_wolfe", model, graph, graph.states, solution, cfg, Env(), rng)
    for step in range(45):
        act(np.array([float(step % 3)]))
    assert selection["component"] == expected_index
    assert len(calls) == (45 + hold - 1) // hold
    assert all(value is solution.components[expected_index].solution for value in calls)
    assert len(model.goals) == 45  # One fresh low-level action per primitive step.
    for step, goal in enumerate(model.goals):
        assert goal is model.goals[(step // hold) * hold]


def test_ordered_components_descend_by_weight_with_stable_ties():
    model, graph, graph_config = graph_problem()
    cfg = config(graph=graph_config, component_selection="ordered", num_episodes=3)
    solution = solve_frank_wolfe(graph, graph_config, cfg.planner, FrankWolfeConfig(max_components=1))
    solution = replace(solution, components=solution.components * 3, weights=np.array([0.2, 0.6, 0.2]))
    selected = []
    for episode in range(3):
        _, metadata = episode_policy(
            "frank_wolfe", model, graph, graph.states, solution, cfg, Env(), np.random.default_rng(7), episode_index=episode
        )
        selected.append(metadata["component"])
    assert selected == [1, 0, 2]


@pytest.mark.parametrize("strategy", ["nearest_graph", "local_graph_value"])
@pytest.mark.parametrize("mode", ["one_step", "temporal_constant", "temporal_interpolated"])
def test_precomputed_solution_preserves_original_controller_behavior(strategy, mode):
    model, graph, graph_config = graph_problem()

    class Rewards:
        def predict(self, model, states):
            return states.observations[:, 0].double()

    planner, execution = MDPPlannerConfig(mode=mode), PolicyExecutionConfig(planning_strategy=strategy)
    original = GoalZeroController(model, graph, Rewards(), graph_config, planner, execution)
    snapshot = GoalZeroController(model, graph, Rewards(), graph_config, planner, execution, offline_solution=original.offline_solution)
    assert snapshot.offline_solution is original.offline_solution
    for observation in (torch.tensor([0.0]), torch.tensor([1.4])):
        expected, actual = original.plan(observation), snapshot.plan(observation)
        assert actual.target_index == expected.target_index
        assert actual.metrics == expected.metrics


def test_metrics_use_walkable_denominator_and_pooled_non_discounted_frequencies(tmp_path):
    bins = MazeBins(np.arange(4.0), np.arange(3.0), np.array([[True, True], [True, False], [False, False]]))
    # Two equally long episodes, each concentrated in a different bin.
    positions = np.array([[[0.5, 0.5]] * 3, [[1.5, 0.5]] * 3])
    counts, metrics = bins.measure(positions)
    assert counts.sum() == 6
    assert metrics == pytest.approx({"coverage_percent": 200 / 3, "normalized_entropy": np.log(2) / np.log(3)})
    _, metrics = bins.measure([[[0.5, 0.5], [0.5, 0.5], [1.5, 0.5]]])
    assert metrics["normalized_entropy"] == pytest.approx((-2 / 3 * np.log(2 / 3) - 1 / 3 * np.log(1 / 3)) / np.log(3))
    assert bins.measure([[0.5, 0.5]])[1]["normalized_entropy"] == pytest.approx(0)
    assert bins.measure([[0.5, 0.5], [0.5, 1.5], [1.5, 0.5]])[1]["normalized_entropy"] == pytest.approx(1)
    result = report(tmp_path, bins, {"random_goal": positions, "random_actions": positions})
    assert set(result["random_goal"]) == {"coverage_percent", "normalized_entropy"}
    assert (tmp_path / "visitation.png").is_file() and (tmp_path / "visitation.pdf").is_file()
    with np.load(tmp_path / "bins.npz") as saved:
        np.testing.assert_array_equal(saved["random_goal"], counts)
    for point in ([[3.5, 0.5]], [[1.5, 1.5]]):
        with pytest.raises(ValueError, match="outside walkable"):
            bins.measure(point)


def test_exploration_figure_only_labels_approaches_and_shared_colorbar():
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba

    from scripts.analysis.utils.plotting import WALL_COLOR, icml_rc

    bins = MazeBins(np.arange(4.), np.arange(3.), np.array([[True, True], [True, False], [False, False]]))
    probabilities = {
        "frank_wolfe": np.array([[0.2, 0.3], [0.5, 0.], [0., 0.]]),
        "random_actions": np.array([[0.9, 0.], [0.1, 0.], [0., 0.]]),
    }
    with plt.rc_context(icml_rc(column="full", nrows=2, ncols=2)):
        fig = create_figure(bins, probabilities)
        assert not fig.texts
        assert len(fig.axes) == 3
        for ax, (name, values) in zip(fig.axes[:-1], probabilities.items()):
            assert not ax.axison
            assert not ax.get_title() and not ax.get_xlabel() and not ax.get_ylabel()
            assert len(ax.texts) == 1 and ax.texts[0].get_text() == LABELS[name]
            assert ax.texts[0].get_position()[1] > 1
            assert ax.patches[0].get_facecolor() == to_rgba(WALL_COLOR)
            np.testing.assert_array_equal(ax.collections[0].get_array().mask, ~bins.walkable.T)
            heatmap = ax.collections[1]
            np.testing.assert_array_equal(heatmap.get_array().filled(0), values.T)
            assert heatmap.norm.vmin == 0.1 and heatmap.norm.vmax == 0.9
            assert ax.get_aspect() == 1
        assert fig.axes[0].collections[1].norm is fig.axes[1].collections[1].norm
        assert fig.axes[-1].get_xlabel() == "State Occupancy"
        assert not fig.axes[-1].get_xticks().size
        assert [text.get_text() for text in fig.axes[-1].texts] == ["Low", "High"]
        assert not fig.axes[-1].get_xticks(minor=True).size
        fig.canvas.draw()
        bar = fig.axes[-1].get_window_extent()
        low, high = [text.get_window_extent(fig.canvas.get_renderer()) for text in fig.axes[-1].texts]
        assert low.x1 < bar.x0 and high.x0 > bar.x1
        assert bar.width / bar.height == pytest.approx(80)
        plt.close(fig)


def test_real_antmaze_center_reset_and_walkable_grid():
    env = make_env_and_datasets("antmaze-large-stitch-v0", env_only=True, terminate_at_goal=False, max_episode_steps=5)
    try:
        start = make_start(env, 4)
        np.testing.assert_array_equal(start.observation[:2], [20, 12])
        bins = MazeBins.from_env(env, 0.5)
        assert bins.walkable.sum() == 2944
        assert bins.measure(start.observation[None, :2])[1]["coverage_percent"] == pytest.approx(100 / 2944)
        for seed in (17, 99):
            observed = []

            def act(observation):
                if not observed:
                    observed.append(observation.copy())
                    np.testing.assert_array_equal(env.unwrapped.data.qpos, start.qpos)
                    np.testing.assert_array_equal(env.unwrapped.data.qvel, start.qvel)
                return np.zeros(env.action_space.shape)

            rollout(env, act, start, seed, 5)
            np.testing.assert_allclose(observed[0], start.observation, atol=1e-6)
        with pytest.raises(ValueError, match="divide"):
            MazeBins.from_env(env, 0.3)
    finally:
        env.close()


def test_rejects_non_antmaze():
    with pytest.raises(ValueError, match="AntMaze"):
        ExplorationConfig(env={"domain": "humanoidmaze-large-stitch-v0", "task": "humanoidmaze-large-stitch-singletask-task1-v0"})


def test_independent_random_action_run_and_analysis(tmp_path, monkeypatch):
    import json

    from scripts.analysis.plot_exploration import analyze
    from scripts.experiments import exploration

    def unexpected(*args, **kwargs):
        pytest.fail("Random actions must not load a checkpoint, replay, or graph")

    monkeypatch.setattr(exploration, "load_goal_zero_backend", unexpected)
    monkeypatch.setattr(exploration.OGBenchDataConfig, "build", unexpected)
    monkeypatch.setattr(exploration, "build_graph", unexpected)
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(
        json.dumps(
            {
                "env": config().env.model_dump(),
                "agent": {"name": "GASAgent", "train": {"horizon": 16}},
                "data": {"domain": config().env.domain, "dataset_root": "/nonexistent"},
            }
        )
    )
    dirs = [tmp_path / "first", tmp_path / "second"]
    for directory in dirs:
        result = exploration.run(source, directory, "random_actions", num_episodes=2, episode_steps=5)
        assert result["num_episodes"] == 2
        assert not (directory / "graph.npz").exists()
        assert not (directory / "metrics.json").exists()
        assert not (directory / "visitation.png").exists()
    with np.load(dirs[0] / "trajectories.npz") as first, np.load(dirs[1] / "trajectories.npz") as second:
        assert first["positions_xy"].shape == (2, 5, 2)
        np.testing.assert_array_equal(first["positions_xy"], second["positions_xy"])
    metrics = analyze([dirs[0]], tmp_path / "analysis", bin_size=1.0)
    assert set(metrics["random_actions"]) == {"coverage_percent", "normalized_entropy"}
    with np.load(tmp_path / "analysis" / "bins.npz") as bins:
        assert bins["random_actions"].sum() == 10
    # Treat the second run as another method to exercise cross-run matching.
    metadata = json.loads((dirs[1] / "config.json").read_text())
    metadata["experiment"]["method"] = "random_goal"
    (dirs[1] / "config.json").write_text(json.dumps(metadata))
    assert len(analyze(dirs, tmp_path / "comparison")) == 2
    episodes = json.loads((dirs[1] / "episodes.json").read_text())
    episodes[0]["seed"] += 1
    (dirs[1] / "episodes.json").write_text(json.dumps(episodes))
    with pytest.raises(ValueError, match="matching"):
        analyze(dirs, tmp_path / "invalid")
    with pytest.raises(FileExistsError, match="already exists"):
        exploration.run(source, dirs[0], "random_actions", num_episodes=2, episode_steps=5)


def test_latest_exploration_checkpoint_uses_numeric_training_step(tmp_path):
    from scripts.experiments.exploration import latest_checkpoint

    for stage, steps in (("policy", (9, 100, 20)), ("train", (200,))):
        for step in steps:
            (tmp_path / "checkpoints" / stage / f"step_{step}" / "model").mkdir(parents=True)
    # An incomplete newer checkpoint must not be selected.
    (tmp_path / "checkpoints" / "policy" / "step_1000").mkdir()
    assert latest_checkpoint(tmp_path, "policy").parent.name == "step_100"
    assert latest_checkpoint(tmp_path, "train").parent.name == "step_200"
    with pytest.raises(FileNotFoundError, match="No policy checkpoints"):
        latest_checkpoint(tmp_path / "missing", "policy")
