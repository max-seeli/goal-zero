"""Native GAS graph behavior remains unchanged outside shared Goal Zero."""

import json
from pathlib import Path

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.gas.graph import (
    GASRadiusGraphConfig,
    GASTEDiscretizerConfig,
    build_gas_graph,
    gas_adjacency,
    graph_memory_preflight,
    td_aware_clustering,
    temporal_efficiency,
)
from metamotivo.agents.gas.model import GASModelArchiConfig, GASModelConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig


@pytest.fixture
def fixture():
    return json.loads((Path(__file__).parent / "fixtures/gas_reference_graph.json").read_text())


class Replay:
    def __init__(self, fixture):
        observations = torch.tensor(sum(fixture["trajectories"], []))
        lengths = torch.tensor([len(t) for t in fixture["trajectories"]])
        self.data = {
            "observations": observations,
            "next_observations": observations + 0.25,
            "actions": torch.zeros(len(observations), 1),
            "ends": torch.repeat_interleave(lengths.cumsum(0) - 1, lengths),
        }

    def get_ordered_transitions(self):
        return self.data

    def ordered_episode_identity(self):
        return []

    def sample(self, n):
        observations = self.data["next_observations"][torch.arange(n) % len(self.data["observations"])]
        return {"next": {"observation": observations, "physics": observations}, "action": torch.zeros(n, 1)}


@pytest.fixture
def model():
    config = GASModelConfig(device="cpu", archi=GASModelArchiConfig(hidden_dim=4, hidden_layers=1, latent_dim=1))
    space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)
    model = config.build(space, 1)
    model.tdr = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    return model


def test_te_boundary_zero_vectors_and_short_tails():
    features = torch.tensor([[0.0], [0.0], [0.0], [20.0]])
    ends = torch.tensor([2, 2, 2, 3])
    retained, scores, evaluated = temporal_efficiency(features, ends, 2, 0.99)
    assert retained.tolist() == [1, 2, 3]
    assert scores[0] == 0
    assert evaluated.tolist() == [True, False, False, False]
    straight, _, _ = temporal_efficiency(torch.tensor([[0.0], [1.0], [2.0]]), torch.tensor([2, 2, 2]), 2, 1.0)
    assert straight.tolist() == [0, 1, 2]  # Threshold equality is retained.
    # Equality joins the existing cluster; seed centers remain fixed until the final averaging pass.
    centers, assignments, _ = td_aware_clustering(torch.tensor([[0.0], [1.0], [1.6]]), torch.arange(3), 2)
    assert assignments.tolist() == [0, 0, 1]
    torch.testing.assert_close(centers, torch.tensor([[0.5], [1.6]]))
    np.testing.assert_array_equal(gas_adjacency(np.array([[0.0, 2.0], [2.0, 0.0]]), 2)[0], [[False, True], [True, False]])


def test_bridge_ties_match_reference_component_order():
    fixture = json.loads((Path(__file__).parent / "fixtures/gas_reference_bridges.json").read_text())
    nodes = np.asarray(fixture["nodes"], dtype=np.float32)
    distances = np.linalg.norm(nodes[:, None] - nodes[None], axis=-1)
    adjacency, bridges = gas_adjacency(distances, fixture["horizon"])
    assert bridges.tolist() == fixture["bridges"]
    expected = distances <= fixture["horizon"]
    np.fill_diagonal(expected, False)
    for source, target in fixture["bridges"]:
        expected[source, target] = expected[target, source] = True
    np.testing.assert_array_equal(adjacency, expected)


def test_graph_preflight_refuses_known_oom_size():
    with pytest.raises(ValueError, match="predictable OOM"):
        graph_memory_preflight(270_675, 12 * 1024**3)
    assert graph_memory_preflight(11_067, 12 * 1024**3) < 12 * 1024**3


def test_native_graph_preserves_reference_centroids_and_bridges(model, fixture):
    nodes = GASTEDiscretizerConfig(horizon=2).build().discretize({"train": Replay(fixture)}, model)
    graph = build_gas_graph(nodes, GASRadiusGraphConfig(horizon=2))
    torch.testing.assert_close(graph.representations[0], torch.tensor(fixture["centers"]))
    np.testing.assert_allclose(graph.edge_distances, fixture["distances"], atol=1e-6)
    np.testing.assert_array_equal(graph.adjacency, fixture["adjacency"])
    assert graph.diagnostics["bridge_edges"].tolist() == [[0, 1], [2, 3]]


@pytest.mark.parametrize("missing_field", ["selected_nodes", "diagnostics"])
def test_graph_cache_round_trip_requires_current_layout(model, fixture, tmp_path, missing_field):
    nodes = GASTEDiscretizerConfig(horizon=2, cache_dir=str(tmp_path)).build().discretize({"train": Replay(fixture)}, model)
    config = GASRadiusGraphConfig(horizon=2)
    fresh = build_gas_graph(nodes, config)
    cached = build_gas_graph(nodes, config)
    torch.testing.assert_close(cached.nodes, fresh.nodes)
    np.testing.assert_array_equal(cached.adjacency, fresh.adjacency)
    np.testing.assert_array_equal(cached.edge_distances, fresh.edge_distances)
    torch.testing.assert_close(cached.diagnostics["bridge_edges"], fresh.diagnostics["bridge_edges"])

    path = next(tmp_path.glob("graph-*.pt"))
    payload = torch.load(path, weights_only=True)
    del payload[missing_field]
    torch.save(payload, path)
    with pytest.raises(KeyError, match=missing_field):
        build_gas_graph(nodes, config)


def test_native_goal_evaluation_uses_graph_waypoints(model, fixture, monkeypatch, tmp_path):
    env_config = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="task1")

    class OneStepEnv:
        def reset(self, *, seed):
            assert seed == 0
            return np.array([0.0], dtype=np.float32), {"goal": np.array([5.0], dtype=np.float32)}

        def step(self, action):
            np.testing.assert_array_equal(action, [0.0])
            return np.array([1.0], dtype=np.float32), 1.0, True, False, {"success": True}

        def close(self):
            pass

    monkeypatch.setattr(OGBenchEnvConfig, "evaluation_task", lambda self, task: OneStepEnv())
    targets = []

    def act_latent_goal(obs, target, mean=True):
        assert mean
        targets.append(target.item())
        return torch.zeros((1, 1))

    model.act_latent_goal = act_latent_goal
    model.act = lambda *args, **kwargs: pytest.fail("Native GAS evaluation bypassed graph search")
    evaluation = GoalConditionedEvalConfig(
        env=env_config,
        tasks=["task1"],
        num_episodes=1,
        search=True,
        discretizer={"horizon": 2, "te_threshold": 0.99, "cache_dir": str(tmp_path)},
        graph={"horizon": 2},
    ).build()
    metrics, _ = evaluation.run(timestep=1, agent_or_model=model, replay_buffer={"train": Replay(fixture)}, logger=None)
    assert metrics["task1"]["success"] == [1.0]
    assert len(targets) == 1
