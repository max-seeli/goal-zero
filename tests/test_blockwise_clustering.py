"""Compare bounded-memory clustering with the original full-encoding algorithm."""

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.crl.model import CRLModelConfig
from metamotivo.agents.gas.model import GASModelConfig
from metamotivo.agents.mqe.model import MQEModelConfig
from metamotivo.goal_zero import TemporalLocalGraphConfig, build_graph, discretization


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def reference_temporal_clusters(model, replay_buffer, config, batch_size):
    from metamotivo.goal_zero.graph import graph_memory_preflight

    data = replay_buffer["train"].get_ordered_transitions()
    observations, ends = data["observations"], torch.as_tensor(data["ends"])
    states = model.encode_states(observations, batch_size)
    indices = torch.arange(len(states))
    evaluated = indices + config.horizon <= ends
    scores = torch.ones(len(states), dtype=torch.float64)
    for current in indices[evaluated].split(batch_size):
        scores[current] = model.step_distance(states[current], states[current + config.horizon]) / config.horizon
    retained = indices[~evaluated | (scores >= config.te_threshold)]
    if not len(retained):
        raise ValueError("Temporal efficiency filtering retained no states")
    members = states[retained]
    seeds = [0]
    assignments = torch.zeros(len(members), dtype=torch.long)
    # Cache distances for a block of candidates. Only a newly opened seed needs
    # another distance column; this preserves exact sequential assignments without
    # transferring/recomputing all seed features separately for every replay state.
    block_size = min(batch_size, 256)
    for start in range(1, len(members), block_size):
        stop = min(start + block_size, len(members))
        block = members[slice(start, stop)]
        seed_states = members[torch.tensor(seeds)]
        forward = model.pairwise_step_distances(block, seed_states, config.pair_batch_size)
        reverse = model.pairwise_step_distances(seed_states, block, config.pair_batch_size).T
        distances = (forward + reverse) / 2
        for offset in range(len(block)):
            nearest = int(distances[offset].argmin())
            if distances[offset, nearest] > config.horizon / 2:
                nearest = len(seeds)
                seeds.append(start + offset)
                graph_memory_preflight(len(seeds), config.max_dense_bytes)
                forward = model.pairwise_step_distances(block, members[start + offset], config.pair_batch_size)
                reverse = model.pairwise_step_distances(members[start + offset], block, config.pair_batch_size).T
                distances = torch.cat([distances, (forward + reverse) / 2], dim=1)
            assignments[start + offset] = nearest
        if start == 1 or (start - 1) % (block_size * 128) == 0:
            print(f"Temporal clustering: {stop}/{len(members)} retained states, {len(seeds)} clusters", flush=True)
    centers, representatives = model.cluster_centroids(members, assignments)
    return centers, {
        "num_candidates": len(states),
        "retained_indices": retained,
        "cluster_assignments": assignments,
        "representative_indices": retained[representatives],
        "temporal_efficiency": scores,
        "te_evaluated": evaluated,
    }


def make_model(name):
    if name == "gas":
        cfg = GASModelConfig(device="cpu", distance_discount=0.99, archi={"hidden_dim": 16, "hidden_layers": 1, "latent_dim": 8})
    else:
        critic = {"hidden_dim": 16, "hidden_layers": 1, "latent_dim": 16, "num_parallel": 5}
        if name == "mqe":
            critic["components"] = 2
            critic["num_parallel"] = 2
        cfg = {"crl": CRLModelConfig, "mqe": MQEModelConfig}[name](
            device="cpu", distance_discount=0.99, archi={"critic": critic, "actor": {"hidden_dim": 16, "hidden_layers": 1}}
        )
    return cfg.build(gymnasium.spaces.Box(-np.inf, np.inf, (4,), np.float32), 2)


@pytest.mark.parametrize("name", ["crl", "mqe", "gas"])
@pytest.mark.parametrize("batch_size,num_states,threshold", [(1, 83, 0.5), (7, 83, 0.5), (64, 83, 0.5), (512, 523, 0)])
def test_blockwise_matches_full_encoding(name, batch_size, num_states, threshold, monkeypatch):
    torch.manual_seed(23)
    model = make_model(name)
    observations = torch.randn(num_states, 4)
    observations[10:15] = observations[9]  # idle transitions and duplicate members
    ends = torch.empty(num_states, dtype=torch.long)
    boundaries = [0, num_states // 3, 2 * num_states // 3, num_states]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ends[start:stop] = stop - 1

    class Replay:
        def get_ordered_transitions(self):
            return {"observations": observations, "ends": ends}

    replay = {"train": Replay()}
    config = TemporalLocalGraphConfig(horizon=2, te_threshold=threshold, pair_batch_size=37)
    with monkeypatch.context() as patch:
        patch.setattr(discretization, "temporal_clusters", reference_temporal_clusters)
        expected = build_graph(model, replay, config, batch_size)

    encoded_sizes = []
    encode = model.encode_states

    def tracked_encode(observations, batch_size=4096):
        encoded_sizes.append(len(observations))
        return encode(observations, batch_size)

    monkeypatch.setattr(model, "encode_states", tracked_encode)
    actual = build_graph(model, replay, config, batch_size)
    for key in ("retained_indices", "cluster_assignments", "representative_indices", "te_evaluated"):
        torch.testing.assert_close(actual.diagnostics[key], expected.diagnostics[key], rtol=0, atol=0)
    torch.testing.assert_close(actual.diagnostics["temporal_efficiency"], expected.diagnostics["temporal_efficiency"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.nodes, expected.nodes, rtol=0, atol=0)
    torch.testing.assert_close(actual.states.representations, expected.states.representations, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(actual.adjacency, expected.adjacency)
    np.testing.assert_allclose(actual.edge_distances, expected.edge_distances, atol=1e-4, rtol=1e-4)
    assert max(encoded_sizes) <= max(batch_size, len(actual.nodes))
    assert len(actual.nodes) < len(observations)


@pytest.mark.parametrize("name", ["crl", "mqe", "gas"])
def test_horizon_longer_than_every_episode(name):
    torch.manual_seed(23)
    model = make_model(name)
    observations = torch.randn(19, 4)

    class Replay:
        def get_ordered_transitions(self):
            return {"observations": observations, "ends": torch.full((len(observations),), len(observations) - 1)}

    replay = {"train": Replay()}
    config = TemporalLocalGraphConfig(horizon=1500, te_threshold=0.99)
    expected, reference = reference_temporal_clusters(model, replay, config, 7)
    actual, diagnostics = discretization.temporal_clusters(model, replay, config, 7)
    assert not diagnostics["te_evaluated"].any()
    for key in reference:
        torch.testing.assert_close(torch.as_tensor(diagnostics[key]), torch.as_tensor(reference[key]))
    torch.testing.assert_close(actual.observations, expected.observations)
    torch.testing.assert_close(actual.representations, expected.representations)
