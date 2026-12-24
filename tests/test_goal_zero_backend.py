import json

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.crl.model import CRLModelConfig
from metamotivo.agents.gas.model import GASModelArchiConfig, GASModelConfig
from metamotivo.agents.mqe.model import MQEModelArchiConfig, MQEModelConfig
from metamotivo.agents.mqe.nn_models import MQEActorArchiConfig, MQECriticArchiConfig
from metamotivo.goal_zero import (
    GoalZeroBackend,
    GoalZeroController,
    MDPPlannerConfig,
    PolicyExecutionConfig,
    RBFRewardModelConfig,
    TemporalLocalGraphConfig,
    UniformTrustGraphConfig,
    build_graph,
    goal_zero_backend_name,
    load_goal_zero_backend,
    symmetric_step_distances,
)


def make_backend(name):
    if name == "gas":
        config = GASModelConfig(
            device="cpu", distance_discount=0.99, archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=4)
        )
    elif name == "mqe":
        config = MQEModelConfig(
            device="cpu",
            distance_discount=0.99,
            archi=MQEModelArchiConfig(
                critic=MQECriticArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=8, components=2),
                actor=MQEActorArchiConfig(hidden_dim=8, hidden_layers=1),
            ),
        )
    else:
        config = CRLModelConfig(
            device="cpu",
            distance_discount=0.99,
            archi={
                "critic": {"hidden_dim": 8, "hidden_layers": 1, "latent_dim": 8},
                "actor": {"hidden_dim": 8, "hidden_layers": 1},
            },
        )
    return config.build(gymnasium.spaces.Box(-np.inf, np.inf, (4,), np.float32), 2)


@pytest.mark.parametrize("name", ["mqe", "gas", "crl"])
def test_checkpoint_dispatch_and_step_distances(tmp_path, name):
    model = make_backend(name)
    model.save(tmp_path / "model")
    loaded = load_goal_zero_backend(tmp_path / "model", "cpu")
    assert isinstance(loaded, GoalZeroBackend)
    assert goal_zero_backend_name(loaded) == name
    assert goal_zero_backend_name(name.upper() + "Agent") == name
    states = torch.randn(4, 4)
    before, after = model.encode_states(states), loaded.encode_states(states)
    torch.testing.assert_close(model.pairwise_step_distances(before, before), loaded.pairwise_step_distances(after, after))
    torch.testing.assert_close(model.act_goal(states[:1], before[1]), loaded.act_goal(states[:1], after[1]))


def test_unsupported_backends_are_rejected(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"name": "unknown"}))
    with pytest.raises(ValueError, match="Unsupported Goal Zero"):
        load_goal_zero_backend(tmp_path)


def test_crl_missing_discount_rejects_parent_metadata_but_allows_explicit_override(tmp_path):
    model = make_backend("crl")
    model.save(tmp_path / "model")
    path = tmp_path / "model/config.json"
    config = json.loads(path.read_text())
    config.pop("distance_discount")
    path.write_text(json.dumps(config))
    with pytest.raises(KeyError, match="distance_discount"):
        load_goal_zero_backend(tmp_path / "model", "cpu")
    restored = load_goal_zero_backend(tmp_path / "model", "cpu", distance_discount=0.97)
    assert restored.cfg.distance_discount == 0.97
    (tmp_path / "config.json").write_text(json.dumps({"name": "CRLAgent", "train": {"discount": 0.5}}))
    with pytest.raises(KeyError, match="distance_discount"):
        load_goal_zero_backend(tmp_path / "model", "cpu")
    (tmp_path / "config.json").write_text(json.dumps({"name": "CRLAgent", "model": {"distance_discount": 0.98}}))
    with pytest.raises(KeyError, match="distance_discount"):
        load_goal_zero_backend(tmp_path / "model", "cpu")


@pytest.mark.parametrize("batch_size", [1, 5, 4096])
def test_crl_distances_and_cluster_representatives(batch_size):
    torch.manual_seed(23)
    model = make_backend("crl")
    encoded = model.encode_states(torch.randn(5, 4), batch_size=2)
    actual = model.pairwise_step_distances(encoded, encoded, batch_size)
    expected = torch.stack([model.step_distance(encoded[torch.full((len(encoded),), i)], encoded) for i in range(len(encoded))])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.diag(), torch.zeros(5, dtype=torch.float64), atol=0, rtol=0)
    signed = model.pairwise_state_distances(encoded.observations, encoded.observations, batch_size)
    # Encoding and distance queries can use different batch sizes.
    torch.testing.assert_close(actual, signed.double().clamp_min(0), atol=1e-5, rtol=1e-5)
    assert (signed < 0).any()
    assert model.distance_diagnostics()["distance_negative_fraction"] > 0
    assignments = torch.tensor([0, 0, 0, 1, 1])
    centers, representatives = model.cluster_centroids(encoded, assignments)
    torch.testing.assert_close(centers.observations, encoded.observations[representatives])
    for cluster in (0, 1):
        assert assignments[representatives[cluster]] == cluster
        torch.testing.assert_close(centers.representations[:, cluster], encoded.representations[:, representatives[cluster]])


def test_crl_reward_distances_reuse_encoded_samples():
    torch.manual_seed(23)
    model = make_backend("crl")
    current = model.encode_states(torch.randn(1, 4))
    bank = model.encode_states(torch.randn(8, 4), batch_size=3).to(model.device)
    examples = bank[torch.tensor([6, 1, 2, 5])]
    forward = model.pairwise_state_distances(current.observations, examples.observations, 3)
    reverse = model.pairwise_state_distances(examples.observations, current.observations, 3)
    expected = (forward.double().clamp_min(0) + reverse.T.double().clamp_min(0)) / 2

    phi_batch_sizes = []
    psi_batch_sizes = []
    phi_hook = model._critic.phi.register_forward_hook(lambda _, inputs, __: phi_batch_sizes.append(inputs[0].shape[1]))
    psi_hook = model._critic.psi.register_forward_hook(lambda _, inputs, __: psi_batch_sizes.append(inputs[0].shape[1]))
    try:
        for _ in range(2):
            actual = symmetric_step_distances(model, current, examples, 3)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    finally:
        phi_hook.remove()
        psi_hook.remove()
    assert sum(phi_batch_sizes) == 2 * 2 * len(examples)
    assert not psi_batch_sizes


@pytest.mark.parametrize("graph_name", ["uniform_trust", "temporal_local"])
def test_crl_builds_graph_infers_reward_and_plans(graph_name):
    torch.manual_seed(23)
    model = make_backend("crl")
    observations = torch.randn(6, 4)

    class Replay:
        def get_full_observations(self):
            return observations

        def get_ordered_transitions(self):
            return {"observations": observations, "ends": torch.full((6,), 5)}

    graph_config = (
        UniformTrustGraphConfig(num_states=6) if graph_name == "uniform_trust" else TemporalLocalGraphConfig(horizon=1, te_threshold=0)
    )
    graph = build_graph(model, {"train": Replay()}, graph_config, batch_size=3)
    examples = model.encode_states(observations)
    reward = RBFRewardModelConfig().build()
    reward.fit(examples, torch.arange(6).double())
    controller = GoalZeroController(model, graph, reward, graph_config, MDPPlannerConfig(), PolicyExecutionConfig())
    decision = controller.plan(observations[0])
    assert np.isfinite(graph.edge_distances).all()
    assert (graph.edge_distances >= 0).all()
    assert np.isfinite(list(decision.metrics.values())).all()
    action = model.act_goal(observations[:1], decision.goal)
    assert action.shape == (1, 2)
    assert torch.isfinite(action).all()
    assert (action.abs() <= 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_crl_supports_resident_cuda_representations():
    torch.manual_seed(23)
    model = make_backend("crl")
    cpu = model.encode_states(torch.randn(5, 4))
    expected = model.pairwise_step_distances(cpu, cpu)
    model.cuda()
    resident = cpu.to("cuda")
    torch.testing.assert_close(model.pairwise_step_distances(resident, resident), expected, atol=1e-4, rtol=1e-4)
    centers, _ = model.cluster_centroids(resident, torch.tensor([0, 0, 0, 1, 1]))
    assert centers.representations.is_cuda
    assert model.act_goal(cpu.observations[:1].cuda(), centers[0]).is_cuda
