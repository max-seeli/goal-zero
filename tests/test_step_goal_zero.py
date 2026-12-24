"""Scientific invariants of the shared distance/graph/planning pipeline."""

import itertools
import json
import math

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.gas.model import GASModelArchiConfig, GASModelConfig
from metamotivo.agents.mqe.model import MQEModelArchiConfig, MQEModelConfig
from metamotivo.agents.mqe.nn_models import MQEActorArchiConfig, MQECriticArchiConfig
from metamotivo.evaluations.goal_zero import GoalZeroEvaluationProblem
from metamotivo.evaluations.reward_examples import RewardExamples
from metamotivo.goal_zero import (
    GoalZeroController,
    MDPPlannerConfig,
    PolicyExecutionConfig,
    RBFRewardModelConfig,
    ReachabilityGraph,
    TemporalLocalGraphConfig,
    UniformDenseGraphConfig,
    UniformLocalGraphConfig,
    UniformTrustGraphConfig,
    build_edge_terms,
    build_graph,
    load_goal_zero_backend,
    symmetric_step_distances,
)
from metamotivo.goal_zero.discretization import high_reward_states
from metamotivo.goal_zero.graph import extend_graph, local_adjacency, solve_deterministic_mdp, temporal_interpolated_reward_weights


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def backbone(name, device="cpu"):
    space = gymnasium.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    if name == "gas":
        model = GASModelConfig(
            device=device, distance_discount=0.9, archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=2)
        ).build(space, 1)
        model.tdr = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
    else:
        model = MQEModelConfig(
            device=device,
            distance_discount=0.9,
            archi=MQEModelArchiConfig(
                critic=MQECriticArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=4, components=1),
                actor=MQEActorArchiConfig(hidden_dim=8, hidden_layers=1),
            ),
        ).build(space, 1)
        model.state_representations = lambda x: torch.cat([x, x], -1).unsqueeze(0).expand(2, -1, -1)
    return model


class Replay:
    observations = torch.tensor([[0.0, 0.0], [3.0, 0.0], [6.0, 0.0], [9.0, 0.0], [0.0, 0.0], [0.0, 0.0]])

    def get_full_observations(self):
        return self.observations

    def get_ordered_transitions(self):
        return {"observations": self.observations, "ends": torch.tensor([3, 3, 3, 3, 5, 5])}


def test_high_reward_nodes_keep_existing_graph_and_select_distinct_goals():
    model = backbone("gas")
    cfg = TemporalLocalGraphConfig(horizon=1, te_threshold=0.9)
    graph = build_graph(model, {"train": Replay()}, cfg)
    old = graph.nodes
    new = torch.tensor([[2.0, 0.0], [2.0, 0.0], [5.0, 0.0], [7.0, 0.0]])
    bank = model.encode_states(torch.cat([old[:1], new]))
    rewards = torch.tensor([10.0, 9.0, 9.0, 8.0, 1.0])
    extra = high_reward_states(bank, rewards, old, 2)
    torch.testing.assert_close(extra.observations, new[[0, 2]])

    augmented = extend_graph(model, graph, extra, cfg)
    torch.testing.assert_close(augmented.nodes, torch.cat([old, new[[0, 2]]]))
    np.testing.assert_array_equal(augmented.adjacency[: len(old), : len(old)], graph.adjacency)
    np.testing.assert_allclose(augmented.edge_distances, model.pairwise_step_distances(augmented.states, augmented.states))
    assert augmented.reachable_from(np.arange(len(augmented.nodes)) == 0).all()
    assert not augmented.adjacency.diagonal().any()


@pytest.mark.parametrize("beta", [0.9, 0.99, 0.995])
def test_conversion_roundtrip(beta):
    steps = torch.tensor([0.0, 1.0, 8.0, 48.0, 200.0], dtype=torch.float64)
    mqe = backbone("mqe")
    gas = backbone("gas")
    torch.testing.assert_close(mqe._native_to_steps(-math.log(beta) * steps, beta), steps)
    native = -torch.expm1(steps * math.log(beta)) / (1 - beta)
    torch.testing.assert_close(gas._native_to_steps(native, beta), steps.clamp(max=math.log(1e-6) / math.log(beta)), atol=1e-5, rtol=1e-6)
    cap = gas._native_to_steps(torch.tensor([1 / (1 - beta), 2 / (1 - beta)], dtype=torch.float64), beta)
    torch.testing.assert_close(cap, torch.full_like(cap, math.log(1e-6) / math.log(beta)))


@pytest.mark.parametrize("name", ["mqe", "gas"])
def test_distance_batch_centroid_and_reward(name):
    model = backbone(name)
    states = model.encode_states(Replay.observations)
    pairs = model.pairwise_step_distances(states, states, batch_size=3)
    assert torch.equal(pairs.diag(), torch.zeros(6, dtype=torch.float64))
    torch.testing.assert_close(pairs[0], model.step_distance(states[torch.zeros(6, dtype=torch.long)], states))
    if name == "mqe":
        assert not torch.allclose(pairs, pairs.T)
    centroids, representatives = model.cluster_centroids(states, torch.tensor([0, 0, 1, 1, 0, 0]))
    torch.testing.assert_close(centroids.representations[:, 1], states.representations[:, 2:4].mean(1))
    assert representatives[1] in (2, 3)
    reward = RBFRewardModelConfig(bandwidth=4).build()
    labels = torch.arange(6, dtype=torch.float64)
    reward.fit(states, labels)
    distances = symmetric_step_distances(model, centroids, states)
    expected = torch.softmax(-0.5 * (distances / 4).square(), 1) @ labels
    torch.testing.assert_close(reward.predict(model, centroids), expected)


@pytest.mark.parametrize("name", ["mqe", "gas"])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_problem_device_transfer_preserves_predictions_and_planning(name, device):
    model = backbone(name, device=device)
    examples = model.encode_states(Replay.observations)
    graph_config = UniformTrustGraphConfig(num_states=8, seed=4)
    graph = build_graph(model, {"train": Replay()}, graph_config)
    problem = GoalZeroEvaluationProblem(
        graph,
        RewardExamples(examples.observations, examples.observations),
        examples,
        symmetric_step_distances(model, graph.states, examples),
    )
    resident = problem.to(model.device)
    controllers, predictions = [], []
    for candidate in (problem, resident):
        reward = RBFRewardModelConfig().build()
        reward.fit(candidate.reward_states, torch.arange(len(examples)).double())
        predictions.append(reward.predict(model, examples))
        controllers.append(
            GoalZeroController(
                model,
                candidate.offline_graph,
                reward,
                graph_config,
                MDPPlannerConfig(primitive_discount=0.8),
                PolicyExecutionConfig(),
                offline_rewards=reward.predict_distances(candidate.reward_distances),
            )
        )
    assert torch.equal(*predictions)
    for observation in Replay.observations:
        baseline, optimized = [controller.plan(observation) for controller in controllers]
        assert baseline.target_index == optimized.target_index
        assert baseline.metrics == optimized.metrics
        obs = observation.to(model.device).unsqueeze(0)
        assert torch.equal(model.act_goal(obs, baseline.goal), model.act_goal(obs, optimized.goal))
    assert examples.representations.device.type == "cpu"
    assert graph.states.representations.device.type == "cpu"
    assert resident.reward_states.representations.device.type == device
    assert resident.offline_graph.states.representations.device.type == device
    assert resident.reward_states.observations is examples.observations
    assert resident.offline_nodes is graph.nodes
    assert resident.reward_examples is problem.reward_examples
    assert resident.reward_distances is problem.reward_distances
    assert resident.offline_graph.adjacency is graph.adjacency
    assert resident.offline_graph.edge_distances is graph.edge_distances
    assert resident.offline_graph.diagnostics is graph.diagnostics
    restored = resident.to("cpu")
    assert torch.equal(restored.reward_states.representations, examples.representations)
    assert torch.equal(restored.offline_graph.states.representations, graph.states.representations)


@pytest.mark.parametrize(
    "backend,graph_name,mode,strategy",
    list(
        itertools.product(
            ["mqe", "gas"],
            ["temporal_local", "uniform_trust", "uniform_local", "uniform_dense"],
            ["one_step", "temporal_constant", "temporal_interpolated"],
            ["nearest_graph", "local_graph_value"],
        )
    ),
)
def test_complete_matrix(backend, graph_name, mode, strategy):
    model = backbone(backend)
    config = {
        "temporal_local": TemporalLocalGraphConfig(horizon=1, te_threshold=0.9),
        "uniform_trust": UniformTrustGraphConfig(num_states=8, seed=4, trust_region_radius=2),
        "uniform_local": UniformLocalGraphConfig(num_states=8, seed=4, horizon=1),
        "uniform_dense": UniformDenseGraphConfig(num_states=8, seed=4, horizon=1),
    }[graph_name]
    graph = build_graph(model, {"train": Replay()}, config)
    assert not graph.adjacency.diagonal().any()
    if graph_name == "temporal_local":
        assert graph.diagnostics["te_evaluated"].tolist() == [True, True, True, False, True, False]
        assert 4 not in graph.diagnostics["retained_indices"]  # idle transition
        assert 5 in graph.diagnostics["retained_indices"]  # untested tail
    reward = RBFRewardModelConfig().build()
    reward.fit(model.encode_states(Replay.observations), torch.arange(6).double())
    controller = GoalZeroController(
        model, graph, reward, config, MDPPlannerConfig(mode=mode, primitive_discount=0.8), PolicyExecutionConfig(planning_strategy=strategy)
    )
    decision = controller.plan(torch.tensor([0.0, 0.0]))
    assert 0 <= decision.target_index < len(graph.nodes)
    assert torch.isfinite(model.act_goal(torch.zeros(1, 2), decision.goal)).all()
    assert np.isfinite(list(decision.metrics.values())).all()


def test_bridges_preserve_directed_distances():
    distances = np.array([[0.0, 1.0, 10.0], [5.0, 0.0, 3.0], [9.0, 8.0, 0.0]])
    adjacency, bridges = local_adjacency(distances, 2)
    assert bridges.tolist() == [[0, 1], [1, 2]]
    assert adjacency[1, 0] and adjacency[2, 1]


@pytest.mark.parametrize("horizon,radius,expected_candidates", [(2, None, 2), (4, None, 3), (4, 2.5, 1)])
def test_controller_uses_horizon_scaled_radius(horizon, radius, expected_candidates):
    model = backbone("gas")
    config = TemporalLocalGraphConfig(horizon=horizon)
    observations = torch.zeros(4, 2)
    observations[:, 0] = -torch.expm1(torch.tensor([0.0, 2.8, 5.8, 9.0]) * math.log(0.9)) / (1 - 0.9)
    states = model.encode_states(observations)
    distances = model.pairwise_step_distances(states, states).numpy()
    adjacency, bridges = local_adjacency(distances, horizon)
    graph = ReachabilityGraph(states, adjacency, distances, {"bridge_edges": bridges})
    reward = RBFRewardModelConfig().build()
    reward.fit(states, torch.ones(len(states)))
    controller = GoalZeroController(
        model, graph, reward, config, MDPPlannerConfig(primitive_discount=0.8), PolicyExecutionConfig(local_radius=radius)
    )
    assert controller.execution.local_radius == (1.5 * horizon if radius is None else radius)
    decision = controller.plan(graph.nodes[0])
    assert decision.metrics["local_candidates"] == expected_candidates
    assert decision.metrics["nearest_fallback"] == 0.0
    assert decision.metrics["selected_edge_distance"] <= controller.execution.local_radius


def test_graph_reports_a_single_bridge():
    replay = Replay()
    replay.observations = torch.tensor([[0.0, 0.0], [3.0, 0.0]])
    replay.get_ordered_transitions = lambda: {"observations": replay.observations, "ends": torch.tensor([1, 1])}
    graph = build_graph(backbone("gas"), {"train": replay}, TemporalLocalGraphConfig(horizon=1))
    assert graph.diagnostics["bridge_edges"].shape == (1, 2)
    assert graph.diagnostics["bridge_distances"].shape == (1, 2)
    np.testing.assert_allclose(graph.diagnostics["bridge_distances"], [[graph.edge_distances[0, 1], graph.edge_distances[1, 0]]])


def test_fixed_seed_assignments_then_mean_centroids():
    from metamotivo.goal_zero.discretization import temporal_clusters

    replay = Replay()
    replay.observations = torch.tensor([[0.0, 0.0], [0.4, 0.0], [0.6, 0.0], [2.0, 0.0]])
    replay.get_ordered_transitions = lambda: {"observations": replay.observations, "ends": torch.full((4,), 3)}
    centers, diagnostics = temporal_clusters(backbone("gas"), {"train": replay}, TemporalLocalGraphConfig(horizon=1, te_threshold=0), 2)
    assert diagnostics["cluster_assignments"].tolist() == [0, 0, 1, 2]
    assert diagnostics["representative_indices"].tolist() == [0, 2, 3]
    torch.testing.assert_close(centers.representations[0, :, 0], torch.tensor([0.2, 0.6, 2.0]))


def test_gas_saturation_is_reported():
    model = backbone("gas")
    source = model.encode_states(torch.zeros(3, 2))
    target = model.encode_states(torch.tensor([[0.0, 0.0], [1.0, 0.0], [20.0, 0.0]]))
    distances = model.step_distance(source, target)
    assert distances[0] == 0
    assert distances[2] == pytest.approx(math.log(1e-6) / math.log(0.9))
    assert model.distance_diagnostics()["distance_saturation_fraction"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("name", ["mqe", "gas"])
@pytest.mark.parametrize("batch_size", [1, 8, 65536])
def test_rectangular_pairwise_tiling_matches_aligned_distances(name, batch_size):
    model = backbone(name)
    encoded = model.encode_states(Replay.observations)
    source, target = encoded[:3], encoded[2:]
    actual = model.pairwise_step_distances(source, target, batch_size)
    expected = torch.stack([model.step_distance(source[torch.full((len(target),), i)], target) for i in range(len(source))])
    torch.testing.assert_close(actual, expected)


def test_clustering_checks_memory_before_finishing_assignments():
    from metamotivo.goal_zero.discretization import temporal_clusters

    with pytest.raises(ValueError, match="Graph with 2 nodes"):
        temporal_clusters(backbone("gas"), {"train": Replay()}, TemporalLocalGraphConfig(horizon=1, max_dense_bytes=80), 2)


@pytest.mark.parametrize("name", ["mqe", "gas"])
def test_nonfinite_native_predictions_fail(name, monkeypatch):
    model = backbone(name)
    states = model.encode_states(Replay.observations)
    monkeypatch.setattr(model, "_native_state_distance", lambda s, g: torch.full((len(states),), float("nan")))
    with pytest.raises(ValueError, match="Nonfinite"):
        model.step_distance(states, states)


def test_mqe_uses_the_maximum_head_after_centroid_averaging():
    from metamotivo.agents.step_distance import EncodedStates

    model = backbone("mqe")
    states = model.encode_states(Replay.observations)
    reps = states.representations.clone()
    reps[1] *= 2
    states = EncodedStates(states.observations, reps)
    centers, _ = model.cluster_centroids(states, torch.tensor([0, 0, 1, 1, 0, 0]))
    torch.testing.assert_close(centers.representations[:, 1], reps[:, 2:4].mean(1))
    expected = model._critic.mrn_distance(centers.representations[:, :1], centers.representations[:, 1:]).max(0).values.double()
    torch.testing.assert_close(model.step_distance(centers[0], centers[1]), expected / -math.log(0.9))


@pytest.mark.parametrize("mode", ["one_step", "temporal_constant", "temporal_interpolated"])
def test_trust_changes_only_continuation(mode):
    distances = np.array([[0.0, 2.0], [3.0, 0.0]])
    planner = MDPPlannerConfig(mode=mode, primitive_discount=0.8)
    local = build_edge_terms(distances, [1, 4], [1, 4], TemporalLocalGraphConfig(), planner)
    trust = build_edge_terms(distances, [1, 4], [1, 4], UniformTrustGraphConfig(trust_region_radius=1), planner)
    np.testing.assert_allclose(local.rewards, trust.rewards)
    if mode == "one_step":
        np.testing.assert_allclose(trust.discounts, 0.8)
        np.testing.assert_allclose(trust.rewards, [[1, 1], [4, 4]])
    else:
        assert np.all(trust.discounts < local.discounts)


def test_interpolation_matches_primitive_sum():
    gamma = 0.93
    for duration in (1, 2, 8, 48):
        a, b = temporal_interpolated_reward_weights(np.array([duration]), gamma)
        expected = sum(gamma**t * ((1 - t / duration) * 2 + t / duration * 5) for t in range(duration))
        np.testing.assert_allclose(a * 2 + b * 5, expected)


def test_interpolation_keeps_finite_duration_when_discount_underflows():
    durations = np.array([[1500.0, 2000.0]])
    terms = build_edge_terms(
        durations, [1.0], [4.0, 4.0], TemporalLocalGraphConfig(), MDPPlannerConfig(mode="temporal_interpolated", primitive_discount=0.5)
    )
    assert (terms.discounts == 0).all()
    expected = [sum(0.5**t * (1 + 3 * t / n) for t in range(n)) for n in (1500, 2000)]
    np.testing.assert_allclose(terms.rewards[0], expected, atol=1e-12)
    assert terms.rewards[0, 0] > terms.rewards[0, 1] > 2.0


def test_sparse_zero_discounts_keep_distinct_rewards():
    n = 8
    adjacency = ~np.eye(n, dtype=bool)
    rewards = np.tile(np.arange(n, dtype=float), (n, 1))
    discounts = np.zeros((n, n))
    result = solve_deterministic_mdp(adjacency, rewards, discounts)
    assert result.policy.tolist() == [7] * 7 + [6]
    np.testing.assert_equal(result.values, [7] * 7 + [6])
    # Exercise sparse positive continuation rows alongside zero-discount actions.
    discounts[0, 1] = 0.5
    sparse = solve_deterministic_mdp(adjacency, rewards, discounts)
    values = np.zeros(n)
    for _ in range(100):
        q = np.where(adjacency, rewards + discounts * values[None, :], -np.inf)
        values = q.max(1)
    np.testing.assert_allclose(sparse.values, values)
    np.testing.assert_equal(sparse.policy, q.argmax(1))


def test_checkpoint_requires_its_own_discount_metadata(tmp_path):
    space = gymnasium.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    model = GASModelConfig(device="cpu", archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=2)).build(space, 1)
    model.save(tmp_path / "model")
    with pytest.raises(ValueError, match="distance_discount"):
        load_goal_zero_backend(tmp_path / "model", "cpu")
    (tmp_path / "config.json").write_text(json.dumps({"name": "GASAgent", "train": {"discount": 0.98, "stage": "tdr"}}))
    with pytest.raises(ValueError, match="distance_discount"):
        load_goal_zero_backend(tmp_path / "model", "cpu")
    path = tmp_path / "model/config.json"
    config = json.loads(path.read_text())
    config["distance_discount"] = 0.98
    path.write_text(json.dumps(config))
    restored = load_goal_zero_backend(tmp_path / "model", "cpu")
    assert restored.cfg.distance_discount == 0.98
    restored.save(tmp_path / "standalone")
    assert load_goal_zero_backend(tmp_path / "standalone", "cpu").cfg.distance_discount == 0.98


@pytest.mark.parametrize("name", ["mqe", "gas"])
def test_clustering_is_independent_of_batch_boundaries(name):
    model = backbone(name)
    cfg = TemporalLocalGraphConfig(horizon=1, te_threshold=0.9, pair_batch_size=3)
    first = build_graph(model, {"train": Replay()}, cfg, batch_size=1)
    second = build_graph(model, {"train": Replay()}, cfg, batch_size=4096)
    for key in ("cluster_assignments", "representative_indices", "retained_indices"):
        torch.testing.assert_close(first.diagnostics[key], second.diagnostics[key])
    torch.testing.assert_close(first.states.representations, second.states.representations)
    np.testing.assert_allclose(first.edge_distances, second.edge_distances)


@pytest.mark.parametrize("name", ["mqe", "gas"])
def test_clustering_block_size_preserves_sequential_assignments(name):
    from metamotivo.goal_zero.discretization import temporal_clusters

    replay = Replay()
    generator = torch.Generator().manual_seed(6)
    replay.observations = torch.rand(1027, 2, generator=generator) * 6
    replay.get_ordered_transitions = lambda: {"observations": replay.observations, "ends": torch.full((1027,), 1026)}
    model = backbone(name)
    cfg = TemporalLocalGraphConfig(horizon=2, te_threshold=0, pair_batch_size=4096)
    first, first_diagnostics = temporal_clusters(model, {"train": replay}, cfg, batch_size=7)
    second, second_diagnostics = temporal_clusters(model, {"train": replay}, cfg, batch_size=512)
    for key in ("cluster_assignments", "representative_indices", "retained_indices"):
        torch.testing.assert_close(first_diagnostics[key], second_diagnostics[key])
    torch.testing.assert_close(first.observations, second.observations)
    torch.testing.assert_close(first.representations, second.representations)


def test_missing_discount_does_not_search_source_checkpoint(tmp_path):
    from metamotivo.agents.step_distance import checkpoint_distance_discount

    tdr = tmp_path / "tdr"
    policy = tmp_path / "policy"
    for path in (tdr, policy):
        (path / "model").mkdir(parents=True)
        (path / "model/config.json").write_text(json.dumps({"name": "GASModel"}))
    (tdr / "config.json").write_text(json.dumps({"name": "GASAgent", "train": {"stage": "tdr", "discount": 0.97}}))
    (policy / "config.json").write_text(
        json.dumps({"name": "GASAgent", "train": {"stage": "policy", "discount": 0.5}, "tdr_checkpoint": str(tdr / "model")})
    )
    with pytest.raises(KeyError, match="distance_discount"):
        checkpoint_distance_discount(policy / "model")


def test_gas_agent_resume_preserves_saved_representation_discount(tmp_path):
    from metamotivo.agents.gas import GASAgent, GASAgentConfig

    model = GASModelConfig(device="cpu", archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=2))
    space = gymnasium.spaces.Box(-np.inf, np.inf, (2,), np.float32)
    tdr = GASAgentConfig(model=model, train={"stage": "tdr", "discount": 0.97}).build(space, 1)
    tdr.save(tmp_path / "tdr")
    policy = GASAgentConfig(model=model, train={"stage": "policy", "discount": 0.5}, tdr_checkpoint=str(tmp_path / "tdr/model")).build(
        space, 1
    )
    policy.save(tmp_path / "policy")
    assert json.loads((tmp_path / "policy/model/config.json").read_text())["distance_discount"] == 0.97
    restored = GASAgent.load(tmp_path / "policy", device="cpu")
    assert restored._model.cfg.distance_discount == 0.97
    restored.save(tmp_path / "resaved")
    assert json.loads((tmp_path / "resaved/model/config.json").read_text())["distance_discount"] == 0.97
    for key, value in policy._model.state_dict().items():
        torch.testing.assert_close(restored._model.state_dict()[key], value)


def test_centroid_action_dispatch_stays_in_backbone(monkeypatch):
    for name in ("mqe", "gas"):
        model = backbone(name)
        states = model.encode_states(Replay.observations)
        centroids, indices = model.cluster_centroids(states, torch.tensor([0, 0, 1, 1, 0, 0]))
        received = []
        method = "act" if name == "mqe" else "act_latent_goal"
        monkeypatch.setattr(model, method, lambda obs, target, mean: received.append(target) or torch.zeros(1, 1))
        model.act_goal(torch.zeros(1, 2), centroids[1])
        expected = states.observations[indices[1] : indices[1] + 1] if name == "mqe" else centroids.representations[0, 1:2]
        torch.testing.assert_close(received[0], expected)


def test_online_and_offline_bellman_terms_match():
    model = backbone("gas")
    cfg = UniformTrustGraphConfig(num_states=5, seed=3, trust_region_radius=2)
    graph = build_graph(model, {"train": Replay()}, cfg)
    reward = RBFRewardModelConfig().build()
    reward.fit(graph.states, torch.ones(len(graph.nodes)))
    controller = GoalZeroController(
        model,
        graph,
        reward,
        cfg,
        MDPPlannerConfig(mode="temporal_interpolated", primitive_discount=0.8),
        PolicyExecutionConfig(local_radius=100),
        offline_rewards=torch.ones(len(graph.nodes)),
    )
    np.testing.assert_allclose(controller.offline_rewards, 1)
    decision = controller.plan(graph.nodes[0])
    assert decision.metrics["current_state_reward"] == pytest.approx(1.0)
    j = decision.target_index
    assert decision.metrics["selected_accumulated_reward"] == pytest.approx(controller.offline_edges.rewards[0, j])
    assert decision.metrics["selected_edge_discount"] == pytest.approx(controller.offline_edges.discounts[0, j])
