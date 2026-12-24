import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.exploration.frank_wolfe import FrankWolfeConfig, ShannonEntropy, evaluate_policy, solve_frank_wolfe
from metamotivo.goal_zero.graph import (
    MDPPlannerConfig,
    ReachabilityGraph,
    UniformDenseGraphConfig,
    build_edge_terms,
    solve_deterministic_mdp,
)


def graph_problem():
    durations = np.array([[1, 2, 5, 3], [3, 1, 2, 7], [4, 3, 1, 2], [2, 6, 4, 1]], dtype=float)
    states = EncodedStates(torch.arange(4).float()[:, None], torch.arange(4).float()[None, :, None])
    graph = ReachabilityGraph(states, ~np.eye(4, dtype=bool), durations, {"bridge_edges": torch.empty((0, 2), dtype=torch.long)})
    return graph, UniformDenseGraphConfig(num_states=4), MDPPlannerConfig(primitive_discount=0.9, value_tolerance=1e-11)


def test_occupancy_matches_primitive_cycle_and_flow():
    gamma, durations = 0.9, np.array([[1, 2, 1], [1, 1, 5], [3, 1, 1]])
    policy, initial = np.array([1, 2, 0]), np.array([1.0, 0.0, 0.0])
    evaluation = evaluate_policy(policy, durations, gamma, initial)
    explicit, node, time = np.zeros(3), 0, 0
    for _ in range(1000):
        length = durations[node, policy[node]]
        explicit[node] += (1 - gamma) * sum(gamma ** (time + offset) for offset in range(length))
        time += length
        node = policy[node]
    np.testing.assert_allclose(evaluation.occupancy, explicit, atol=1e-12)
    kernel = np.zeros((3, 3))
    kernel[np.arange(3), policy] = gamma ** durations[np.arange(3), policy]
    np.testing.assert_allclose(evaluation.decision_visits, initial + kernel.T @ evaluation.decision_visits, atol=1e-12, rtol=0)
    assert evaluation.occupancy.sum() == pytest.approx(1, abs=1e-12)


def test_fractional_durations_and_reward_identity():
    gamma = 0.995
    durations = np.array([[1.0, 2.5], [4.75, 1.0]])
    policy = np.array([1, 0])
    evaluation = evaluate_policy(policy, durations, gamma)
    beta = gamma ** durations[np.arange(2), policy]
    kernel = np.array([[0.0, beta[0]], [beta[1], 0.0]])
    visits = np.linalg.solve(np.eye(2) - kernel.T, np.full(2, 0.5))
    np.testing.assert_allclose(evaluation.occupancy, (1 - beta) * visits, atol=1e-12)
    rewards = np.array([-3.0, 2.0])
    edges = build_edge_terms(durations, rewards, rewards, UniformDenseGraphConfig(num_states=2), MDPPlannerConfig())
    values = np.linalg.solve(np.eye(2) - kernel, edges.rewards[np.arange(2), policy])
    np.testing.assert_allclose((1 - gamma) * values.mean(), evaluation.occupancy @ rewards, atol=1e-12)
    assert np.min(evaluation.occupancy) >= (1 - gamma) / 2


@pytest.mark.parametrize("mass_error", [5e-9, 2e-8])
def test_consistency_checks_keep_absolute_threshold(mass_error):
    graph, graph_config, planner = graph_problem()
    initial = np.full(4, (1 + mass_error) / 4)

    def evaluate():
        return evaluate_policy(np.array([1, 2, 3, 0]), graph.edge_distances, planner.primitive_discount, initial)

    def optimize():
        return solve_frank_wolfe(graph, graph_config, planner, FrankWolfeConfig(max_components=1), initial_distribution=initial)

    if mass_error < 1e-8:
        evaluate()
        optimize()
    else:
        with pytest.raises(ValueError, match="probability vector"):
            optimize()
        with pytest.raises(RuntimeError, match="Invalid discounted policy occupancy"):
            evaluate()


def test_entropy_gradient_and_zero_mass_value():
    utility = ShannonEntropy()
    m, direction, eps = np.array([0.2, 0.3, 0.5]), np.array([0.4, -0.7, 0.3]), 1e-6
    numerical = (utility.value(m + eps * direction) - utility.value(m - eps * direction)) / (2 * eps)
    assert numerical == pytest.approx(utility.gradient(m) @ direction, abs=1e-9)
    assert utility.value(np.array([1.0, 0.0])) == 0


@pytest.mark.parametrize("initial", [np.full(4, 0.25), np.array([1.0, 0.0, 0.0, 0.0])])
def test_frank_wolfe_matches_independent_convex_program(initial):
    graph, graph_config, planner = graph_problem()
    result = solve_frank_wolfe(graph, graph_config, planner, FrankWolfeConfig(gap_tolerance=1e-7), initial_distribution=initial)
    assert result.converged
    history = result.history
    assert np.diff([record["utility"] for record in history]).min() >= -1e-10
    np.testing.assert_allclose(result.weights.sum(), 1, atol=1e-12)
    np.testing.assert_allclose(result.occupancy, result.weights @ np.stack([c.occupancy for c in result.components]), atol=1e-12)
    src, dst = np.nonzero(graph.adjacency)
    beta = planner.primitive_discount ** graph.edge_distances[src, dst]
    flow, lift = np.zeros((4, len(src))), np.zeros((4, len(src)))
    flow[src, np.arange(len(src))] += 1
    flow[dst, np.arange(len(src))] -= beta
    lift[src, np.arange(len(src))] = 1 - beta
    x0 = np.zeros(len(src))
    for weight, component in zip(result.weights, result.components):
        visits = evaluate_policy(component.solution.policy, graph.edge_distances, planner.primitive_discount, initial).decision_visits
        for i in range(4):
            x0[(src == i) & (dst == component.solution.policy[i])] += weight * visits[i]
    utility = ShannonEntropy()
    reference = minimize(
        lambda x: -utility.value(lift @ x),
        x0,
        jac=lambda x: -lift.T @ utility.gradient(lift @ x),
        bounds=[(0, None)] * len(src),
        constraints={"type": "eq", "fun": lambda x: flow @ x - initial, "jac": lambda x: flow},
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    assert reference.success, reference.message
    difference = -reference.fun - utility.value(result.occupancy)
    assert abs(difference) < 1e-6
    assert difference <= history[-1]["gap"] + 1e-8


def test_sparse_starts_seed_reachable_support_and_respect_component_budget():
    graph, graph_config, planner = graph_problem()
    adjacency = np.eye(4, dtype=bool)
    adjacency[0, 1:3] = True
    graph = ReachabilityGraph(graph.states, adjacency, np.ones((4, 4)), graph.diagnostics)
    initial = np.array([1.0, 0.0, 0.0, 0.0])
    result = solve_frank_wolfe(
        graph, graph_config, planner, FrankWolfeConfig(max_components=3, gap_tolerance=1e-12), initial_distribution=initial
    )
    assert len(result.components) == 3
    assert not result.converged
    assert (result.occupancy[:3] > 0).all()
    assert result.occupancy[3] == 0
    assert np.isfinite(result.history[-1]["gap"])
    np.testing.assert_allclose(result.occupancy, result.weights @ np.stack([c.occupancy for c in result.components]))
    for component in result.components:
        expected = evaluate_policy(component.solution.policy, np.ones((4, 4)), planner.primitive_discount, initial)
        np.testing.assert_allclose(component.occupancy, expected.occupancy)
        assert (1 - planner.primitive_discount) * initial @ component.solution.values == pytest.approx(
            component.node_rewards @ component.occupancy, abs=1e-10
        )


def test_sparse_start_entropy_line_search_can_have_zero_endpoint_mass():
    graph, graph_config, planner = graph_problem()
    result = solve_frank_wolfe(graph, graph_config, planner, FrankWolfeConfig(max_components=12), initial_distribution=[1.0, 0.0, 0.0, 0.0])
    assert (result.occupancy > 0).all()
    assert np.diff([record["utility"] for record in result.history]).min(initial=0) >= -1e-10
    assert len(result.components) <= 12


def test_component_budget_reports_gap_at_returned_occupancy():
    graph, graph_config, planner = graph_problem()
    result = solve_frank_wolfe(graph, graph_config, planner, FrankWolfeConfig(max_components=2, gap_tolerance=1e-12))
    assert not result.converged
    assert len(result.components) == 2
    assert len(result.history) == 2
    assert result.history[-1]["utility"] == pytest.approx(ShannonEntropy().value(result.occupancy))
    for component in result.components:
        edges = build_edge_terms(graph.edge_distances, component.node_rewards, component.node_rewards, graph_config, planner)
        solution = solve_deterministic_mdp(
            graph.adjacency, edges.rewards, edges.discounts, planner.value_tolerance, planner.max_value_iterations
        )
        np.testing.assert_allclose(component.solution.values, solution.values, atol=1e-12, rtol=0)


def test_stopping_uses_computed_gap_without_oracle_error_correction():
    graph, graph_config, planner = graph_problem()
    planner = planner.model_copy(update={"value_tolerance": 100.0})
    config = FrankWolfeConfig(max_components=1)
    result = solve_frank_wolfe(graph, graph_config, planner, config)
    record = result.history[-1]
    rewards = ShannonEntropy().gradient(result.occupancy)
    edges = build_edge_terms(graph.edge_distances, rewards, rewards, graph_config, planner)
    solution = solve_deterministic_mdp(
        graph.adjacency, edges.rewards, edges.discounts, planner.value_tolerance, planner.max_value_iterations
    )
    candidate = evaluate_policy(solution.policy, edges.durations, planner.primitive_discount)
    gap = rewards @ (candidate.occupancy - result.occupancy)
    assert record["gap"] == pytest.approx(gap)
    assert result.converged == (gap <= config.gap_tolerance)
    assert "oracle_error_bound" not in record and "suboptimality_bound" not in record


@pytest.mark.parametrize("mode", ["one_step", "temporal_interpolated"])
def test_reject_inconsistent_occupancy_planning(mode):
    graph, graph_config, _ = graph_problem()
    with pytest.raises(ValueError, match="temporal_constant"):
        solve_frank_wolfe(graph, graph_config, MDPPlannerConfig(mode=mode))
