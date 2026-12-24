"""Frank-Wolfe on discounted primitive-time occupancies of a fixed graph.

An edge of duration tau assigns (1-gamma**tau)/(1-gamma) discounted
primitive steps to its source. Episode-level mixtures preserve these occupancies.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pydantic
from scipy.optimize import brentq
from scipy.sparse import csc_matrix, eye
from scipy.sparse.linalg import splu
from scipy.special import xlogy

from metamotivo.base import BaseConfig
from metamotivo.goal_zero.graph import MDPSolution, build_edge_terms, solve_deterministic_mdp


class FrankWolfeConfig(BaseConfig):
    max_components: int = pydantic.Field(default=200, ge=1)
    gap_tolerance: float = pydantic.Field(default=1e-4, gt=0, allow_inf_nan=False)


class ConcaveUtility(Protocol):
    def value(self, occupancy: np.ndarray) -> float: ...
    def gradient(self, occupancy: np.ndarray) -> np.ndarray: ...


class ShannonEntropy:
    def value(self, occupancy):
        return float(-xlogy(occupancy, occupancy).sum())

    def gradient(self, occupancy):
        if (occupancy <= 0).any():
            raise ValueError("Entropy gradients require strictly positive occupancy")
        return -1 - np.log(occupancy)


@dataclass(frozen=True)
class PolicyEvaluation:
    decision_visits: np.ndarray
    occupancy: np.ndarray


def evaluate_policy(policy, edge_durations, primitive_discount, initial_distribution=None):
    """Evaluate a fixed policy under the temporal-constant approximation.

    With tau_i = tau[i, pi(i)] and beta_i = gamma**tau_i, construct
    K[i, pi(i)] = beta_i, solve (I-K.T)nu = rho_0, and compute
    m_i = (1-beta_i)nu_i. Fractional durations retain the analytic extension.

    Inputs are prepared by the graph planner; rho_0 is validated by the optimizer.
    """
    policy = np.asarray(policy)
    durations = np.asarray(edge_durations, dtype=np.float64)
    gamma = primitive_discount
    n = len(policy)
    rho_0 = np.full(n, 1 / n) if initial_distribution is None else np.asarray(initial_distribution, dtype=np.float64)

    # beta_i = gamma**tau_i; expm1 accurately computes 1-beta_i near zero.
    tau = durations[np.arange(n), policy]
    log_beta = tau * np.log(gamma)
    beta, one_minus_beta = np.exp(log_beta), -np.expm1(log_beta)
    kernel = csc_matrix((beta, (np.arange(n), policy)), shape=(n, n))

    # (I-K.T)nu = rho_0, then m_i = (1-beta_i)nu_i.
    factor = splu(eye(n, format="csc") - kernel.T)
    decision_visits = factor.solve(rho_0)
    occupancy = one_minus_beta * decision_visits
    if not np.isfinite(occupancy).all() or (occupancy < 0).any() or not np.isclose(occupancy.sum(), 1, rtol=0):
        raise RuntimeError("Invalid discounted policy occupancy")

    return PolicyEvaluation(decision_visits, occupancy)


@dataclass(frozen=True)
class FrankWolfeComponent:
    node_rewards: np.ndarray
    solution: MDPSolution
    occupancy: np.ndarray


@dataclass(frozen=True)
class FrankWolfeSolution:
    components: tuple[FrankWolfeComponent, ...]
    weights: np.ndarray
    occupancy: np.ndarray
    history: list[dict[str, float]]
    converged: bool


def validate_exploration_planner(graph_config, planner_config):
    if planner_config.mode != "temporal_constant" or graph_config.name == "uniform_trust":
        raise ValueError("Exploration requires temporal_constant planning with physical durations and no uniform_trust penalty")


def solve_frank_wolfe(graph, graph_config, planner_config, config=None, utility=None, initial_distribution=None, progress=None):
    """Optimize a concave utility using fixed graph starts and episode mixtures.

    The final history record evaluates the returned mixture, also at the component
    budget. Stopping uses the approximate gap from the converged graph planner.
    """
    validate_exploration_planner(graph_config, planner_config)
    config = FrankWolfeConfig() if config is None else config
    utility = ShannonEntropy() if utility is None else utility
    n, gamma = len(graph.nodes), planner_config.primitive_discount
    initial = np.full(n, 1 / n) if initial_distribution is None else np.asarray(initial_distribution, dtype=np.float64)
    if initial.shape != (n,) or not np.isfinite(initial).all() or (initial < 0).any() or not np.isclose(initial.sum(), 1, rtol=0):
        raise ValueError("Initial distribution must be a probability vector")
    reachable = graph.reachable_from(initial > 0)
    geometry = build_edge_terms(graph.edge_distances, np.zeros(n), np.zeros(n), graph_config, planner_config)
    accumulation = -np.expm1(geometry.durations * np.log(gamma)) / (1 - gamma)

    def oracle(rewards):
        edge_rewards = accumulation * rewards[:, None]
        solution = solve_deterministic_mdp(
            graph.adjacency,
            edge_rewards,
            geometry.discounts,
            planner_config.value_tolerance,
            planner_config.max_value_iterations,
        )
        evaluation = evaluate_policy(solution.policy, geometry.durations, gamma, initial)
        return FrankWolfeComponent(rewards.copy(), solution, evaluation.occupancy)

    first = oracle(np.zeros(n))
    components, weights, occupancy, history = [first], np.ones(1), first.occupancy.copy(), []
    # Exact entropy has an infinite derivative at zero. Seed its relative
    # interior with real policies, without smoothing or changing rho_0.
    if isinstance(utility, ShannonEntropy):
        while (reachable & (occupancy == 0)).any():
            if len(components) >= config.max_components:
                raise RuntimeError("Component budget is too small to initialize positive occupancy on reachable nodes")
            uncovered = reachable & (occupancy == 0)
            candidate = oracle(uncovered.astype(np.float64))
            if not (candidate.occupancy[uncovered] > 0).any():
                raise RuntimeError("Support initialization oracle is insufficiently accurate to reach uncovered nodes")
            components.append(candidate)
            weights = np.full(len(components), 1 / len(components))
            occupancy = weights @ np.stack([component.occupancy for component in components])

    def gradient_at(point):
        gradient = np.zeros(n)
        gradient[reachable] = utility.gradient(point[reachable])
        return gradient

    for update in range(config.max_components):
        gradient = gradient_at(occupancy)
        if gradient.shape != (n,) or not np.isfinite(gradient).all():
            raise ValueError("Utility gradient must contain one finite reward per node")
        candidate = oracle(gradient)
        direction = candidate.occupancy - occupancy
        gap = float(gradient @ direction)
        history.append(
            {
                "update": update,
                "components": len(components),
                "utility": utility.value(occupancy),
                "gap": gap,
                "step_size": 0.0,
            }
        )
        if progress is not None:
            progress(history[-1])
        converged = gap <= config.gap_tolerance
        at_component_budget = len(components) >= config.max_components
        if converged or at_component_budget:
            return FrankWolfeSolution(tuple(components), weights, occupancy, history, converged)

        def derivative(step):
            point = (1 - step) * occupancy + step * candidate.occupancy
            if isinstance(utility, ShannonEntropy) and (point[reachable] <= 0).any():
                return -np.inf
            return float(gradient_at(point) @ direction)

        step = 1.0 if derivative(1.0) >= 0 else brentq(derivative, 0, 1)
        updated = (1 - step) * occupancy + step * candidate.occupancy
        before, after = utility.value(occupancy), utility.value(updated)
        if after < before and not np.isclose(after, before, rtol=0):
            raise RuntimeError("Frank-Wolfe line search decreased the utility")
        weights = np.r_[(1 - step) * weights, step]
        components.append(candidate)
        occupancy = updated
        history[-1]["step_size"] = step
