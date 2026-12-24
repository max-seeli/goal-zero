"""Shared graph geometry and deterministic semi-Markov planning."""

from dataclasses import dataclass
from typing import Annotated, Literal

import networkx as nx
import numpy as np
import pydantic
import torch

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.base import BaseConfig


class TemporalGraphConfig(BaseConfig):
    """Shared settings for graphs built from temporal clusters."""

    horizon: int = pydantic.Field(default=8, gt=0)
    te_threshold: float = pydantic.Field(allow_inf_nan=False, default=0.9, ge=0, le=1)
    pair_batch_size: int = pydantic.Field(default=4096, gt=0)
    max_dense_bytes: int = pydantic.Field(default=12 * 1024**3, gt=0)


class TemporalLocalGraphConfig(TemporalGraphConfig):
    name: Literal["temporal_local"] = "temporal_local"


class TemporalDenseGraphConfig(TemporalGraphConfig):
    name: Literal["temporal_dense"] = "temporal_dense"


class UniformTrustGraphConfig(BaseConfig):
    name: Literal["uniform_trust"] = "uniform_trust"
    num_states: int = pydantic.Field(default=1000, ge=2)
    seed: int = 0
    trust_region_radius: float = pydantic.Field(allow_inf_nan=False, default=40, gt=0)
    trust_region_penalty_base: float = pydantic.Field(allow_inf_nan=False, default=1.5, gt=1)
    pair_batch_size: int = pydantic.Field(default=4096, gt=0)
    max_dense_bytes: int = pydantic.Field(default=12 * 1024**3, gt=0)


class UniformGraphConfig(BaseConfig):
    """Shared settings for horizon-based graphs built from uniform samples."""

    num_states: int = pydantic.Field(default=1000, ge=2)
    seed: int = 0
    horizon: int = pydantic.Field(default=8, gt=0)
    pair_batch_size: int = pydantic.Field(default=4096, gt=0)
    max_dense_bytes: int = pydantic.Field(default=12 * 1024**3, gt=0)


class UniformLocalGraphConfig(UniformGraphConfig):
    name: Literal["uniform_local"] = "uniform_local"


class UniformDenseGraphConfig(UniformGraphConfig):
    """All off-diagonal edges; horizon sets the default online attachment radius only."""

    name: Literal["uniform_dense"] = "uniform_dense"


GoalZeroGraphConfig = Annotated[
    TemporalLocalGraphConfig | TemporalDenseGraphConfig | UniformTrustGraphConfig | UniformLocalGraphConfig | UniformDenseGraphConfig,
    pydantic.Field(discriminator="name"),
]


class MDPPlannerConfig(BaseConfig):
    name: Literal["mdp"] = "mdp"
    mode: Literal["one_step", "temporal_constant", "temporal_interpolated"] = "temporal_constant"
    primitive_discount: float = pydantic.Field(allow_inf_nan=False, default=0.995, gt=0, lt=1)
    value_tolerance: float = pydantic.Field(allow_inf_nan=False, default=1e-6, gt=0)
    max_value_iterations: int = pydantic.Field(default=25000, gt=0)


@dataclass(frozen=True)
class ReachabilityGraph:
    states: EncodedStates
    adjacency: np.ndarray
    edge_distances: np.ndarray
    diagnostics: dict

    @property
    def nodes(self):
        return self.states.observations

    def reachable_from(self, starting_nodes: np.ndarray) -> np.ndarray:
        """Return the nodes reachable along directed edges, including the start mask."""
        reachable = np.asarray(starting_nodes, dtype=bool).copy()
        while True:
            expanded = reachable | self.adjacency[reachable].any(axis=0)
            if np.array_equal(expanded, reachable):
                return reachable
            reachable = expanded


def is_strongly_connected(adjacency):
    return nx.is_strongly_connected(nx.from_numpy_array(adjacency, create_using=nx.DiGraph))


def graph_memory_preflight(num_nodes, max_bytes):
    estimate = int(num_nodes) ** 2 * 80
    if estimate > max_bytes:
        raise ValueError(f"Graph with {num_nodes} nodes needs about {estimate / 1024**3:.2f} GiB; limit {max_bytes / 1024**3:.2f} GiB")
    return estimate


def local_adjacency(distances, horizon, bridges=()):
    adjacency = distances <= horizon
    np.fill_diagonal(adjacency, False)
    bridges = list(bridges)
    for i, j in bridges:
        adjacency[i, j] = adjacency[j, i] = True
    while True:
        graph = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
        groups = sorted((sorted(g) for g in nx.strongly_connected_components(graph)), key=lambda g: g[0])
        if len(groups) == 1:
            break
        labels = np.empty(len(distances), dtype=int)
        for label, members in enumerate(groups):
            labels[members] = label
        costs = np.where(labels[:, None] != labels[None, :], np.maximum(distances, distances.T), np.inf)
        i, j = np.unravel_index(costs.argmin(), costs.shape)
        adjacency[i, j] = adjacency[j, i] = True
        bridges.append((i, j))
    return adjacency, torch.tensor(bridges, dtype=torch.long).reshape(-1, 2)


def build_graph(model, replay_buffer, config, batch_size=4096):
    from .discretization import temporal_clusters, uniform_states

    if isinstance(config, TemporalGraphConfig):
        states, diagnostics = temporal_clusters(model, replay_buffer, config, batch_size)
    else:
        states, diagnostics = uniform_states(model, replay_buffer, config, batch_size)
    if len(states) < 2:
        raise ValueError("Goal Zero graph requires at least two nodes; check distances, horizon and TE threshold")
    graph_memory_preflight(len(states), config.max_dense_bytes)
    distances = model.pairwise_step_distances(states, states, config.pair_batch_size).numpy()
    return _graph_from_distances(states, distances, config, {**diagnostics, **model.distance_diagnostics()})


def extend_graph(model, graph, extra, config):
    """Attach task-specific goals, keeping the original nodes, distances and bridges."""
    graph_memory_preflight(len(graph.states) + len(extra), config.max_dense_bytes)
    states = type(graph.states).concatenate([graph.states, extra])
    incoming = model.pairwise_step_distances(graph.states, extra, config.pair_batch_size).numpy()
    outgoing = model.pairwise_step_distances(extra, states, config.pair_batch_size).numpy()
    distances = np.vstack([np.hstack([graph.edge_distances, incoming]), outgoing])
    return _graph_from_distances(states, distances, config, graph.diagnostics, graph.diagnostics["bridge_edges"].tolist())


def _graph_from_distances(states, distances, config, diagnostics, bridges=()):
    if not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Graph distances must be finite and nonnegative")
    if config.name in {"temporal_local", "uniform_local"}:
        adjacency, bridges = local_adjacency(distances, config.horizon, bridges)
    else:
        adjacency = ~np.eye(len(states), dtype=bool)
        bridges = torch.empty((0, 2), dtype=torch.long)
    i, j = bridges.numpy().T
    bridge_distances = torch.from_numpy(np.column_stack([distances[i, j], distances[j, i]]))
    return ReachabilityGraph(states, adjacency, distances, {**diagnostics, "bridge_edges": bridges, "bridge_distances": bridge_distances})


def trust_region_edge_weights(durations, radius, penalty_base):
    durations = np.asarray(durations, dtype=np.float64)
    logs = np.log(durations) + np.where(durations >= radius, durations / radius * np.log(penalty_base), 0)
    return np.exp(np.minimum(logs, np.log(np.finfo(np.float64).max) - 1))


@dataclass(frozen=True)
class EdgeTerms:
    durations: np.ndarray
    weights: np.ndarray
    discounts: np.ndarray
    rewards: np.ndarray


def build_edge_terms(distances, source_rewards, target_rewards, graph_config, planner):
    distances = np.asarray(distances, dtype=np.float64)
    if not np.isfinite(distances).all() or (distances < 0).any():
        raise ValueError("Edge distances must be finite and nonnegative")
    source = np.asarray(source_rewards, dtype=np.float64).reshape(-1, 1)
    target = np.asarray(target_rewards, dtype=np.float64).reshape(1, -1)
    if distances.shape != (len(source), target.shape[1]):
        raise ValueError("Reward and distance shapes do not match")
    gamma = planner.primitive_discount
    duration = np.maximum(distances, 1)
    if planner.mode == "one_step":
        return EdgeTerms(duration, np.ones_like(duration), np.full_like(duration, gamma), np.broadcast_to(source, duration.shape).copy())
    weights = duration.copy()
    if graph_config.name == "uniform_trust":
        weights = trust_region_edge_weights(duration, graph_config.trust_region_radius, graph_config.trust_region_penalty_base)
    with np.errstate(under="ignore", over="ignore"):
        continuation = np.exp(weights * np.log(gamma))
    if planner.mode == "temporal_constant":
        rewards = source * (-np.expm1(duration * np.log(gamma))) / (1 - gamma)
    else:
        source_weight, target_weight = temporal_interpolated_reward_weights(duration, gamma)
        rewards = source_weight * source + target_weight * target
    return EdgeTerms(duration, weights, continuation, rewards)


def temporal_interpolated_reward_weights(durations: np.ndarray, primitive_discount: float) -> tuple[np.ndarray, np.ndarray]:
    """Discounted linear endpoint rewards, excluding the arrival-time reward.

    For integer duration n, return weights for sum_{t=0}^{n-1}
    gamma**t * ((1-t/n)*r_source + (t/n)*r_destination). For real durations
    n >= 1, use the analytic extension of these geometric sums. Keep physical
    duration explicit: even when gamma**n underflows, the destination weight
    remains nonzero for finite n. Infinite duration gives source/(1-gamma).
    """
    if not 0 < primitive_discount < 1:
        raise ValueError("primitive_discount must be in (0, 1)")
    duration = np.asarray(durations, dtype=np.float64)
    if np.isnan(duration).any() or (duration < 1).any():
        raise ValueError("Interpolated rewards require duration >= 1")
    decay = -np.log(primitive_discount)
    elapsed_decay = decay * duration

    def centered_inverse_expm1(x):
        # Remove the shared 1/x term before subtraction. This avoids catastrophic
        # cancellation as gamma approaches one, including for one-step edges.
        x = np.asarray(x)
        small = x < 0.01
        result = np.empty_like(x)
        y = x[small]
        result[small] = -0.5 + y / 12 - y**3 / 720 + y**5 / 30240
        with np.errstate(over="ignore"):
            result[~small] = 1 / np.expm1(x[~small]) - 1 / x[~small]
        return result

    destination_fraction = centered_inverse_expm1(decay) / duration - centered_inverse_expm1(elapsed_decay)
    destination_fraction = np.clip(destination_fraction, 0, 1)
    total = np.where(duration == 1, 1.0, -np.expm1(-elapsed_decay) / (1 - primitive_discount))
    destination = total * destination_fraction
    return total - destination, destination


@dataclass(frozen=True)
class MDPSolution:
    values: np.ndarray
    policy: np.ndarray
    iterations: int
    residual: float


def solve_deterministic_mdp(adjacency, edge_rewards, edge_discounts, tolerance=1e-6, max_iterations=25000):
    """Value iteration with explicit edge rewards, including zero continuations."""
    adjacency = np.asarray(adjacency, dtype=bool)
    rewards, discounts = np.asarray(edge_rewards, dtype=np.float64), np.asarray(edge_discounts, dtype=np.float64)
    n = len(adjacency)
    if adjacency.shape != (n, n) or rewards.shape != (n, n) or discounts.shape != (n, n):
        raise ValueError("Adjacency, edge rewards and discounts must have matching square shapes")
    if not adjacency.any(1).all() or not n:
        raise ValueError("Every graph node must have an outgoing edge")
    if not np.isfinite(rewards).all() or not np.isfinite(discounts).all() or (discounts < 0).any() or (discounts >= 1).any():
        raise ValueError("Finite rewards and discounts in [0, 1) are required")
    if tolerance <= 0 or max_iterations <= 0:
        raise ValueError("Invalid value iteration limits")
    positive = adjacency & (discounts > 0)
    sparse = positive.sum() * 4 < adjacency.size
    if sparse:
        sources, targets = np.nonzero(positive)
        counts = np.bincount(sources, minlength=n)
        offsets = np.r_[0, counts.cumsum()]
        rows = np.flatnonzero(counts)
        zero_rewards = np.where(adjacency & ~positive, rewards, -np.inf)
        zero_values = zero_rewards.max(1)
        zero_policy = zero_rewards.argmax(1)
    values = np.zeros(n)
    for iteration in range(1, max_iterations + 1):
        if sparse:
            action_values = rewards[sources, targets] + discounts[sources, targets] * values[targets]
            updated = zero_values.copy()
            updated[rows] = np.maximum(updated[rows], np.maximum.reduceat(action_values, offsets[rows]))
        else:
            action_values = np.where(adjacency, rewards + discounts * values[None, :], -np.inf)
            updated = action_values.max(1)
        residual = float(np.max(np.abs(updated - values)))
        values = updated
        if residual <= tolerance:
            if sparse:
                policy = np.where(zero_values == values, zero_policy, n)
                for row in rows:
                    start, end = offsets[row : row + 2]
                    optimal = targets[start:end][action_values[start:end] == values[row]]
                    if len(optimal):
                        policy[row] = min(policy[row], optimal.min())
            else:
                policy = action_values.argmax(1)
            return MDPSolution(values, policy, iteration, residual)
    raise RuntimeError(f"Goal Zero value iteration did not converge after {max_iterations} iterations (residual={residual})")
