"""Backbone-independent execution of the solved Goal Zero graph policy."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pydantic
import torch

from metamotivo.agents.step_distance import EncodedStates
from metamotivo.base import BaseConfig

from .graph import build_edge_terms, is_strongly_connected, solve_deterministic_mdp


class PolicyExecutionConfig(BaseConfig):
    name: Literal["policy_execution"] = "policy_execution"
    low_level_steps: int = pydantic.Field(default=1, gt=0)
    goal_lookahead: int = pydantic.Field(default=5, gt=0)
    planning_strategy: Literal["nearest_graph", "local_graph_value"] = "local_graph_value"
    local_radius: float | None = pydantic.Field(
        allow_inf_nan=False, default=None, gt=0, description="Defaults to 1.5 times the graph horizon, or 8 for uniform-trust graphs."
    )

    def resolve(self, graph_config) -> "PolicyExecutionConfig":
        if self.local_radius is not None:
            return self
        radius = 8.0 if graph_config.name == "uniform_trust" else 1.5 * graph_config.horizon
        return self.model_copy(update={"local_radius": radius})


@dataclass(frozen=True)
class PlanningDecision:
    goal: EncodedStates
    target_index: int
    metrics: dict[str, float]


class GoalZeroController:
    def __init__(
        self,
        model,
        offline_graph,
        reward_model,
        graph_cfg,
        planner_cfg,
        execution,
        offline_rewards=None,
        offline_solution=None,
    ):
        self.model, self.offline_graph, self.reward_model = model, offline_graph, reward_model
        self.graph_cfg, self.planner_cfg, self.execution = graph_cfg, planner_cfg, execution.resolve(graph_cfg)
        if offline_rewards is None:
            offline_rewards = reward_model.predict(model, offline_graph.states)
        self.offline_rewards = offline_rewards.detach().cpu().double()
        self.offline_edges = build_edge_terms(
            offline_graph.edge_distances, self.offline_rewards, self.offline_rewards, graph_cfg, planner_cfg
        )
        self.offline_solution = (
            offline_solution
            if offline_solution is not None
            else solve_deterministic_mdp(
                offline_graph.adjacency,
                self.offline_edges.rewards,
                self.offline_edges.discounts,
                planner_cfg.value_tolerance,
                planner_cfg.max_value_iterations,
            )
        )
        adjacency = offline_graph.adjacency
        bridges = offline_graph.diagnostics["bridge_edges"]
        bridge_distances = offline_graph.diagnostics.get("bridge_distances", torch.empty(0))
        self.graph_metrics = {
            "graph_num_nodes": float(len(offline_graph.nodes)),
            "graph_num_edges": float(adjacency.sum()),
            "graph_density": float(adjacency.mean()),
            "graph_strongly_connected": float(is_strongly_connected(adjacency)),
            "graph_bridge_count": float(len(bridges)),
            "graph_bridge_distance_mean": float(bridge_distances.mean()) if bridge_distances.numel() else 0.0,
            "graph_bridge_distance_max": float(bridge_distances.max()) if bridge_distances.numel() else 0.0,
            "value_iterations": float(self.offline_solution.iterations),
            "value_residual": self.offline_solution.residual,
            "trust_region_enabled": float(graph_cfg.name == "uniform_trust" and planner_cfg.mode != "one_step"),
            "trust_region_distance_mean": float(offline_graph.edge_distances[adjacency].mean()),
            "trust_region_distance_max": float(offline_graph.edge_distances[adjacency].max()),
            "trust_region_penalized_edge_fraction": float(
                (self.offline_edges.weights[adjacency] > self.offline_edges.durations[adjacency]).mean()
            ),
        }
        if "retained_indices" in offline_graph.diagnostics:
            self.graph_metrics["graph_te_retained_fraction"] = (
                len(offline_graph.diagnostics["retained_indices"]) / offline_graph.diagnostics["num_candidates"]
            )

    @torch.no_grad()
    def plan(self, observation):
        if observation.ndim == self.offline_graph.nodes.ndim - 1:
            observation = observation.unsqueeze(0)
        if observation.shape != self.offline_graph.nodes[:1].shape:
            raise ValueError("Plan requires one observation matching graph states")
        current = self.model.encode_states(observation)
        distances = self.model.pairwise_step_distances(current, self.offline_graph.states, self.graph_cfg.pair_batch_size).numpy()[0]
        anchor = int(distances.argmin())
        metrics = {**self.graph_metrics, **self.model.distance_diagnostics(), "nearest_graph_index": float(anchor)}
        if self.execution.planning_strategy == "nearest_graph":
            source = anchor
            edge_target = int(self.offline_solution.policy[source])
            target = source
            for _ in range(self.execution.goal_lookahead):
                target = int(self.offline_solution.policy[target])
            edges = self.offline_edges
            source_reward = float(self.offline_rewards[source])
            distance = self.offline_graph.edge_distances[source, edge_target]
        else:
            candidates = np.flatnonzero(distances <= self.execution.local_radius)
            fallback = not len(candidates)
            if fallback:
                candidates = np.array([anchor])
            source_reward = float(self.reward_model.predict(self.model, current)[0])
            edges = build_edge_terms(distances[None, :], [source_reward], self.offline_rewards, self.graph_cfg, self.planner_cfg)
            q = edges.rewards[0] + edges.discounts[0] * self.offline_solution.values
            target = int(candidates[q[candidates].argmax()])
            source, edge_target, distance = 0, target, distances[target]
            metrics.update(local_candidates=float(len(candidates)), nearest_fallback=float(fallback))
        reward, discount = edges.rewards[source, edge_target], edges.discounts[source, edge_target]
        metrics.update(
            selected_goal_reward=float(self.offline_rewards[target]),
            selected_edge_distance=float(distance),
            selected_edge_weight=float(edges.weights[source, edge_target]),
            selected_edge_discount=float(discount),
            current_state_reward=source_reward,
            selected_accumulated_reward=float(reward),
            selected_action_value=float(reward + discount * self.offline_solution.values[edge_target]),
            reward_accumulation_enabled=float(self.planner_cfg.mode != "one_step"),
            reward_interpolation_enabled=float(self.planner_cfg.mode == "temporal_interpolated"),
        )
        return PlanningDecision(self.offline_graph.states[target], target, metrics)
