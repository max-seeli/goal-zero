"""Temporal-efficiency filtering and GAS graph construction (see THIRD_PARTY_NOTICES.md)."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import networkx as nx
import numpy as np
import torch

from metamotivo.agents.gas.dataset import GASDataset, artifact_lock, first_crossing_indices
from metamotivo.base import BaseConfig


@dataclass
class GraphDiscretization:
    states: torch.Tensor
    representations: torch.Tensor
    gas_diagnostics: dict


@dataclass
class ReachabilityGraph:
    nodes: torch.Tensor
    scores: torch.Tensor
    representations: torch.Tensor
    adjacency: np.ndarray
    edge_distances: np.ndarray
    diagnostics: dict


def is_strongly_connected(adjacency):
    return nx.is_strongly_connected(nx.from_numpy_array(adjacency, create_using=nx.DiGraph))


class GASGraphInfeasibleError(ValueError):
    """A registered graph cannot satisfy its memory, occupancy, or node-count requirements."""


class GASTEDiscretizerConfig(BaseConfig):
    name: Literal["gas_te"] = "gas_te"
    horizon: int = 8
    te_threshold: float = 0.99
    representation_batch_size: int = 4096
    cache_dir: str | None = None

    def model_post_init(self, context):
        if self.horizon <= 0 or self.representation_batch_size <= 0:
            raise ValueError("GAS horizon and representation batch size must be positive")
        if not -1 <= self.te_threshold <= 1:
            raise ValueError("TE threshold must be in [-1, 1]")

    def build(self):
        return GASTEDiscretizer(self)


class GASRadiusGraphConfig(BaseConfig):
    name: Literal["gas_radius"] = "gas_radius"
    horizon: int = 8
    pair_batch_size: int = 4096
    prune_self_edges: Literal[True] = True
    adjacency_mode: Literal["radius", "replay_supported"] = "radius"
    support_steps: int = 32
    support_episodes: int = 3
    min_occupancy: float = 0.9
    max_dense_bytes: int = 12 * 1024**3

    def model_post_init(self, context):
        if self.horizon <= 0 or self.pair_batch_size <= 0:
            raise ValueError("GAS horizon and pair batch size must be positive")
        if min(self.support_steps, self.support_episodes, self.max_dense_bytes) <= 0 or not 0 < self.min_occupancy <= 1:
            raise ValueError("Invalid GAS replay support or graph memory limit")


def temporal_efficiency(features, ends, horizon, threshold, subgoal_indices=None):
    features = np.asarray(features, dtype=np.float32)
    ends = np.asarray(ends, dtype=np.int64)
    if subgoal_indices is None:
        subgoal_indices = first_crossing_indices(features, ends, horizon)
    subgoals = np.asarray(subgoal_indices)
    indices = np.arange(len(features))
    evaluated = indices + horizon <= ends
    scores = np.ones(len(features), dtype=np.float32)  # Upstream retains untested trajectory tails.
    current = indices[evaluated]
    step = features[current + horizon] - features[current]
    distance = features[subgoals[current]] - features[current]
    step /= np.linalg.norm(step, axis=-1, keepdims=True) + 1e-10
    distance /= np.linalg.norm(distance, axis=-1, keepdims=True) + 1e-10
    scores[current] = (step * distance).sum(-1)
    retained = (~evaluated) | (scores >= threshold)
    return torch.from_numpy(np.flatnonzero(retained)), torch.from_numpy(scores), torch.from_numpy(evaluated)


def td_aware_clustering(features, retained_indices, horizon):
    points = np.asarray(features, dtype=np.float32)[np.asarray(retained_indices)]
    if len(points) == 0:
        raise ValueError("GAS TE filtering retained no states")
    seeds = np.empty_like(points)
    seeds[0] = points[0]
    assignments = np.zeros(len(points), dtype=np.int64)
    count = 1
    for i in range(1, len(points)):
        distances = np.linalg.norm(points[i] - seeds[:count], axis=-1)
        nearest = distances.argmin()
        if distances[nearest] > horizon / 2:
            nearest = count
            seeds[count] = points[i]
            count += 1
        assignments[i] = nearest
    centers = np.empty((count, points.shape[1]), dtype=np.float32)
    representatives = np.empty(count, dtype=np.int64)
    for cluster in range(count):
        members = np.flatnonzero(assignments == cluster)
        centers[cluster] = points[members].mean(axis=0)
        representatives[cluster] = members[np.linalg.norm(points[members] - centers[cluster], axis=-1).argmin()]
    return torch.from_numpy(centers), torch.from_numpy(assignments), retained_indices[torch.from_numpy(representatives)]


class GASTEDiscretizer:
    def __init__(self, cfg):
        self.cfg = cfg

    @torch.no_grad()
    def discretize(self, replay_buffer, model=None):
        with artifact_lock(self.cfg.cache_dir, "nodes"):
            return self._discretize(replay_buffer, model)

    def _discretize(self, replay_buffer, model=None):
        if getattr(getattr(model, "cfg", None), "name", None) != "GASModel":
            raise ValueError("gas_te requires a GASModel with native Euclidean TDR geometry")
        dataset = GASDataset.from_replay(replay_buffer["train"])
        metadata = dataset.prepare(model, self.cfg.horizon, self.cfg.representation_batch_size, self.cfg.cache_dir)
        metadata = {**metadata, "te_threshold": self.cfg.te_threshold, "construction": "gas_c9e590f_v1"}
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        path = Path(self.cfg.cache_dir) / f"nodes-{key}.pt" if self.cfg.cache_dir else None
        if path is not None and path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["metadata"] != metadata:
                raise ValueError("GAS node cache identity mismatch")
            centers, diagnostics = payload["centers"], payload["diagnostics"]
        else:
            retained, scores, evaluated = temporal_efficiency(
                dataset.features, dataset.data["ends"], self.cfg.horizon, self.cfg.te_threshold, dataset.subgoal_indices
            )
            centers, assignments, representatives = td_aware_clustering(dataset.features, retained, self.cfg.horizon)
            diagnostics = {
                "retained_indices": retained,
                "cluster_assignments": assignments,
                "representative_indices": representatives,
                "temporal_efficiency": scores,
                "te_evaluated": evaluated,
                "num_candidates": len(dataset.features),
                "metadata": metadata,
            }
            if path is not None:
                temporary = path.with_suffix(".tmp")
                torch.save({"metadata": metadata, "centers": centers, "diagnostics": diagnostics}, temporary)
                temporary.replace(path)
        if len(centers) < 2:
            raise GASGraphInfeasibleError(
                f"GAS graph requires at least two centroids; found {len(centers)}. Check TDR training, horizon and TE threshold."
            )
        if not torch.isfinite(centers).all():
            raise ValueError("GAS centroids must be finite")
        diagnostics = {**diagnostics, "cache_dir": self.cfg.cache_dir}
        return GraphDiscretization(
            states=dataset.data["observations"][diagnostics["representative_indices"]],
            representations=centers.unsqueeze(0),
            gas_diagnostics=diagnostics,
        )

    def sample(self, replay_buffer, model=None):
        return self.discretize(replay_buffer, model).states


def gas_adjacency(distances, horizon):
    """Reference radius edges followed by nearest bridges from the first component."""
    distances = np.asarray(distances)
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1] or len(distances) < 2:
        raise ValueError("GAS graph needs a square distance matrix with at least two nodes")
    if not np.isfinite(distances).all() or (distances < 0).any() or not np.allclose(distances, distances.T):
        raise ValueError("GAS distances must be finite, non-negative and symmetric")
    adjacency = distances <= horizon
    np.fill_diagonal(adjacency, False)
    # Preserve the reference SCC/member iteration order, which breaks equal-distance
    # bridge ties. A different component traversal can choose different bridges.
    graph = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
    groups = [list(component) for component in nx.strongly_connected_components(graph)]
    bridges = []
    while len(groups) > 1:
        main = groups[0]
        other = [node for group in groups[1:] for node in group]
        i, j = np.unravel_index(distances[np.ix_(main, other)].argmin(), (len(main), len(other)))
        source, target = main[i], other[j]
        adjacency[source, target] = adjacency[target, source] = True
        bridges.append((source, target))
        for group in groups[1:]:
            if target in group:
                main.extend(group)
                groups.remove(group)
                break
    return adjacency, torch.tensor(bridges, dtype=torch.int64).reshape(-1, 2)


def graph_memory_preflight(num_nodes, max_bytes):
    # Dense geometry, float64 discounts/weights, solver work arrays, and boolean adjacency.
    estimate = int(num_nodes) ** 2 * 64
    if estimate > max_bytes:
        raise GASGraphInfeasibleError(
            f"GAS graph with {num_nodes} nodes needs about {estimate / 1024**3:.2f} GiB of dense working memory; "
            f"limit is {max_bytes / 1024**3:.2f} GiB. Refusing predictable OOM."
        )
    return estimate


@torch.no_grad()
def map_replay_to_centroids(features, centers, horizon, device="cpu", batch_size=2048):
    centers = centers.to(device)
    mapped = []
    for batch in features.split(batch_size):
        distance, index = torch.cdist(batch.to(device), centers).min(-1)
        mapped.append(torch.where(distance <= horizon / 2, index, -1).cpu())
    return torch.cat(mapped)


def replay_supported_adjacency(mapping, ends, radius_adjacency, config):
    """Count each directed pair once per episode, including only forward segments."""
    mapping, ends = np.asarray(mapping), np.asarray(ends)
    n = len(radius_adjacency)
    support = np.zeros((n, n), dtype=np.int32)
    start = 0
    for end in np.unique(ends):
        episode = mapping[start : end + 1]
        pairs = []
        for offset in range(1, min(config.support_steps + 1, len(episode))):
            source, target = episode[:-offset], episode[offset:]
            valid = (source >= 0) & (target >= 0) & (source != target)
            source, target = source[valid], target[valid]
            valid = radius_adjacency[source, target]
            pairs.append(source[valid] * n + target[valid])
        if pairs:
            unique = np.unique(np.concatenate(pairs))
            support.reshape(-1)[unique] += 1
        start = int(end) + 1
    adjacency = (support >= config.support_episodes) & radius_adjacency
    np.fill_diagonal(adjacency, False)
    occupancy = np.bincount(mapping[mapping >= 0], minlength=n)
    if not occupancy.sum():
        raise GASGraphInfeasibleError("Replay support graph has no states within H/2 of a centroid")
    graph = nx.from_numpy_array(adjacency, create_using=nx.DiGraph)
    components = [sorted(group) for group in nx.strongly_connected_components(graph)]
    selected = max(components, key=lambda group: (int(occupancy[group].sum()), -group[0]))
    fraction = float(occupancy[selected].sum() / occupancy.sum())
    if len(selected) < 2 or fraction < config.min_occupancy:
        raise GASGraphInfeasibleError(
            f"Replay-supported SCC retains {fraction:.3%} of mapped occupancy in {len(selected)} nodes; "
            f"requires at least {config.min_occupancy:.1%} and two nodes"
        )
    selected = torch.tensor(selected)
    return (
        adjacency[np.ix_(selected, selected)],
        selected,
        {
            "support_counts": torch.from_numpy(support[np.ix_(selected, selected)]),
            "mapped_occupancy_fraction": float((mapping >= 0).mean()),
            "scc_occupancy_fraction": fraction,
            "node_occupancy": torch.from_numpy(occupancy[selected]),
            "support_provenance": "offline_replay_only",
        },
    )


def build_gas_graph(discretization, config, *, dataset=None, model=None):
    directory = (discretization.gas_diagnostics or {}).get("cache_dir")
    with artifact_lock(directory, "graphs"):
        return _build_gas_graph(discretization, config, dataset=dataset, model=model)


def _build_gas_graph(discretization, config, *, dataset=None, model=None):
    if discretization.representations is None or discretization.gas_diagnostics is None:
        raise ValueError("gas_radius requires gas_te centroid discretization")
    centers = discretization.representations[0].cpu()
    graph_memory_preflight(len(centers), config.max_dense_bytes)
    diagnostics = discretization.gas_diagnostics
    metadata = {"nodes": diagnostics["metadata"], "graph": config.model_dump(mode="json"), "bridges": "networkx_3.2.1_scc"}
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    cache_dir = diagnostics.get("cache_dir")
    path = Path(cache_dir) / f"graph-{key}.pt" if cache_dir else None
    if path is not None and path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload["metadata"] != metadata:
            raise ValueError("GAS graph cache identity mismatch")
        selected = payload["selected_nodes"]
        return ReachabilityGraph(
            discretization.states[selected],
            -payload["distances"],
            discretization.representations[:, selected],
            payload["adjacency"].numpy(),
            payload["distances"].numpy(),
            {
                **diagnostics,
                **payload["diagnostics"],
                "bridge_edges": payload["bridges"],
                "bridge_distances": payload["bridge_distances"],
            },
        )
    distances = torch.empty(len(centers), len(centers))
    # Chunk both axes; no [num_nodes, num_nodes, latent_dim] temporary.
    batch = max(1, int(config.pair_batch_size**0.5))
    for i in range(0, len(centers), batch):
        for j in range(0, len(centers), batch):
            distances[i : i + batch, j : j + batch] = torch.cdist(
                centers[i : i + batch], centers[j : j + batch], compute_mode="donot_use_mm_for_euclid_dist"
            )
    adjacency, bridges = gas_adjacency(distances.numpy(), config.horizon)
    diagnostics = {**discretization.gas_diagnostics, "bridge_edges": bridges, "bridge_distances": distances[bridges[:, 0], bridges[:, 1]]}
    selected = torch.arange(len(centers))
    if config.adjacency_mode == "replay_supported":
        if dataset is None or dataset.features is None:
            raise ValueError("Replay-supported construction requires the frozen ordered GAS dataset")
        mapping = map_replay_to_centroids(dataset.features, centers, config.horizon, getattr(model, "device", "cpu"))
        radius = (distances.numpy() <= config.horizon) & ~np.eye(len(centers), dtype=bool)
        adjacency, selected, support_metrics = replay_supported_adjacency(mapping, dataset.data["ends"], radius, config)
        remap = torch.full((len(centers),), -1, dtype=torch.long)
        remap[selected] = torch.arange(len(selected))
        assignments = remap[diagnostics["cluster_assignments"]]
        keep_members = assignments >= 0
        diagnostics = {
            **diagnostics,
            **support_metrics,
            "retained_indices": diagnostics["retained_indices"][keep_members],
            "cluster_assignments": assignments[keep_members],
            "representative_indices": diagnostics["representative_indices"][selected],
            "original_node_indices": selected,
            "bridge_edges": torch.empty((0, 2), dtype=torch.long),
            "bridge_distances": torch.empty(0),
        }
        distances = distances[selected][:, selected]
        bridges = diagnostics["bridge_edges"]
    if path is not None:
        temporary = path.with_suffix(".tmp")
        torch.save(
            {
                "metadata": metadata,
                "distances": distances,
                "adjacency": torch.from_numpy(adjacency),
                "bridges": bridges,
                "bridge_distances": diagnostics["bridge_distances"],
                "selected_nodes": selected,
                "diagnostics": diagnostics,
            },
            temporary,
        )
        temporary.replace(path)
    return ReachabilityGraph(
        discretization.states[selected], -distances, discretization.representations[:, selected], adjacency, distances.numpy(), diagnostics
    )


def gas_graph_metrics(graph):
    diagnostics = graph.diagnostics
    lengths = diagnostics["bridge_distances"]
    return {
        "gas_te_retained_fraction": len(diagnostics["retained_indices"]) / diagnostics["num_candidates"],
        "gas_num_candidates": float(diagnostics["num_candidates"]),
        "gas_num_nodes": float(len(graph.nodes)),
        "gas_bridge_count": float(len(lengths)),
        "gas_bridge_distance_mean": float(lengths.mean()) if len(lengths) else 0.0,
        "gas_bridge_distance_max": float(lengths.max()) if len(lengths) else 0.0,
        "gas_strongly_connected": float(is_strongly_connected(graph.adjacency)),
        "gas_mapped_occupancy_fraction": diagnostics.get("mapped_occupancy_fraction", 1.0),
        "gas_scc_occupancy_fraction": diagnostics.get("scc_occupancy_fraction", 1.0),
    }
