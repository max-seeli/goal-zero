"""GAS's released goal-directed shortest-path controller.

Port of qortmdgh4141/GAS K_utils/keygraph_utils.py and O_utils/evaluation.py (see THIRD_PARTY_NOTICES.md).
The existing GAS graph construction supplies the temporal centroids and bridges.
"""

import networkx as nx
import numpy as np


class GASGoalController:
    def __init__(self, graph, horizon, final_goal_threshold=2):
        self.centers = graph.representations[0].cpu().numpy()
        self.horizon = horizon
        self.final_goal_threshold = final_goal_threshold
        self.graph = nx.from_numpy_array(graph.adjacency, create_using=nx.DiGraph)
        for source, target in self.graph.edges:
            self.graph[source][target]["weight"] = float(graph.edge_distances[source, target])

    def reset(self, source, goal):
        self.goal = np.asarray(goal)
        self.nodes = np.vstack([self.centers, self.goal])
        target = len(self.centers)
        graph = self.graph.copy()
        graph.add_node(target)
        distances = np.linalg.norm(self.centers - self.goal, axis=1)
        threshold = max(self.horizon, float(distances.min()) * 1.2)
        for index in np.flatnonzero(distances < threshold):
            graph.add_edge(int(index), target, weight=float(distances[index]))
            graph.add_edge(target, int(index), weight=float(distances[index]))
        lengths, paths = nx.single_source_dijkstra(graph, target, weight="weight")
        # Retain NetworkX traversal order for the reference's exact tie breaking.
        self.keys = np.array([key for key in paths if key != target])
        self.paths = {key: path[::-1] for key, path in paths.items() if key != target}
        self.lengths = np.array([lengths[key] for key in self.keys])
        self.final_goal_on = False
        self.path = self.shortest_path(source, force_closest=True)

    def shortest_path(self, source, *, force_closest=False):
        distances = np.linalg.norm(self.nodes[self.keys] - source, axis=1)
        valid = np.flatnonzero(distances <= self.horizon)
        if not len(valid):
            if not force_closest:
                return None
            valid = np.array([distances.argmin()])
        best = valid[np.argmin(distances[valid] + self.lengths[valid])]
        return self.nodes[self.paths[self.keys[best]]]

    def plan(self, source):
        if self.final_goal_on:
            return self.goal
        updated = self.shortest_path(source)
        if updated is not None:
            self.path = updated
        valid = np.flatnonzero(np.linalg.norm(self.path - source, axis=1) <= self.horizon)
        waypoint = valid[-1] if len(valid) else 0
        if len(self.path) <= self.final_goal_threshold:
            self.final_goal_on = True
            return self.goal
        return self.path[waypoint]
