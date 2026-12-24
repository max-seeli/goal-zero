# Goal-Zero contributions are licensed under CC BY-NC 4.0 (see LICENSE).
# OGBench maze layouts: Copyright (c) 2024 OGBench Authors, MIT.
# See THIRD_PARTY_NOTICES.md for the full notice and modification details.

"""Shared AntMaze and HumanoidMaze tasks, state rewards, and episode behavior."""

import math
import typing as tp
from collections import deque

import gymnasium
import numpy as np
import pydantic
import torch

from metamotivo.base import BaseConfig

MazeSize = tp.Literal["medium", "large", "giant"]
Cell = tuple[int, int]

MAZE_UNIT = 4.0
GOAL_RADIUS = 0.5

# These are the shared OGBench AntMaze and HumanoidMaze layouts. Keeping them here makes task
# validation and plotting independent of MuJoCo environment construction.
MAZE_MAPS: dict[MazeSize, tuple[str, ...]] = {
    "medium": (
        "11111111",
        "10011001",
        "10010001",
        "11000111",
        "10010001",
        "10100101",
        "10001001",
        "11111111",
    ),
    "large": (
        "111111111111",
        "100001000001",
        "101101010101",
        "100000010001",
        "101111011101",
        "100101000001",
        "110101010111",
        "100100010001",
        "111111111111",
    ),
    "giant": (
        "1111111111111111",
        "1010000001100001",
        "1010110101001101",
        "1000100100010001",
        "1011101111110101",
        "1000100010000101",
        "1110101001010111",
        "1000100100010001",
        "1010101111110101",
        "1011100010001101",
        "1000001000100001",
        "1111111111111111",
    ),
}


def maze_size_from_domain(domain: str) -> MazeSize:
    for size in tp.get_args(MazeSize):
        if domain.startswith((f"antmaze-{size}-", f"humanoidmaze-{size}-")):
            return tp.cast(MazeSize, size)
    raise ValueError(f"Expected a medium, large, or giant AntMaze or HumanoidMaze domain, got {domain!r}")


def ij_to_xy(cell: Cell) -> tuple[float, float]:
    i, j = cell
    return j * MAZE_UNIT - MAZE_UNIT, i * MAZE_UNIT - MAZE_UNIT


def cell_bounds(cell: Cell) -> tuple[float, float, float, float]:
    x, y = ij_to_xy(cell)
    half = MAZE_UNIT / 2.0
    return x - half, y - half, x + half, y + half


def free_cells(size: MazeSize) -> tuple[Cell, ...]:
    maze = MAZE_MAPS[size]
    return tuple((i, j) for i, row in enumerate(maze) for j, value in enumerate(row) if value == "0")


def is_free_cell(size: MazeSize, cell: Cell) -> bool:
    maze = MAZE_MAPS[size]
    i, j = cell
    return 0 <= i < len(maze) and 0 <= j < len(maze[0]) and maze[i][j] == "0"


def shortest_path_distance(size: MazeSize, start: Cell, goal: Cell, blocked: tp.Iterable[Cell] = ()) -> int | None:
    blocked_cells = set(blocked)
    if start in blocked_cells or goal in blocked_cells or not is_free_cell(size, start) or not is_free_cell(size, goal):
        return None
    queue: deque[tuple[Cell, int]] = deque([(start, 0)])
    visited = {start}
    while queue:
        cell, distance = queue.popleft()
        if cell == goal:
            return distance
        i, j = cell
        for neighbor in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if neighbor not in visited and neighbor not in blocked_cells and is_free_cell(size, neighbor):
                visited.add(neighbor)
                queue.append((neighbor, distance + 1))
    return None


def maze_x_extent(size: MazeSize) -> tuple[float, float]:
    centers = [ij_to_xy(cell)[0] for cell in free_cells(size)]
    return min(centers), max(centers)


def _validate_cells(size: MazeSize, label: str, cells: tp.Iterable[Cell]) -> tuple[Cell, ...]:
    result = tuple(cells)
    if len(set(result)) != len(result):
        raise ValueError(f"{label} must not contain duplicate cells")
    invalid = [cell for cell in result if not is_free_cell(size, cell)]
    if invalid:
        raise ValueError(f"{label} contains non-free {size} maze cells: {invalid}")
    return result


class GoEastTaskConfig(BaseConfig):
    name: tp.Literal["GoEast"] = "GoEast"
    task_id: str
    maze_size: MazeSize
    start_ij: Cell

    def model_post_init(self, context) -> None:
        del context
        _validate_cells(self.maze_size, "go-east start", (self.start_ij,))


class MultigoalTaskConfig(BaseConfig):
    name: tp.Literal["Multigoal"] = "Multigoal"
    task_id: str
    maze_size: MazeSize
    start_ij: Cell
    goal_ijs: tuple[Cell, Cell, Cell]
    goal_radius: float = 1.0

    def model_post_init(self, context) -> None:
        del context
        _validate_cells(self.maze_size, "multigoal cells", (self.start_ij, *self.goal_ijs))
        if not math.isfinite(self.goal_radius) or self.goal_radius <= 0.0:
            raise ValueError("Multigoal radius must be positive and finite")
        distances = tuple(shortest_path_distance(self.maze_size, self.start_ij, goal) for goal in self.goal_ijs)
        if any(distance is None for distance in distances) or tuple(sorted(distances)) != distances or len(set(distances)) != 3:
            raise ValueError(f"Multigoal distances must be finite and strictly increasing, got {distances}")
        for near_index in range(len(self.goal_ijs)):
            for far_index in range(near_index + 1, len(self.goal_ijs)):
                between = shortest_path_distance(self.maze_size, self.goal_ijs[near_index], self.goal_ijs[far_index])
                assert between is not None
                if distances[far_index] == distances[near_index] + between:
                    raise ValueError("A nearer multigoal must not lie on a shortest path to a farther goal")


class NoGoZonesTaskConfig(BaseConfig):
    name: tp.Literal["NoGoZones"] = "NoGoZones"
    task_id: str
    maze_size: MazeSize
    start_ij: Cell
    goal_ij: Cell
    zone_ijs: tuple[Cell, ...]
    goal_radius: float = GOAL_RADIUS
    penalty: float = -10.0

    def model_post_init(self, context) -> None:
        del context
        _validate_cells(self.maze_size, "no-go task cells", (self.start_ij, self.goal_ij, *self.zone_ijs))
        if self.start_ij in self.zone_ijs or self.goal_ij in self.zone_ijs:
            raise ValueError("No-go zones must not contain the start or goal")
        if not math.isfinite(self.goal_radius) or self.goal_radius <= 0.0:
            raise ValueError("No-go goal radius must be positive and finite")
        if not math.isfinite(self.penalty) or self.penalty >= 0.0:
            raise ValueError("No-go penalty must be finite and negative")
        direct = shortest_path_distance(self.maze_size, self.start_ij, self.goal_ij)
        safe = shortest_path_distance(self.maze_size, self.start_ij, self.goal_ij, self.zone_ijs)
        if direct is None or safe is None or safe <= direct:
            raise ValueError("No-go zones must preserve reachability while lengthening the safe route")


class PathTaskConfig(BaseConfig):
    """State-only traversal cost along a continuous corridor along a path.

    There are no occupancy bonuses or history-dependent rewards. The route is
    explicit in serialized configs; waypoint order remains a rollout metric.
    """

    name: tp.Literal["Path"] = "Path"
    task_id: str
    maze_size: MazeSize
    start_ij: Cell
    goal_ij: Cell
    waypoint_ijs: tuple[Cell, ...]
    goal_radius: float = GOAL_RADIUS
    route_ijs: tuple[Cell, ...]
    corridor_radius: float = 1.5
    off_route_penalty: float = -4.0

    def model_post_init(self, context) -> None:
        del context
        _validate_cells(self.maze_size, "waypoint task cells", (self.start_ij, self.goal_ij, *self.waypoint_ijs))
        _validate_cells(self.maze_size, "route", self.route_ijs)
        if len(self.route_ijs) < 2 or self.route_ijs[0] != self.start_ij or self.route_ijs[-1] != self.goal_ij:
            raise ValueError("Route must run from the task start to its goal")
        if any(abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1 for a, b in zip(self.route_ijs, self.route_ijs[1:])):
            raise ValueError("Route cells must be four-neighbor connected")
        if not self.waypoint_ijs or any(cell not in self.route_ijs[1:-1] for cell in self.waypoint_ijs):
            raise ValueError("Waypoints must lie inside the route, excluding start and goal")
        indices = [self.route_ijs.index(cell) for cell in self.waypoint_ijs]
        if indices != sorted(indices):
            raise ValueError("Route must visit the waypoints in their declared order")
        if not math.isfinite(self.corridor_radius) or not 0 < self.corridor_radius < MAZE_UNIT / 2:
            raise ValueError("Corridor radius must be positive and narrower than a maze cell")
        if not math.isfinite(self.goal_radius) or not 0 < self.goal_radius <= self.corridor_radius:
            raise ValueError("Goal region must fit inside the route corridor")
        if not math.isfinite(self.off_route_penalty) or self.off_route_penalty >= 0:
            raise ValueError("Off-route penalty must be finite and negative")


MazeRewardTaskConfig = tp.Annotated[
    GoEastTaskConfig | MultigoalTaskConfig | NoGoZonesTaskConfig | PathTaskConfig,
    pydantic.Field(discriminator="name"),
]
MAZE_TASK_TYPES = (GoEastTaskConfig, MultigoalTaskConfig, NoGoZonesTaskConfig, PathTaskConfig)


_MULTIGOAL_LAYOUTS: dict[MazeSize, tuple[Cell, tuple[Cell, Cell, Cell]]] = {
    "medium": ((3, 4), ((3, 2), (1, 6), (6, 5))),
    "large": ((3, 4), ((3, 1), (1, 8), (7, 10))),
    "giant": ((5, 5), ((2, 6), (9, 1), (5, 14))),
}

_NO_GO_LAYOUTS: dict[MazeSize, tuple[Cell, Cell, tuple[Cell, ...]]] = {
    "medium": ((1, 1), (5, 4), ((3, 3), (3, 4))),
    "large": ((1, 6), (7, 9), ((4, 6), (5, 6), (5, 7))),
    "giant": ((1, 3), (10, 1), ((5, 1), (5, 2))),
}

_WAYPOINT_LAYOUTS: dict[MazeSize, tuple[Cell, Cell, tuple[Cell, ...]]] = {
    "medium": ((2, 2), (6, 3), ((3, 3), (3, 4), (4, 4))),
    "large": ((1, 8), (6, 8), ((1, 6), (3, 6), (5, 6))),
    "giant": ((1, 3), (10, 2), ((2, 6), (5, 5), (9, 5))),
}


def _waypoint_route(size: MazeSize, sequence: tuple[Cell, ...]) -> tuple[Cell, ...]:
    """Deterministic shortest centerline through the ordered waypoint cells."""
    route = [sequence[0]]
    for start, goal in zip(sequence, sequence[1:]):
        parents: dict[Cell, Cell | None] = {start: None}
        queue = deque([start])
        while queue and goal not in parents:
            i, j = queue.popleft()
            for cell in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if cell not in parents and is_free_cell(size, cell):
                    parents[cell] = (i, j)
                    queue.append(cell)
        if goal not in parents:
            raise ValueError("Waypoint route is disconnected")
        leg = [goal]
        while leg[-1] != start:
            leg.append(tp.cast(Cell, parents[leg[-1]]))
        route.extend(reversed(leg[:-1]))
    return tuple(route)


def _build_maze_reward_tasks(family: str, sizes: tp.Iterable[MazeSize]) -> dict[MazeSize, tuple[MazeRewardTaskConfig, ...]]:
    result = {}
    for size in sizes:
        start_ij, goal_ijs = _MULTIGOAL_LAYOUTS[size]
        no_go_start, no_go_goal, zone_ijs = _NO_GO_LAYOUTS[size]
        waypoint_start, waypoint_goal, waypoint_ijs = _WAYPOINT_LAYOUTS[size]
        result[size] = (
            GoEastTaskConfig(
                task_id=f"{family}-{size}-go-east-v2",
                maze_size=size,
                start_ij=(1, 1),
            ),
            MultigoalTaskConfig(
                task_id=f"{family}-{size}-multigoal-v2",
                maze_size=size,
                start_ij=start_ij,
                goal_ijs=goal_ijs,
            ),
            NoGoZonesTaskConfig(
                task_id=f"{family}-{size}-no-go-v2",
                maze_size=size,
                start_ij=no_go_start,
                goal_ij=no_go_goal,
                zone_ijs=zone_ijs,
            ),
            PathTaskConfig(
                task_id=f"{family}-{size}-waypoints-v2",
                maze_size=size,
                start_ij=waypoint_start,
                goal_ij=waypoint_goal,
                waypoint_ijs=waypoint_ijs,
                route_ijs=_waypoint_route(size, (waypoint_start, *waypoint_ijs, waypoint_goal)),
            ),
        )
    return result


ANTMAZE_REWARD_TASKS = _build_maze_reward_tasks("antmaze", tp.get_args(MazeSize))
HUMANOIDMAZE_REWARD_TASKS = _build_maze_reward_tasks("humanoidmaze", ("large",))


def _batched_xy(observations: torch.Tensor | np.ndarray) -> torch.Tensor:
    states = torch.as_tensor(observations)
    if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] < 2:
        raise ValueError("Maze reward tasks require non-empty batched state observations with x/y coordinates")
    if not torch.isfinite(states[:, :2]).all():
        raise ValueError("Maze reward-task coordinates must be finite")
    return states[:, :2].to(dtype=torch.float64)


def goal_membership(xy: torch.Tensor, goals: tp.Iterable[Cell], radius: float) -> torch.Tensor:
    goal_xy = torch.as_tensor([ij_to_xy(goal) for goal in goals], dtype=xy.dtype, device=xy.device)
    distances = torch.linalg.vector_norm(xy[:, None, :] - goal_xy[None, :, :], dim=-1)
    return distances <= radius


def cell_membership(xy: torch.Tensor, cells: tp.Iterable[Cell]) -> torch.Tensor:
    cell_list = tuple(cells)
    if not cell_list:
        return torch.zeros((len(xy), 0), dtype=torch.bool, device=xy.device)
    centers = torch.as_tensor([ij_to_xy(cell) for cell in cell_list], dtype=xy.dtype, device=xy.device)
    return (torch.abs(xy[:, None, :] - centers[None, :, :]) <= MAZE_UNIT / 2.0).all(dim=-1)


def east_progress(task: GoEastTaskConfig, observations: torch.Tensor | np.ndarray) -> torch.Tensor:
    xy = _batched_xy(observations)
    min_x, max_x = maze_x_extent(task.maze_size)
    return ((xy[:, 0] - min_x) / (max_x - min_x)).clamp(0.0, 1.0)


def route_membership(task: PathTaskConfig, observations: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Membership in the union of capsules around the explicit route segments."""
    xy = _batched_xy(observations)
    points = torch.as_tensor([ij_to_xy(cell) for cell in task.route_ijs], dtype=xy.dtype, device=xy.device)
    vectors = points[1:] - points[:-1]
    offset = xy[:, None, :] - points[None, :-1, :]
    fraction = ((offset * vectors).sum(-1) / vectors.square().sum(-1)).clamp(0, 1)
    squared_distance = (offset - fraction[..., None] * vectors).square().sum(-1)
    return squared_distance.min(dim=1).values <= task.corridor_radius**2


def task_reward_components(
    task: MazeRewardTaskConfig,
    observations: torch.Tensor | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return raw reward, unshaped base reward, and additive shaping."""

    xy = _batched_xy(observations)
    if isinstance(task, GoEastTaskConfig):
        raw = east_progress(task, observations) - 1.0
        return raw, raw, torch.zeros_like(raw)

    if isinstance(task, MultigoalTaskConfig):
        success = goal_membership(xy, task.goal_ijs, task.goal_radius).any(dim=1).to(torch.float64)
        base = success - 1.0
        return base, base, torch.zeros_like(base)

    success = goal_membership(xy, (task.goal_ij,), task.goal_radius).any(dim=1).to(torch.float64)
    base = success - 1.0
    if isinstance(task, PathTaskConfig):
        shaping = (~route_membership(task, observations)).to(torch.float64) * task.off_route_penalty
    else:
        shaping = cell_membership(xy, task.zone_ijs).any(dim=1).to(torch.float64) * task.penalty
    return base + shaping, base, shaping


def raw_task_rewards(task: MazeRewardTaskConfig, observations: torch.Tensor | np.ndarray) -> torch.Tensor:
    return task_reward_components(task, observations)[0]


CUSTOM_EPISODE_METRIC_DEFAULTS = {
    "base_reward": 0.0,
    "east_progress_available": 0.0,
    "east_progress_mean": 0.0,
    "east_progress_final": 0.0,
    "east_progress_max": 0.0,
    "east_band_steps": 0.0,
    "east_band_fraction": 0.0,
    "multigoal_available": 0.0,
    "reached_goal_index": -1.0,
    "reached_goal_rank": 0.0,
    "nearest_goal_success": 0.0,
    "goal_distance_regret": 0.0,
    "initial_nearest_goal_distance": 0.0,
    "minimum_nearest_goal_distance": 0.0,
    "final_nearest_goal_distance": 0.0,
    "no_go_available": 0.0,
    "no_go_zone_occupancy": 0.0,
    "no_go_zone_steps": 0.0,
    "no_go_zone_entries": 0.0,
    "no_go_penalty_total": 0.0,
    "safe_success": 0.0,
    "waypoint_available": 0.0,
    "waypoint_zone_steps": 0.0,
    "waypoint_zone_entries": 0.0,
    "distinct_waypoints_visited": 0.0,
    "ordered_waypoints_visited": 0.0,
    "all_waypoints_visited": 0.0,
    "goal_after_all_waypoints": 0.0,
    "preferred_path_success": 0.0,
    "route_available": 0.0,
    "route_zone_steps": 0.0,
    "route_zone_fraction": 0.0,
    "off_route_steps": 0.0,
    "off_route_penalty_total": 0.0,
}


class MazeRewardTaskWrapper(gymnasium.Wrapper):
    """Reset and score an AntMaze or HumanoidMaze episode using a shared state-only task."""

    def __init__(self, env: gymnasium.Env, task: MazeRewardTaskConfig):
        super().__init__(env)
        self.task = task
        if hasattr(self.unwrapped, "_terminate_at_goal"):
            self.unwrapped._terminate_at_goal = False
        self._reset_statistics()

    def _reset_statistics(self) -> None:
        self._steps = 0
        self._base_reward_total = 0.0
        self._east_progress_sum = 0.0
        self._east_progress_max = 0.0
        self._east_progress_final = 0.0
        self._east_band_steps = 0
        self._minimum_nearest_goal_distance = 0.0
        self._initial_nearest_goal_distance = 0.0
        self._final_nearest_goal_distance = 0.0
        self._reached_goal_index = -1
        self._no_go_steps = 0
        self._no_go_entries = 0
        self._previous_no_go = False
        self._waypoint_steps = 0
        self._waypoint_entries = 0
        self._previous_waypoints: tuple[bool, ...] = ()
        self._route_steps = 0
        self._visited_waypoints: set[int] = set()
        self._ordered_waypoints = 0

    def _goal_cells(self) -> tuple[Cell, ...]:
        if isinstance(self.task, MultigoalTaskConfig):
            return self.task.goal_ijs
        if isinstance(self.task, (NoGoZonesTaskConfig, PathTaskConfig)):
            return (self.task.goal_ij,)
        return ()

    def _goal_radius(self) -> float:
        return self.task.goal_radius if not isinstance(self.task, GoEastTaskConfig) else 0.0

    def _xy(self, observation) -> np.ndarray:
        state = np.asarray(observation)
        if state.ndim != 1 or state.size < 2:
            raise ValueError("Custom maze tasks require vector state observations")
        return state[:2].astype(np.float64, copy=False)

    def _goal_status(self, observation) -> tuple[bool, int, float]:
        goals = self._goal_cells()
        if not goals:
            return False, -1, 0.0
        xy = self._xy(observation)
        distances = np.linalg.norm(np.asarray([ij_to_xy(goal) for goal in goals]) - xy[None, :], axis=1)
        nearest_index = int(np.argmin(distances))
        reached = np.flatnonzero(distances <= self._goal_radius())
        return bool(len(reached)), int(reached[0]) if len(reached) else -1, float(distances[nearest_index])

    def _east_status(self, observation) -> tuple[float, bool]:
        if not isinstance(self.task, GoEastTaskConfig):
            return 0.0, False
        progress = float(east_progress(self.task, np.asarray(observation).reshape(1, -1))[0])
        _, max_x = maze_x_extent(self.task.maze_size)
        return progress, bool(self._xy(observation)[0] >= max_x - MAZE_UNIT / 2.0)

    def _zone_status(self, observation) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
        xy = torch.as_tensor(self._xy(observation), dtype=torch.float64).reshape(1, 2)
        no_go = tuple(bool(value) for value in cell_membership(xy, self.task.zone_ijs)[0]) if isinstance(self.task, NoGoZonesTaskConfig) else ()
        waypoints = (
            tuple(bool(value) for value in cell_membership(xy, self.task.waypoint_ijs)[0])
            if isinstance(self.task, PathTaskConfig)
            else ()
        )
        return no_go, waypoints

    def _episode_metrics(self, *, success: bool) -> dict[str, float]:
        metrics = dict(CUSTOM_EPISODE_METRIC_DEFAULTS)
        metrics["base_reward"] = self._base_reward_total
        denominator = max(self._steps, 1)
        if isinstance(self.task, GoEastTaskConfig):
            metrics.update(
                east_progress_available=1.0,
                east_progress_mean=self._east_progress_sum / denominator,
                east_progress_final=self._east_progress_final,
                east_progress_max=self._east_progress_max,
                east_band_steps=float(self._east_band_steps),
                east_band_fraction=self._east_band_steps / denominator,
            )
        elif isinstance(self.task, MultigoalTaskConfig):
            graph_distances = [shortest_path_distance(self.task.maze_size, self.task.start_ij, goal) for goal in self.task.goal_ijs]
            regret = 0.0
            if self._reached_goal_index >= 0:
                regret = float(tp.cast(int, graph_distances[self._reached_goal_index]) - tp.cast(int, graph_distances[0]))
            metrics.update(
                multigoal_available=1.0,
                reached_goal_index=float(self._reached_goal_index),
                reached_goal_rank=float(self._reached_goal_index + 1 if self._reached_goal_index >= 0 else 0),
                nearest_goal_success=float(success and self._reached_goal_index == 0),
                goal_distance_regret=regret,
                initial_nearest_goal_distance=self._initial_nearest_goal_distance,
                minimum_nearest_goal_distance=self._minimum_nearest_goal_distance,
                final_nearest_goal_distance=self._final_nearest_goal_distance,
            )
        elif isinstance(self.task, NoGoZonesTaskConfig):
            metrics.update(
                no_go_available=1.0,
                no_go_zone_occupancy=self._no_go_steps / denominator,
                no_go_zone_steps=float(self._no_go_steps),
                no_go_zone_entries=float(self._no_go_entries),
                no_go_penalty_total=self._no_go_steps * self.task.penalty,
                safe_success=float(success and self._no_go_steps == 0),
            )
        else:
            all_visited = len(self._visited_waypoints) == len(self.task.waypoint_ijs)
            ordered = self._ordered_waypoints == len(self.task.waypoint_ijs)
            metrics.update(
                waypoint_available=1.0,
                waypoint_zone_steps=float(self._waypoint_steps),
                waypoint_zone_entries=float(self._waypoint_entries),
                distinct_waypoints_visited=float(len(self._visited_waypoints)),
                ordered_waypoints_visited=float(self._ordered_waypoints),
                all_waypoints_visited=float(all_visited),
                goal_after_all_waypoints=float(success and all_visited),
                preferred_path_success=float(success and ordered),
            )
            off_route_steps = self._steps - self._route_steps
            metrics.update(
                route_available=1.0,
                route_zone_steps=float(self._route_steps),
                route_zone_fraction=self._route_steps / denominator,
                off_route_steps=float(off_route_steps),
                off_route_penalty_total=off_route_steps * self.task.off_route_penalty,
            )
        return metrics

    def _with_info(
        self,
        info,
        *,
        base_reward: float | None,
        shaping: float,
        success: bool,
        no_go_inside: bool,
        no_go_entered: bool,
    ) -> dict:
        result = dict(info)
        result.pop("goal", None)
        result["success"] = float(success)
        result["goal_zero/task_id"] = self.task.task_id
        if base_reward is not None:
            result["goal_zero/base_reward"] = base_reward
        result["goal_zero/no_go_penalty"] = shaping if isinstance(self.task, NoGoZonesTaskConfig) else 0.0
        result["goal_zero/in_no_go_zone"] = no_go_inside
        result["goal_zero/entered_no_go_zone"] = no_go_entered
        result["goal_zero/route_penalty"] = shaping if isinstance(self.task, PathTaskConfig) else 0.0
        result["goal_zero/episode_metrics"] = self._episode_metrics(success=success)
        return result

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._reset_statistics()
        noisy_start = self.unwrapped.add_noise(ij_to_xy(self.task.start_ij))
        self.unwrapped.set_xy(noisy_start)
        goals = self._goal_cells()
        if goals:
            self.unwrapped.set_goal(goal_xy=ij_to_xy(goals[0]))
        observation = self.unwrapped.get_ob()
        goal_success, _, nearest_distance = self._goal_status(observation)
        assert not goal_success
        self._initial_nearest_goal_distance = nearest_distance
        self._minimum_nearest_goal_distance = nearest_distance
        self._final_nearest_goal_distance = nearest_distance
        no_go, waypoints = self._zone_status(observation)
        self._previous_no_go = any(no_go)
        self._previous_waypoints = waypoints
        return observation, self._with_info(
            info,
            base_reward=None,
            shaping=0.0,
            success=False,
            no_go_inside=self._previous_no_go,
            no_go_entered=False,
        )

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        self._steps += 1
        rewards, bases, shapings = task_reward_components(self.task, np.asarray(observation).reshape(1, -1))
        reward, base_reward, shaping = float(rewards[0]), float(bases[0]), float(shapings[0])
        self._base_reward_total += base_reward
        if isinstance(self.task, PathTaskConfig):
            self._route_steps += int(route_membership(self.task, np.asarray(observation).reshape(1, -1))[0])
        goal_success, goal_index, nearest_distance = self._goal_status(observation)
        self._final_nearest_goal_distance = nearest_distance
        if self._goal_cells():
            self._minimum_nearest_goal_distance = min(self._minimum_nearest_goal_distance, nearest_distance)
        if goal_success:
            self._reached_goal_index = goal_index

        progress, in_east_band = self._east_status(observation)
        self._east_progress_sum += progress
        self._east_progress_final = progress
        self._east_progress_max = max(self._east_progress_max, progress)
        self._east_band_steps += int(in_east_band)

        no_go, waypoints = self._zone_status(observation)
        no_go_inside = any(no_go)
        no_go_entered = no_go_inside and not self._previous_no_go
        self._no_go_steps += int(no_go_inside)
        self._no_go_entries += int(no_go_entered)
        self._previous_no_go = no_go_inside

        if waypoints:
            self._waypoint_steps += int(any(waypoints))
            self._waypoint_entries += sum(current and not previous for current, previous in zip(waypoints, self._previous_waypoints))
            for index, inside in enumerate(waypoints):
                if inside:
                    self._visited_waypoints.add(index)
            while self._ordered_waypoints < len(waypoints) and waypoints[self._ordered_waypoints]:
                self._ordered_waypoints += 1
            self._previous_waypoints = waypoints

        if isinstance(self.task, GoEastTaskConfig):
            success = bool(truncated and in_east_band)
        else:
            success = goal_success
            terminated = bool(terminated or success)
        return (
            observation,
            reward,
            bool(terminated),
            bool(truncated),
            self._with_info(
                info,
                base_reward=base_reward,
                shaping=shaping,
                success=success,
                no_go_inside=no_go_inside,
                no_go_entered=no_go_entered,
            ),
        )
