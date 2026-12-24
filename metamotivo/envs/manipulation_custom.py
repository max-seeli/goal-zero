"""Scene task definitions, state rewards, and environment behavior."""

import typing as tp

import gymnasium
import numpy as np
import pydantic
import torch

from metamotivo.base import BaseConfig

class CubeHighTaskConfig(BaseConfig):
    """Reward clip((cube centre z - 0.02) / 0.18, 0, 1), with z in metres."""

    name: tp.Literal["CubeHigh"] = "CubeHigh"
    task_id: str


class MaxDistTaskConfig(BaseConfig):
    """Positive, unclipped 3-D cube centre to gripper pinch distance in metres."""

    name: tp.Literal["MaxDist"] = "MaxDist"
    task_id: str


class SequenceTaskConfig(BaseConfig):
    """Native scene rearrangement with state-based ordering penalties."""

    name: tp.Literal["Sequence"] = "Sequence"
    task_id: str


ManipulationRewardTaskConfig = tp.Annotated[
    CubeHighTaskConfig | MaxDistTaskConfig | SequenceTaskConfig, pydantic.Field(discriminator="name")
]
MANIPULATION_TASK_TYPES = (CubeHighTaskConfig, MaxDistTaskConfig, SequenceTaskConfig)
MANIPULATION_REWARD_TASKS = (
    CubeHighTaskConfig(task_id="scene-cube-high-v1"),
    MaxDistTaskConfig(task_id="scene-cube-gripper-distance-v1"),
    SequenceTaskConfig(task_id="scene-rearrange-hard-window-first-v1"),
)


ORDER_VIOLATION_PENALTY = 10.0


def _scene_ordered_rewards(observations: torch.Tensor) -> torch.Tensor:
    """Add ordering penalties to the native count of unmet goal components.

    Scene state observations have 40 entries: cube xyz at 19:22, button
    one-hots at 28:30 and 32:34, drawer at 36 (scaled by 18), window at 38
    (scaled by 15). Position predicates use the native 4 cm tolerance.
    """
    if observations.shape[1] != 40:
        raise ValueError("Ordered scene rewards require 40-dimensional scene state observations")
    cube = observations[:, 19:22] / 10.0 + observations.new_tensor([0.425, 0.0, 0.0])
    drawer, window = observations[:, 36] / 18.0, observations[:, 38] / 15.0
    buttons = torch.stack([observations[:, 28:30].argmax(1), observations[:, 32:34].argmax(1)], dim=1)
    window_open = (window - 0.2).abs() <= 0.04
    drawer_closed = drawer.abs() <= 0.04
    cube_goal = observations.new_tensor([0.33, -0.356, 0.065986])
    cube_done = torch.linalg.vector_norm(cube - cube_goal, dim=1) <= 0.04
    components = torch.stack(
        [
            cube_done,
            buttons[:, 0] == 0,
            buttons[:, 1] == 0,
            drawer_closed,
            window_open,
        ],
        dim=1,
    ).sum(1)
    # Native SceneEnv._is_in_drawer bounds, using the drawer.xml handle transform.
    handle_y = -0.42 + np.cos(3.14) * (-0.18 + drawer)
    cube_in_drawer = (
        (cube[:, 0] >= 0.21)
        & (cube[:, 0] <= 0.45)
        & (cube[:, 1] >= handle_y - 0.27)
        & (cube[:, 1] <= handle_y - 0.07)
        & (cube[:, 2] >= 0.0)
        & (cube[:, 2] <= 0.15)
    )
    # Window open before the drawer leaves its closed tolerance or receives the cube.
    violations = (((drawer < -0.04) | cube_in_drawer) & ~window_open).long()
    return components.to(observations.dtype) - 5.0 - ORDER_VIOLATION_PENALTY * violations


def raw_task_rewards(task: ManipulationRewardTaskConfig, observations: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Score manipulation state observations, identically online and in replay.

    OGBench stores pinch xyz at 12:15 and cube xyz at 19:22, both as
    10 * (world_xyz - [0.425, 0, 0]).
    """
    observations = torch.as_tensor(observations, dtype=torch.float64)
    if observations.ndim != 2 or observations.shape[1] < 22:
        raise ValueError("Manipulation rewards require batched state observations with cube and pinch positions")
    if isinstance(task, SequenceTaskConfig):
        return _scene_ordered_rewards(observations)
    cube = observations[:, 19:22] / 10.0
    if isinstance(task, CubeHighTaskConfig):
        return ((cube[:, 2] - 0.02) / 0.18).clamp(0.0, 1.0)
    if isinstance(task, MaxDistTaskConfig):
        pinch = observations[:, 12:15] / 10.0
        return torch.linalg.vector_norm(cube - pinch, dim=1)
    raise TypeError(f"Unknown manipulation reward task: {type(task)}")


class ManipulationRewardTaskWrapper(gymnasium.Wrapper):
    """Use the native reset and time limit, replacing the goal reward.

    Tasks optimize episode return without binary success or early stopping.
    Native goal completion must not stop an episode or count as custom success.
    """

    def __init__(self, env: gymnasium.Env, task: ManipulationRewardTaskConfig):
        super().__init__(env)
        self.task = task
        self.unwrapped._terminate_at_goal = False

    def _with_info(self, info, base_reward=None):
        info = dict(info)
        info.update({"success": 0.0, "goal_zero/task_id": self.task.task_id})
        if base_reward is not None:
            info["goal_zero/base_reward"] = float(base_reward)
        return info

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        return observation, self._with_info(info)

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)
        reward = float(raw_task_rewards(self.task, np.asarray(observation)[None])[0])
        return observation, reward, terminated, truncated, self._with_info(info, base_reward)
