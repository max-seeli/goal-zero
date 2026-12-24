# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from functools import partial

import gymnasium
import numpy as np
from ogbench.utils import make_env_and_datasets

from metamotivo.base import BaseConfig

from .utils.wrappers import PixelWrapper

CUBE_DOMAINS = ["cube-single-play-v0"]
PUZZLE_DOMAINS = ["puzzle-3x3-play-v0"]
SCENE_DOMAINS = ["scene-play-v0"]
ANT_DOMAINS = []
for size in ["medium", "large", "giant"]:
    for data_type in ["navigate", "stitch", "explore"]:
        ANT_DOMAINS += [f"antmaze-{size}-{data_type}-v0"]
HUMANOID_DOMAINS = ["humanoidmaze-large-stitch-v0"]
MAZE_DOMAINS = ANT_DOMAINS + HUMANOID_DOMAINS
ALL_DOMAINS = CUBE_DOMAINS + PUZZLE_DOMAINS + SCENE_DOMAINS + MAZE_DOMAINS
ALL_TASKS = {}
for d in ALL_DOMAINS:
    ALL_TASKS.update({d: [d[:-2] + f"singletask-task{i + 1}-" + d[-2:] for i in range(5)]})


def cube_reward_fn(qpos: np.ndarray, *, target_position: np.ndarray, threshold: float = 0.04) -> np.ndarray:
    num_cubes = target_position.shape[0]
    # find all cubes
    cube_positions = [qpos[..., 14:17], qpos[..., 21:24], qpos[..., 28:31], qpos[..., 35:38]][:num_cubes]
    # find distance to target for all cubes
    distances = [np.linalg.norm(cpos - tpos, axis=-1) for cpos, tpos in zip(cube_positions, target_position)]
    # check which cubes are close enough
    successes = sum([(d < threshold).astype(float) for d in distances])
    # the reward is the negative number of misplaced cubes
    return (successes - num_cubes).reshape(-1, 1)


def puzzle_reward_fn(qpos: np.ndarray, *, target_position: np.ndarray) -> np.ndarray:
    return (qpos[:, -len(target_position) :] == target_position).sum(-1, keepdims=True).astype(float) - len(target_position)


def scene_reward_fn(qpos: np.ndarray, *, target_position: np.ndarray, threshold: float = 0.04) -> np.ndarray:
    cube = (np.linalg.norm(qpos[..., 14:17] - target_position[:3], axis=-1) <= threshold).astype(float)
    button1 = (qpos[..., -2] == target_position[3]).astype(float)
    button2 = (qpos[..., -1] == target_position[4]).astype(float)
    drawer = (np.abs(qpos[..., -4] - target_position[5]) <= threshold).astype(float)
    window = (np.abs(qpos[..., -3] - target_position[6]) <= threshold).astype(float)
    return (cube + button1 + button2 + drawer + window - 5).reshape(-1, 1)


def maze_reward_fn(qpos: np.ndarray, *, target_position: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.linalg.norm(qpos[..., :2] - target_position, axis=-1).reshape(-1, 1) <= threshold) - 1.0


def create_ogbench_env(
    task,
    wrappers=None,
    seed=None,
    render_height: int = 64,
    render_width: int = 64,
    obs_type: str = "state",
):
    if obs_type == "pixels":
        task = "visual-" + task
    elif obs_type != "state":
        raise ValueError(f"Unsupported observation type {obs_type}")
    env_kwargs = {"height": render_height, "width": render_width}
    env = make_env_and_datasets(task, env_only=True, **env_kwargs)
    for wrapper in wrappers:
        env = wrapper(env)
    env.reset(seed=seed)  # this is used to pass the seed to the environment
    return env, {}


class OGBenchEnvConfig(BaseConfig):
    name: tp.Literal["ogbench"] = "ogbench"

    domain: tp.Literal[tuple(ALL_DOMAINS)]
    task: str

    seed: int = 0

    # observation type
    obs_type: tp.Literal["state", "pixels"] = "state"

    # vision based parameter
    render_height: int = 64
    render_width: int = 64
    frame_stack: int = 1

    def build(self) -> tp.Tuple[gymnasium.Env, tp.Any]:
        wrappers = []
        if self.obs_type == "pixels":
            wrappers.append(lambda env: PixelWrapper(env, self.frame_stack))
        return create_ogbench_env(
            task=self.task,
            seed=self.seed,
            wrappers=wrappers,
            render_height=self.render_height,
            render_width=self.render_width,
            obs_type=self.obs_type,
        )

    def get_relabel_fn(self, task):
        env = make_env_and_datasets(task, env_only=True)
        try:
            env.reset()  # Initializes the current goal for maze environments.
            if self.domain in CUBE_DOMAINS:
                return partial(cube_reward_fn, target_position=env.unwrapped.cur_task_info["goal_xyzs"].copy())
            if self.domain in PUZZLE_DOMAINS:
                return partial(puzzle_reward_fn, target_position=env.unwrapped.cur_task_info["goal_button_states"].copy())
            if self.domain in SCENE_DOMAINS:
                return partial(
                    scene_reward_fn,
                    target_position=np.concatenate([np.array([v]).ravel() for v in env.unwrapped.cur_task_info["goal"].values()]),
                )
            if self.domain in MAZE_DOMAINS:
                return partial(maze_reward_fn, target_position=env.unwrapped.get_oracle_rep().copy())
            raise NotImplementedError("Unknown relabeling function for domain: ", self.domain)
        finally:
            env.close()

    def reward_labels(self, task, examples):
        from metamotivo.envs.manipulation_custom import MANIPULATION_TASK_TYPES
        from metamotivo.envs.manipulation_custom import raw_task_rewards as manipulation_rewards
        from metamotivo.envs.maze_custom import MAZE_TASK_TYPES, raw_task_rewards

        if isinstance(task, MAZE_TASK_TYPES):
            return raw_task_rewards(task, examples.observations)
        if isinstance(task, MANIPULATION_TASK_TYPES):
            return manipulation_rewards(task, examples.observations)
        return self.get_relabel_fn(task)(examples.physics.numpy())

    def evaluation_task(self, task):
        from metamotivo.envs.manipulation_custom import (
            MANIPULATION_TASK_TYPES,
            ManipulationRewardTaskWrapper,
            SequenceTaskConfig,
        )
        from metamotivo.envs.maze_custom import MAZE_TASK_TYPES, MazeRewardTaskWrapper

        if isinstance(task, MAZE_TASK_TYPES):
            env = self.build()[0]
            return MazeRewardTaskWrapper(env, task)
        if isinstance(task, MANIPULATION_TASK_TYPES):
            config = self.model_copy(update={"task": "scene-play-singletask-task5-v0"}) if isinstance(task, SequenceTaskConfig) else self
            env = config.build()[0]
            return ManipulationRewardTaskWrapper(env, task)
        return self.model_copy(update={"task": task}).build()[0]

    def task_id(self, task):
        from metamotivo.envs.manipulation_custom import MANIPULATION_TASK_TYPES
        from metamotivo.envs.maze_custom import MAZE_TASK_TYPES

        return task.task_id if isinstance(task, MAZE_TASK_TYPES + MANIPULATION_TASK_TYPES) else task

    def validate_evaluation_tasks(self, tasks):
        from metamotivo.envs.manipulation_custom import MANIPULATION_TASK_TYPES
        from metamotivo.envs.maze_custom import MAZE_TASK_TYPES, maze_size_from_domain

        task_ids = [self.task_id(task) for task in tasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("Evaluation task IDs must be unique")
        custom = [task for task in tasks if isinstance(task, MAZE_TASK_TYPES)]
        if custom:
            size = maze_size_from_domain(self.domain)
            if self.obs_type != "state" or any(task.maze_size != size for task in custom):
                raise ValueError(f"Custom maze tasks must match the {size} state environment")
        manipulation = [task for task in tasks if isinstance(task, MANIPULATION_TASK_TYPES)]
        if manipulation and (self.obs_type != "state" or self.domain != "scene-play-v0"):
            raise ValueError("Custom manipulation tasks must match the Scene environment and require state observations")

    def goal_observation(self, goal):
        goal = np.asarray(goal)
        if self.obs_type == "pixels":
            if goal.ndim != 3:
                raise ValueError(f"Expected a three-dimensional pixel goal, got shape {goal.shape}")
            if goal.shape[-1] in (1, 3, 4):
                goal = np.moveaxis(goal, -1, 0)
            expected_channels = 3 * self.frame_stack
            if goal.shape[0] == 3 and self.frame_stack > 1:
                goal = np.concatenate([goal] * self.frame_stack, axis=0)
            if goal.shape[0] != expected_channels:
                raise ValueError(f"Expected {expected_channels} goal channels, got shape {goal.shape}")
        return np.ascontiguousarray(goal, dtype=np.float32)
