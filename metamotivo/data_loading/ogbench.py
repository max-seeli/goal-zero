# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

from metamotivo.base import BaseConfig
from metamotivo.buffers.episodes import EpisodeData
from metamotivo.buffers.parallel import ParallelBuffer
from metamotivo.buffers.transition import DictBuffer
from metamotivo.data_loading.base import load_trajectories, select_episode_files
from metamotivo.envs.ogbench import ALL_DOMAINS


class OGBenchDataConfig(BaseConfig):
    name: tp.Literal["ogbench"] = "ogbench"
    domain: tp.Literal[tuple(ALL_DOMAINS)]
    dataset_root: str
    # Use the complete extracted OGBench dataset by default.
    load_n_episodes: int | None = None
    obs_type: tp.Literal["state", "pixels"] = "state"
    buffer_type: tp.Literal["dict", "parallel"] = "dict"
    future: float = 0.99
    actor_future: float | None = None
    intermediate_future: float | None = None
    sample_uniform_future: bool = False
    sort_episodes: bool = False
    num_workers: int = 8  # for parallel buffer

    def model_post_init(self, context) -> None:
        del context
        if self.load_n_episodes is not None and self.load_n_episodes <= 0:
            raise ValueError("load_n_episodes must be positive or None")
        if self.intermediate_future is not None:
            if not 0.0 < self.future < 1.0:
                raise ValueError("intermediate_future requires future to be in (0, 1)")
            if not 0.0 < self.intermediate_future < 1.0:
                raise ValueError("intermediate_future must be in (0, 1)")

    def replay_path(self) -> Path:
        domain = ("visual-" if self.obs_type == "pixels" else "") + self.domain
        root = Path(self.dataset_root)
        path = root / domain / "buffer"
        nested_path = root / "ogbench" / domain / "buffer"
        return nested_path if not path.is_dir() and nested_path.is_dir() else path

    def episode_files(self) -> list[Path]:
        return select_episode_files(self.replay_path().glob("*.npz"), self)

    def build(self, buffer_device, batch_size, frame_stack) -> tp.Dict:
        path = self.replay_path()
        print(f"Loading data from: {path}")
        files = self.episode_files()

        buffer_type = self.buffer_type
        if self.obs_type == "pixels":
            print("Enforcing parallel buffer when learning from pixels.")
            buffer_type = "parallel"

        if buffer_type == "dict" and (self.sample_uniform_future or self.actor_future is not None or self.intermediate_future is not None):
            raise ValueError("Trajectory-aware future-goal sampling requires buffer_type='parallel'")
        if not files:
            raise FileNotFoundError(f"No .npz replay episodes found in {Path(path)}")

        match buffer_type:
            case "dict":
                data = EpisodeData(load_trajectories(files, self.obs_type), frame_stack)
                replay_buffer = {"train": DictBuffer(data.transitions(data.indices), device=buffer_device)}
                del data
            case "parallel":
                replay_buffer = {
                    "train": ParallelBuffer(
                        files,
                        load_trajectories,
                        batch_size=batch_size,
                        frame_stack=frame_stack,
                        obs_type=self.obs_type,
                        future=self.future,
                        actor_future=self.actor_future,
                        intermediate_future=self.intermediate_future,
                        sample_uniform_future=self.sample_uniform_future,
                        num_workers=self.num_workers,
                    )
                }
            case _:
                raise ValueError(f"Unsupported buffer type {self.buffer_type}")
        return replay_buffer
