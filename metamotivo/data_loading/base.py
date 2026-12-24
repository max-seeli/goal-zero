# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import numpy as np


def select_episode_files(files, config):
    """Deterministic replay selection shared by loading and cache identity construction."""
    files = list(files)
    if config.sort_episodes:
        files.sort()
    return files[: config.load_n_episodes]


def load_trajectories(
    episode_fns: tp.List[str],
    obs_type: tp.Literal["state", "pixels"] = "state",
):
    lengths = []
    for path in episode_fns:
        with np.load(path) as episode:
            lengths.append(len(episode["observation"]))
    data = np.load(str(episode_fns[0]))
    n = sum(lengths)
    match obs_type:
        case "state":
            obs_storage = np.zeros((n, data["observation"].shape[1]), dtype=np.float32)
        case "pixels":
            obs_storage = np.zeros((n, *data["pixels"].shape[1:]), dtype=data["pixels"].dtype)
        case _:
            raise ValueError(f"Unknown observation type {obs_type}")
    storage = {
        "observation": obs_storage,
        "action": np.zeros((n, data["action"].shape[1]), dtype=np.float32),
        "physics": np.zeros((n, data["physics"].shape[1]), dtype=data["physics"].dtype),
        "truncated": np.zeros((n, 1), dtype=bool),
        "terminated": np.zeros((n, 1), dtype=bool),
    }
    data.close()

    idx = 0
    for f, n in zip(episode_fns, lengths):
        data = np.load(str(f))
        match obs_type:
            case "state":
                storage["observation"][idx : idx + n] = data["observation"].astype(np.float32)
            case "pixels":
                storage["observation"][idx : idx + n] = data["pixels"]
            case _:
                raise ValueError(f"Unknown observation type {obs_type}")
        act = np.concatenate([data["action"][1:].astype(np.float32), np.zeros((1, data["action"].shape[1]), dtype=np.float32)], axis=0)
        storage["action"][idx : idx + n] = act
        terminated = np.concatenate([np.zeros((1, 1), dtype=bool), np.array(1 - data["discount"][1:], dtype=bool)], axis=0)
        storage["terminated"][idx : idx + n] = terminated
        truncated = np.zeros_like(terminated, dtype=bool)
        truncated[-1] = 1
        storage["truncated"][idx : idx + n] = truncated
        storage["physics"][idx : idx + n] = data["physics"]
        data.close()
        idx += n

    return storage
