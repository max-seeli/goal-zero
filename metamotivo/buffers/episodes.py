"""Shared indexing and frame stacking for OGBench episode replay."""

import numpy as np
import torch
from torch.utils._pytree import tree_map


class EpisodeData:
    def __init__(self, storage, frame_stack=1):
        self.storage = storage
        self.frame_stack = frame_stack
        truncated = storage["truncated"].reshape(-1)
        ends = np.flatnonzero(truncated)
        starts = np.concatenate(([0], ends[:-1] + 1))
        sizes = ends - starts + 1
        self.indices = np.flatnonzero(~truncated)
        self.timesteps = np.arange(len(truncated)) - np.repeat(starts, sizes)
        self.lengths = np.repeat(sizes - 1, sizes)

    def stacked_observations(self, indices):
        timesteps = self.timesteps[indices]
        offsets = [np.maximum(-lag, -timesteps) for lag in reversed(range(self.frame_stack))]
        frames = [self.storage["observation"][indices + offset] for offset in offsets]
        return np.concatenate(frames, axis=1) if self.frame_stack > 1 else frames[0]

    def transitions(self, indices):
        return {
            "observation": self.stacked_observations(indices),
            "action": self.storage["action"][indices],
            "physics": self.storage["physics"][indices],
            "next": {
                "observation": self.stacked_observations(indices + 1),
                "physics": self.storage["physics"][indices + 1],
                "terminated": self.storage["terminated"][indices + 1],
            },
        }

    def ordered_transitions(self):
        batch = self.transitions(self.indices)
        # Episode endpoints expressed in transition coordinates, excluding final-state records.
        ends = np.arange(len(self.indices)) + (self.lengths[self.indices] - self.timesteps[self.indices]) - 1
        return tree_map(torch.from_numpy, {
            "observations": batch["observation"],
            "next_observations": batch["next"]["observation"],
            "actions": batch["action"],
            "physics": batch["physics"],
            "next_physics": batch["next"]["physics"],
            "ends": ends,
        })
