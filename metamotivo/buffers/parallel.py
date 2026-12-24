# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import dataclasses
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils._pytree import tree_map
from torch.utils.data import IterableDataset

from .episodes import EpisodeData


def episode_identity(paths):
    return [{"path": str(Path(p).resolve()), "size": Path(p).stat().st_size, "mtime_ns": Path(p).stat().st_mtime_ns} for p in paths]


@dataclasses.dataclass(kw_only=True)
class Buffer(IterableDataset):
    episode_fns: list  # list of filenames that need to be loaded across workers
    load_fn: callable  # function that loads the data from the filenames
    batch_size: int = 1
    frame_stack: int = 1
    obs_type: str = "pixels"
    # if future < 1, additionally sample an observation in the future of each transition
    # this is done by geometric distribution with p=1-future
    future: float = 0.99
    # optionally sample an independent geometrically distributed future goal for the actor
    actor_future: float | None = None
    # optionally sample a waypoint, geometrically distributed and capped at the value goal
    intermediate_future: float | None = None
    # additionally sample a future observation uniformly for goal-conditioned actors
    sample_uniform_future: bool = False

    def __post_init__(self) -> None:
        if self.intermediate_future is not None:
            if not 0.0 < self.future < 1.0:
                raise ValueError("intermediate_future requires future to be in (0, 1)")
            if not 0.0 < self.intermediate_future < 1.0:
                raise ValueError("intermediate_future must be in (0, 1)")
        self.data = None

    def _fetch(self):
        worker = torch.utils.data.get_worker_info()
        files = self.episode_fns if worker is None else self.episode_fns[worker.id :: worker.num_workers]
        self.data = EpisodeData(self.load_fn(files, self.obs_type), self.frame_stack)

    def _sample_geometric_future_indices(self, indices, discount):
        offsets = np.random.geometric(p=(1 - discount), size=self.batch_size)
        offsets = np.minimum(offsets, self.data.lengths[indices] - self.data.timesteps[indices])
        return indices + offsets, offsets

    def _sample_geometric_future(self, indices, discount):
        future_indices, _ = self._sample_geometric_future_indices(indices, discount)
        return self.data.stacked_observations(future_indices)

    def _sample(self):
        if self.data is None:
            self._fetch()
        idxs = np.random.choice(self.data.indices, size=self.batch_size)
        batch = self.data.transitions(idxs)

        if self.future < 1:
            future_idxs, future_offsets = self._sample_geometric_future_indices(idxs, self.future)
            batch["future_observation"] = self.data.stacked_observations(future_idxs)

            if self.intermediate_future is not None:
                intermediate_offsets = np.random.geometric(p=(1 - self.intermediate_future), size=self.batch_size)
                intermediate_offsets = np.minimum(intermediate_offsets, future_offsets).astype(np.int64)
                intermediate_idxs = idxs + intermediate_offsets
                batch["intermediate_future_observation"] = self.data.stacked_observations(intermediate_idxs)
                batch["intermediate_future_offset"] = intermediate_offsets

        if self.actor_future is not None:
            batch["actor_future_observation"] = self._sample_geometric_future(idxs, self.actor_future)

        if self.sample_uniform_future:
            # Match OGBench's sampler exactly: interpolate continuously between
            # the next and final state, then round to the nearest index. This
            # gives the endpoints half the mass of interior future states.
            remaining = self.data.lengths[idxs] - self.data.timesteps[idxs]
            distances = np.random.random(self.batch_size)
            next_idxs = idxs + 1
            final_idxs = idxs + remaining
            uniform_idxs = np.round(next_idxs * distances + final_idxs * (1.0 - distances)).astype(np.int64)
            batch["uniform_future_observation"] = self.data.stacked_observations(uniform_idxs)

        return batch

    def __iter__(self):
        while True:
            yield self._sample()


def _worker_init_fn(worker_id):
    # see https://docs.pytorch.org/docs/stable/notes/randomness.html#dataloader
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class ParallelBuffer:
    """Episode-aware offline sampling, sharded across DataLoader workers."""

    def __init__(
        self,
        episode_fns,
        load_fn,
        batch_size,
        frame_stack=1,
        obs_type="pixels",
        num_workers=8,
        future=0.99,
        actor_future=None,
        intermediate_future=None,
        sample_uniform_future=False,
    ):
        self._batch_size = batch_size
        iterable = Buffer(
            episode_fns=episode_fns,
            load_fn=load_fn,
            batch_size=batch_size,
            frame_stack=frame_stack,
            obs_type=obs_type,
            future=future,
            actor_future=actor_future,
            intermediate_future=intermediate_future,
            sample_uniform_future=sample_uniform_future,
        )
        self.loader = torch.utils.data.DataLoader(
            iterable, batch_size=None, num_workers=num_workers, pin_memory=True, worker_init_fn=_worker_init_fn
        )
        self._replay_iter = iter(self.loader)
        self._random_observations = None
        self._random_observation_rng = torch.Generator().manual_seed(torch.initial_seed())

    @torch.no_grad
    def sample(self, batch_size):
        if batch_size == self._batch_size:
            return next(self._replay_iter)
        count = (batch_size + self._batch_size - 1) // self._batch_size
        batches = [next(self._replay_iter) for _ in range(count)]
        return tree_map(lambda *values: torch.cat(values, dim=0)[:batch_size], *batches)

    def _full_data(self):
        dataset = dataclasses.replace(self.loader.dataset)
        dataset._fetch()
        return dataset.data

    def sample_random_observations(self, batch_size):
        """Sample all episode shards without advancing the training iterator or RNG."""
        if self._random_observations is None:
            data = self._full_data()
            observations = data.stacked_observations(data.indices)
            self._random_observations = torch.from_numpy(np.ascontiguousarray(observations))
        indices = torch.randint(len(self._random_observations), (batch_size,), generator=self._random_observation_rng)
        return self._random_observations[indices]

    def get_full_observations(self) -> torch.Tensor:
        """Load every sampleable next observation without random resampling."""

        data = self._full_data()
        observations = data.stacked_observations(data.indices + 1)
        return torch.from_numpy(np.ascontiguousarray(observations))

    def ordered_episode_identity(self):
        return episode_identity(self.loader.dataset.episode_fns)

    def get_ordered_transitions(self):
        if self.loader.dataset.obs_type != "state":
            raise ValueError("Ordered transition export supports state observations only")
        return self._full_data().ordered_transitions()
