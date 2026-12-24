"""Ordered replay and upstream GAS goal sampling (see THIRD_PARTY_NOTICES.md)."""

import contextlib
import fcntl
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@contextlib.contextmanager
def artifact_lock(cache_dir, stage):
    """Serialize expensive shared cache preparation across processes."""
    if cache_dir is None:
        yield
        return
    directory = Path(cache_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def first_crossing_indices(features, ends, horizon):
    """First future distance crossing, or the last current-state record in that episode."""
    features = np.asarray(features, dtype=np.float32)
    ends = np.asarray(ends, dtype=np.int64)
    result = ends.copy()
    for i, end in enumerate(ends):
        # Bound temporary memory to one trajectory, not the full replay's pairwise matrix.
        distances = np.linalg.norm(features[i + 1 : end + 1] - features[i], axis=1)
        crossed = np.flatnonzero(distances >= horizon)
        if len(crossed):
            result[i] = i + 1 + crossed[0]
    return torch.from_numpy(result)


def tdr_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.tdr.state_dict().items():
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@dataclass
class GASDataset:
    data: dict[str, torch.Tensor]
    identity: list[dict]
    features: torch.Tensor | None = None
    next_features: torch.Tensor | None = None
    subgoal_indices: torch.Tensor | None = None

    @classmethod
    def from_replay(cls, replay):
        if not hasattr(replay, "ordered_episode_identity"):
            raise ValueError("GAS requires an episode-backed replay buffer (buffer_type='parallel')")
        return cls(replay.get_ordered_transitions(), replay.ordered_episode_identity())

    def sample_tdr(self, batch_size, discount):
        count = len(self.data["observations"])
        indices = np.random.randint(count, size=batch_size)
        random_goals = np.random.randint(count, size=batch_size)
        offsets = np.random.geometric(1 - discount, size=batch_size)
        future = np.minimum(indices + offsets, self.data["ends"][indices].numpy())
        # Preserve upstream's denominator epsilon and possible incidental self-goals.
        goals = np.where(np.random.rand(batch_size) < 0.625 / (1 + 1e-6), future, random_goals)
        np.random.rand(batch_size)  # Upstream consumes the p_curgoal=0 draw too.
        np.random.rand()  # Upstream also tests p_aug=0 for state batches.
        successes = torch.from_numpy((indices == goals).astype(np.float32))
        return {
            "observations": self.data["observations"][indices],
            "next_observations": self.data["next_observations"][indices],
            "goals": self.data["observations"][goals],
            "rewards": successes - 1,
            "masks": 1 - successes,
        }

    @torch.no_grad()
    def prepare(self, model, horizon, batch_size=4096, cache_dir=None):
        with artifact_lock(cache_dir, "features"):
            return self._prepare(model, horizon, batch_size, cache_dir)

    def _prepare(self, model, horizon, batch_size=4096, cache_dir=None):
        metadata = {
            "version": 1,
            "tdr": tdr_fingerprint(model),
            "episodes": self.identity,
            "horizon": horizon,
            "observation_shape": list(self.data["observations"].shape),
        }
        key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
        path = Path(cache_dir) / f"features-{key}.pt" if cache_dir else None
        if path is not None and path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["metadata"] != metadata:
                raise ValueError("GAS feature cache identity mismatch")
            self.features, self.next_features, self.subgoal_indices = (payload[k] for k in ("features", "next_features", "subgoal_indices"))
        else:

            def encode(values):
                return torch.cat([model.state_representations(batch.to(model.device))[0].cpu() for batch in values.split(batch_size)])

            self.features = encode(self.data["observations"])
            self.next_features = encode(self.data["next_observations"])
            self.subgoal_indices = first_crossing_indices(self.features, self.data["ends"], horizon)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".tmp")
                torch.save(
                    {
                        "metadata": metadata,
                        "features": self.features,
                        "next_features": self.next_features,
                        "subgoal_indices": self.subgoal_indices,
                    },
                    temporary,
                )
                temporary.replace(path)
        n = len(self.data["observations"])
        if self.features.shape != (n, model.cfg.archi.latent_dim) or self.next_features.shape != self.features.shape:
            raise ValueError("Invalid GAS cached embedding shapes")
        if not torch.isfinite(self.features).all() or not torch.isfinite(self.next_features).all():
            raise ValueError("Non-finite GAS embeddings")
        if (
            self.subgoal_indices.shape != (n,)
            or (self.subgoal_indices < torch.arange(n)).any()
            or (self.subgoal_indices > self.data["ends"]).any()
        ):
            raise ValueError("GAS cached subgoals cross episode boundaries")
        return metadata

    def sample_policy(self, batch_size, discount):
        if self.features is None:
            raise RuntimeError("GAS policy data requires frozen TDR feature preparation")
        indices = np.random.randint(len(self.features), size=batch_size)
        offsets = np.random.geometric(1 - discount, size=batch_size)
        goals = np.minimum(indices + offsets, self.subgoal_indices[indices].numpy())
        np.random.rand()  # Preserve the reference p_aug=0 draw.
        return {
            "observations": self.data["observations"][indices],
            "next_observations": self.data["next_observations"][indices],
            "actions": self.data["actions"][indices],
            "phi_obs": self.features[indices],
            "phi_next_obs": self.next_features[indices],
            "phi_goals": self.features[goals],
            "episode_masks": (self.data["ends"][indices] != torch.as_tensor(indices)).float(),
        }
