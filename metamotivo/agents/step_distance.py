"""Shared state/centroid operations and estimated primitive-step distances.

Representations remain private to the backbones. Inverting a discounted value
estimates a temporal distance, not a calibrated hitting time of the learned actor.
"""

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch


@dataclass(frozen=True)
class EncodedStates:
    observations: torch.Tensor
    representations: torch.Tensor

    def __len__(self):
        return len(self.observations)

    def __getitem__(self, index):
        if isinstance(index, int):
            index = slice(index, index + 1)
        return EncodedStates(self.observations[index], self.representations[:, index])

    def to(self, device):
        """Move representations to device, keeping observations in place."""
        return EncodedStates(self.observations, self.representations.to(device))

    @classmethod
    def concatenate(cls, batches):
        """Join encoded batches, including backbone-specific cached tensors."""
        return cls(
            **{
                field.name: torch.cat([getattr(batch, field.name) for batch in batches], dim=1 if field.name == "representations" else 0)
                for field in fields(cls)
            }
        )

    def payload(self):
        return {"observations": self.observations, "representations": self.representations}


def checkpoint_distance_discount(path, explicit=None):
    """Read the saved representation discount, or use an explicit override."""
    if explicit is None:
        config = json.loads((Path(path) / "config.json").read_text())
        explicit = config["distance_discount"]
    if explicit is None or not 0 < explicit < 1:
        raise ValueError("distance_discount must be in (0, 1)")
    return explicit


class StepDistanceMixin:
    @torch.no_grad()
    def encode_states(self, observations, batch_size=4096):
        if batch_size <= 0 or len(observations) == 0:
            raise ValueError("Encoding requires states and a positive batch size")
        observations = observations.detach().cpu().float()
        representations = torch.cat(
            [self.state_representations(batch.to(self.device)).cpu() for batch in observations.split(batch_size)], dim=1
        )
        if not torch.isfinite(representations).all():
            raise ValueError("Nonfinite state representations")
        return EncodedStates(observations, representations)

    def _distance_beta(self):
        beta = self.cfg.distance_discount
        if beta is None or not 0 < beta < 1:
            raise ValueError("Step distances require the representation-training distance_discount")
        return beta

    @torch.no_grad()
    def step_distance(self, states, goals):
        if len(states) != len(goals):
            raise ValueError("Aligned distances require equally sized batches")
        source = states.representations.to(self.device)
        target = goals.representations.to(self.device)
        native = self._native_state_distance(source, target)
        if not torch.isfinite(native).all() or (native < 0).any():
            raise ValueError("Nonfinite or negative native distance")
        distances = self._native_to_steps(native.double(), self._distance_beta())
        identical = (source == target).all(-1).all(0)
        return torch.where(identical, 0.0, distances).cpu()

    @torch.no_grad()
    def pairwise_step_distances(self, states, goals, batch_size=4096):
        if min(len(states), len(goals), batch_size) <= 0:
            raise ValueError("Pairwise distances require nonempty states and positive batch_size")
        # Transfer each representation once, rather than gathering and transferring
        # both features for every Cartesian pair (the bottleneck during clustering).
        source = states.representations.to(self.device)
        target = goals.representations.to(self.device)
        output = torch.empty((len(states), len(goals)), dtype=torch.float64)
        rows = min(len(states), batch_size // min(len(goals), math.isqrt(batch_size)))
        columns = max(1, batch_size // rows)
        for i in range(0, len(states), rows):
            x = source[:, i : i + rows, None]
            for j in range(0, len(goals), columns):
                y = target[:, None, j : j + columns]
                native = self._native_state_distance(x, y)
                if not torch.isfinite(native).all() or (native < 0).any():
                    raise ValueError("Nonfinite or negative native distance")
                distances = self._native_to_steps(native.double(), self._distance_beta())
                identical = (x == y).all(-1).all(0)
                output[i : i + rows, j : j + columns] = torch.where(identical, 0.0, distances).cpu()
        return output

    @torch.no_grad()
    def cluster_centroids(self, states, assignments):
        """Mean every latent head; execute through the nearest real member."""
        centers, representatives = [], []
        for cluster in range(int(assignments.max()) + 1):
            indices = torch.where(assignments == cluster)[0]
            members = states[indices]
            center = members.representations.mean(1, keepdim=True)
            distances = []
            for start in range(0, len(members), 4096):
                block = members[slice(start, start + 4096)]
                repeated = EncodedStates(block.observations, center.expand(-1, len(block), -1))
                distances.append(self.step_distance(block, repeated) + self.step_distance(repeated, block))
            distances = torch.cat(distances)
            representatives.append(indices[distances.argmin()])
            centers.append(center)
        representatives = torch.stack(representatives)
        return EncodedStates(states.observations[representatives], torch.cat(centers, dim=1)), representatives

    def centroid_member_distances(self, members, centers):
        targets = EncodedStates(members.observations, centers)
        return self.step_distance(members, targets) + self.step_distance(targets, members)

    def encode_centroids(self, observations, means, batch_size):
        return EncodedStates(observations, means)

    @torch.no_grad()
    def blockwise_centroids(self, observations, assignments, means, batch_size):
        """Select representatives without retaining all member embeddings."""
        num_clusters = means.shape[1]
        best = torch.full((num_clusters,), torch.inf, dtype=torch.float64)
        representatives = torch.full((num_clusters,), -1, dtype=torch.long)
        for start in range(0, len(observations), batch_size):
            stop = min(start + batch_size, len(observations))
            labels = assignments[start:stop]
            features = self.state_representations(observations[start:stop].to(self.device)).cpu()
            members = EncodedStates(observations[start:stop], features)
            distances = self.centroid_member_distances(members, means[:, labels])
            for cluster in labels.unique():
                offsets = torch.where(labels == cluster)[0]
                offset = offsets[distances[offsets].argmin()]
                if distances[offset] < best[cluster]:
                    best[cluster] = distances[offset]
                    representatives[cluster] = start + offset
        return self.encode_centroids(observations[representatives], means, batch_size), representatives

    def distance_diagnostics(self):
        return {}
