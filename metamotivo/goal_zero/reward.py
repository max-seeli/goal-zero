"""Normalized Gaussian reward regression in estimated primitive steps."""

from typing import Literal

import pydantic
import torch

from metamotivo.base import BaseConfig

from .backend import symmetric_step_distances


class RBFRewardModelConfig(BaseConfig):
    name: Literal["rbf"] = "rbf"
    bandwidth: float = pydantic.Field(allow_inf_nan=False, default=4.0, gt=0)
    distance_batch_size: int = pydantic.Field(default=4096, gt=0)

    def build(self):
        return RBFRewardModel(self)


class RBFRewardModel:
    def __init__(self, cfg):
        self.cfg = cfg
        self.examples = None
        self.rewards = None
        self.last_prediction_metrics = {}

    def fit(self, examples, rewards):
        rewards = rewards.detach().cpu().double().reshape(-1)
        if len(examples) != len(rewards) or not len(rewards) or not torch.isfinite(rewards).all():
            raise ValueError("Reward examples require one finite reward per state")
        self.examples, self.rewards = examples, rewards
        return {"reward_kernel_bandwidth": self.cfg.bandwidth, "reward_kernel_num_examples": float(len(rewards))}

    def predict(self, model, states):
        if self.examples is None:
            raise RuntimeError("Fit the reward model before prediction")
        distances = symmetric_step_distances(model, states, self.examples, self.cfg.distance_batch_size)
        return self.predict_distances(distances)

    def predict_distances(self, distances):
        if self.rewards is None:
            raise RuntimeError("Fit the reward model before prediction")
        if distances.ndim != 2 or distances.shape[1] != len(self.rewards) or not len(distances):
            raise ValueError("Reward distances must match the fitted examples")
        predictions, neighbors, nearest = [], [], []
        for block in distances.split(256):
            block = block.cpu().double()
            if not torch.isfinite(block).all() or (block < 0).any():
                raise ValueError("Reward distances must be finite and nonnegative")
            weights = torch.softmax(-0.5 * (block / self.cfg.bandwidth).square(), dim=1)
            predictions.append(weights @ self.rewards)
            neighbors.append(weights.square().sum(1).reciprocal())
            nearest.append(block.min(1).values)
        neighbors, nearest = torch.cat(neighbors), torch.cat(nearest)
        self.last_prediction_metrics = {
            "reward_kernel_nearest_distance_mean": float(nearest.mean()),
            "reward_kernel_nearest_distance_max": float(nearest.max()),
            "reward_kernel_effective_neighbors_mean": float(neighbors.mean()),
            "reward_kernel_effective_neighbors_min": float(neighbors.min()),
        }
        return torch.cat(predictions)
