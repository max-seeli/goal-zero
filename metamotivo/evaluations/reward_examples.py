"""Replay examples and task labels shared by reward-based evaluations."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RewardExamples:
    observations: torch.Tensor
    physics: torch.Tensor


def sample_reward_examples(replay_buffer, num_examples: int, seed: int) -> RewardExamples:
    data = replay_buffer["train"].get_ordered_transitions()
    observations, physics = (data[key] for key in ("next_observations", "next_physics"))
    indices = np.random.default_rng(seed).integers(len(observations), size=num_examples)
    return RewardExamples(
        observations[indices].detach().cpu().float().clone(),
        physics[indices].detach().cpu().clone(),
    )


def label_reward_examples(env, task, examples: RewardExamples, scale: float, shift: float) -> torch.Tensor:
    rewards = torch.as_tensor(np.asarray(env.reward_labels(task, examples)), dtype=torch.float64).reshape(-1) * scale + shift
    if len(rewards) != len(examples.observations) or not torch.isfinite(rewards).all():
        raise ValueError("Task relabeling returned invalid rewards")
    return rewards
