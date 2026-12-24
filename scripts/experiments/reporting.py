"""Task reporting: average checkpoints within seeds, then estimate seed uncertainty."""

import math
import statistics
from collections.abc import Mapping, Sequence

from scipy.stats import t

CHECKPOINTS = (800_000, 900_000, 1_000_000)
RETURN_REFERENCES = {
    "GoEast": (-1.0, 0.0),
    "Multigoal": (-1.0, 0.0),
    "NoGoZones": (-1.0, 0.0),
    "Path": (-1.0, 0.0),
    "CubeHigh": (0.0, 1.0),
    "MaxDist": (0.0, 1.0),  # Rewards are distances in metres.
    "Sequence": (-5.0, 0.0),
}


def normalize_return(mean_return: float, task: str, max_episode_steps: int) -> float:
    """Normalize original, undiscounted returns using the fixed episode limit."""
    if max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    baseline, reference = RETURN_REFERENCES[task]
    return 100.0 * (mean_return / max_episode_steps - baseline) / (reference - baseline)


def summarize_seeds(seed_scores: Mapping[int | str, float]) -> dict:
    """Mean and two-sided Student's t 95% CI; one seed has no uncertainty estimate.

    Inputs must already be averaged over checkpoints. CI endpoints are unclipped.
    """
    scores = list(seed_scores.values())
    mean = statistics.mean(scores)
    std = statistics.stdev(scores) if len(scores) > 1 else None
    half_width = float(t.ppf(0.975, len(scores) - 1)) * std / math.sqrt(len(scores)) if std is not None else None
    return {
        "mean": mean,
        "ci95": [mean - half_width, mean + half_width] if half_width is not None else None,
        "seed_std": std,
        "n_seeds": len(scores),
        "seed_means": dict(seed_scores),
    }


def report_task(
    evaluations: Mapping[int | str, Mapping[int, Mapping[str, Sequence[float]]]],
    *,
    checkpoint_steps: Sequence[int] = CHECKPOINTS,
    task: str | None = None,
    max_episode_steps: int | None = None,
) -> dict:
    """Report one task from seed -> checkpoint step -> episode metric lists.

    Use task=None for native OGBench success rates (fractions in [0, 1]).
    For custom tasks, supply a RETURN_REFERENCES task name and its episode limit.
    Metrics use the evaluators' existing 'success' and 'reward' keys. Custom
    rewards must be original episode returns, before any planning reward shifts.
    Every seed must provide exactly the requested checkpoint steps.
    """
    if task is not None:
        if max_episode_steps is None:
            raise ValueError("Custom tasks require max_episode_steps")
        normalize_return(0.0, task, max_episode_steps)
    metric = "success" if task is None else "reward"
    seed_scores = {}
    for seed, checkpoints in evaluations.items():
        if set(checkpoints) != set(checkpoint_steps):
            raise ValueError(f"Seed {seed} must provide exactly checkpoints {tuple(checkpoint_steps)}")
        score = statistics.mean(statistics.mean(checkpoints[step][metric]) for step in checkpoint_steps)
        seed_scores[seed] = score if task is None else normalize_return(score, task, max_episode_steps)
    return {
        "metric": "success" if task is None else "normalized_return",
        "task": task,
        "max_episode_steps": max_episode_steps,
        **summarize_seeds(seed_scores),
    }
