import math

import pytest

from scripts.experiments.reporting import CHECKPOINTS, RETURN_REFERENCES, normalize_return, report_task, summarize_seeds


@pytest.mark.parametrize("task", RETURN_REFERENCES)
def test_normalization_baseline_reference_and_unclipped_scores(task):
    baseline, reference = RETURN_REFERENCES[task]
    horizon = 750
    assert normalize_return(baseline * horizon, task, horizon) == pytest.approx(0)
    assert normalize_return(reference * horizon, task, horizon) == pytest.approx(100)
    assert normalize_return((2 * baseline - reference) * horizon, task, horizon) == pytest.approx(-100)
    assert normalize_return((2 * reference - baseline) * horizon, task, horizon) == pytest.approx(200)


def test_success_averages_episodes_then_checkpoints_then_seeds():
    evaluations = {
        3: {800_000: {"success": [0, 1]}, 900_000: {"success": [1]}, 1_000_000: {"success": [0, 0, 0]}},
        4: {step: {"success": [1]} for step in CHECKPOINTS},
    }
    result = report_task(evaluations)
    assert result["metric"] == "success"
    assert result["seed_means"] == {3: 0.5, 4: 1.0}
    assert result["mean"] == pytest.approx(0.75)
    assert result["seed_std"] == pytest.approx(math.sqrt(0.125))
    # Student's t critical value for one degree of freedom, not 1.96.
    half_width = 12.7062047364 * 0.25
    assert result["ci95"] == pytest.approx([0.75 - half_width, 0.75 + half_width])


def test_checkpoint_variability_does_not_contribute_to_uncertainty():
    evaluations = {
        3: {step: {"reward": [reward]} for step, reward in zip(CHECKPOINTS, [-750, -375, 0])},
        4: {step: {"reward": [-375]} for step in CHECKPOINTS},
    }
    result = report_task(evaluations, task="GoEast", max_episode_steps=750)
    assert result["metric"] == "normalized_return"
    assert result["seed_means"] == {3: 50, 4: 50}
    assert result["seed_std"] == 0
    assert result["ci95"] == [50, 50]


def test_fb_pi_switch_reports_its_shorter_checkpoint_schedule():
    steps = (400_000, 450_000, 500_000)
    evaluations = {3: {step: {"success": [score]} for step, score in zip(steps, [0.2, 0.4, 0.9])}}
    result = report_task(evaluations, checkpoint_steps=steps)
    assert result["mean"] == pytest.approx(0.5)
    assert result["ci95"] is None
    with pytest.raises(ValueError, match="checkpoints"):
        report_task(evaluations)


def test_single_seed_sequence_uses_fixed_horizon_and_has_no_ci():
    evaluations = {3: {step: {"reward": [-1875], "length": [100]} for step in CHECKPOINTS}}
    result = report_task(evaluations, task="Sequence", max_episode_steps=750)
    assert result["mean"] == pytest.approx(50)
    assert result["ci95"] is None
    assert result["seed_std"] is None
    assert result["n_seeds"] == 1


def test_missing_checkpoint_and_unknown_normalization_fail():
    with pytest.raises(ValueError, match="checkpoints"):
        report_task({3: {1_000_000: {"success": [1]}}})
    with pytest.raises(KeyError):
        normalize_return(0, "unknown", 750)
    with pytest.raises(ValueError, match="max_episode_steps"):
        report_task({}, task="GoEast")
    with pytest.raises(ValueError, match="positive"):
        normalize_return(0, "GoEast", 0)


def test_summarize_seeds_requires_observations():
    with pytest.raises(ValueError):
        summarize_seeds({})
