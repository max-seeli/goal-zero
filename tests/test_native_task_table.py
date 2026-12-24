import pytest

from scripts.analysis.native_task_table import format_score, summarize_results


def test_native_average_preserves_covariance_and_weights_checkpoints_equally():
    results = {
        seed: {"checkpoints": [
            {"step": 400_000, "tasks": {
                "a": {"success": [score]}, "b": {"success": [1 - score]},
            }},
            {"step": 500_000, "tasks": {
                "a": {"success": [0, 0, 0]}, "b": {"success": [0, 0, 0]},
            }},
        ]}
        for seed, score in {3: 0, 4: 1}.items()
    }
    summary = summarize_results(results, checkpoint_steps=(400_000, 500_000))
    assert summary["seed_means"] == pytest.approx({3: 25, 4: 25})
    assert summary["ci95"] == pytest.approx([25, 25])
    assert format_score(summary) == r"$25.0 \pm 0.0$"


def test_native_table_reports_seed_uncertainty():
    results = {
        seed: {"checkpoints": [{"step": 1, "tasks": {"a": {"success": [score]}}}]}
        for seed, score in {3: 0, 4: 1}.items()
    }
    summary = summarize_results(results, checkpoint_steps=(1,))
    assert summary["mean"] == 50
    assert summary["ci95"] == pytest.approx([-585.3102368, 685.3102368])
    assert format_score(summarize_results({3: results[3]}, checkpoint_steps=(1,))) == "$0.0$"
