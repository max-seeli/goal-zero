import pytest

from metamotivo.envs.manipulation_custom import MANIPULATION_REWARD_TASKS
from scripts.analysis.custom_task_table import ENVIRONMENTS, format_score, summarize_results
from scripts.experiments.reporting import CHECKPOINTS


def test_scene_reporting_uses_only_window_first_sequence():
    tasks = MANIPULATION_REWARD_TASKS
    assert [task.name for task in tasks] == ["CubeHigh", "MaxDist", "Sequence"]
    reported_tasks = next(tasks for name, _, _, tasks in ENVIRONMENTS if name == "Scene")
    assert reported_tasks == {task.name: task.task_id for task in tasks}
    assert reported_tasks["Sequence"] == "scene-rearrange-hard-window-first-v1"


def test_environment_average_preserves_seed_covariance():
    # Sequence scores are 100 and 0; CubeHigh has opposite seed scores.
    # The two displayed tasks therefore average to 50 for both seeds.
    results = {
        seed: {
            "checkpoints": [
                {"step": step, "tasks": {task: {"reward": [reward]} for task, reward in rewards.items()}}
                for step in CHECKPOINTS
            ]
        }
        for seed, rewards in {
            3: {"cube": 0, "sequence": 0},
            4: {"cube": 100, "sequence": -500},
        }.items()
    }
    summaries = summarize_results(results, {"CubeHigh": "cube", "Sequence": "sequence"}, 100)
    assert summaries["Sequence"]["seed_means"] == pytest.approx({3: 100, 4: 0})
    assert summaries["Average"]["seed_means"] == pytest.approx({3: 50, 4: 50})
    assert summaries["Average"]["ci95"] == pytest.approx([50, 50])
    assert summaries["Sequence"]["ci95"][1] > 100  # Uncertainty remains unclipped.


def test_latex_uses_confidence_interval_half_width():
    assert format_score({"mean": 56, "ci95": [45.6, 66.4]}) == r"$56.0{\scriptstyle \pm 10.4}$"
