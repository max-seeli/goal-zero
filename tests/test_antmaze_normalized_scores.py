import json

import matplotlib.pyplot as plt
import pytest
from matplotlib.container import BarContainer
from scipy.stats import t

from scripts.analysis.custom_task_table import MAZE_TASKS, METHODS
from scripts.analysis.plot_antmaze_normalized_scores import METHOD_LABELS, create_figure
from scripts.analysis.plot_antmaze_relative_improvement import SIZES, collect_improvements, collect_score_summaries, collect_scores
from scripts.experiments.reporting import CHECKPOINTS


def test_absolute_scores_preserve_normalization_and_relative_improvement(tmp_path):
    expected = {}
    for size_index, size in enumerate(SIZES):
        expected[size] = {}
        for method_index, (method, mode) in enumerate(METHODS):
            folder = tmp_path / method / f"antmaze-{size}-stitch-v0" / "evaluation" / mode
            confirmation = folder / "confirmation" / "results"
            confirmation.mkdir(parents=True)
            (folder / "manifest.json").write_text(json.dumps({"final_seeds": [3, 4]}))
            (folder / "selected.json").write_text("{}")
            base_reward = -900 + size_index * 100 + method_index * 150
            for seed in (3, 4):
                result = {
                    "seed": seed,
                    "selected": {},
                    "checkpoints": [
                        {"step": step, "tasks": {
                            f"antmaze-{size}-{suffix}-v2": {
                                "reward": [base_reward + seed * 10 + task_index * 20 + checkpoint_index * 30]
                            }
                            for task_index, suffix in enumerate(MAZE_TASKS.values())
                        }}
                        for checkpoint_index, step in enumerate(CHECKPOINTS)
                    ],
                }
                (confirmation / f"s{seed}.json").write_text(json.dumps(result))
            expected[size][method] = 100 * (1 + (base_reward + 35 + 30 + 30) / 1000)

    scores = collect_scores(tmp_path)
    improvements = collect_improvements(tmp_path)
    for size in SIZES:
        assert scores[size] == pytest.approx(expected[size])
        assert improvements[size]["scores"] == scores[size]
        assert improvements[size]["improvement_percent"] == pytest.approx(
            100 * (scores[size]["gas"] / scores[size]["td_jepa"] - 1)
        )

    summaries = collect_score_summaries(tmp_path)
    # The two seed means differ by one point, giving a standard error of 0.5.
    half_width = t.ppf(0.975, 1) * 0.5
    for size in SIZES:
        for method in METHOD_LABELS:
            mean = expected[size][method]
            assert summaries[size][method]["ci95"] == pytest.approx([mean - half_width, mean + half_width])

    fig = create_figure(summaries)
    ax = fig.axes[0]
    assert ax.get_ylim() == (0, 100)
    assert [label.get_text() for label in ax.get_xticklabels()] == [size.capitalize() for size in SIZES]
    containers = [container for container in ax.containers if isinstance(container, BarContainer)]
    for bars, method in zip(containers, METHOD_LABELS):
        assert [bar.get_height() for bar in bars] == pytest.approx([expected[size][method] for size in SIZES])
        segments = bars.errorbar.lines[2][0].get_segments()
        for segment, size in zip(segments, SIZES):
            assert segment[:, 1] == pytest.approx(summaries[size][method]["ci95"])
    plt.close(fig)
