"""Plot GoalZero's relative improvement over the best AntMaze custom-task baseline.

Run with ``uv run --no-sync python -m scripts.analysis.plot_antmaze_relative_improvement``.
Baseline selection uses the mean normalized return across all four custom tasks.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from scripts.analysis.custom_task_table import MAZE_TASKS, METHODS, load_results, summarize_results
from scripts.analysis.utils.plotting import icml_rc, save_figure
from scripts.utils.experiment_paths import plots_root, results_root

SIZES = ("medium", "large", "giant")
LABELS = {"hilp": "HILP", "fb": "FB", "td_jepa": "TD-JEPA"}


def collect_score_summaries(root):
    scores = {}
    for size in SIZES:
        tasks = {name: f"antmaze-{size}-{suffix}-v2" for name, suffix in MAZE_TASKS.items()}
        scores[size] = {
            method: summarize_results(
                load_results(root, method, mode, f"antmaze-{size}-stitch-v0"), tasks, 1000,
            )["Average"]
            for method, mode in METHODS
        }
    return scores


def collect_scores(root):
    return {
        size: {method: summary["mean"] for method, summary in summaries.items()}
        for size, summaries in collect_score_summaries(root).items()
    }


def collect_improvements(root):
    improvements = {}
    for size, scores in collect_scores(root).items():
        baseline = max(LABELS, key=scores.get)
        improvements[size] = {
            "baseline": baseline,
            "scores": scores,
            "improvement_percent": 100 * (scores["gas"] / scores[baseline] - 1),
        }
    return improvements


def create_figure(improvements):
    fig, ax = plt.subplots()
    positions = [0, 0.65, 1.3]
    for index, (x, size) in enumerate(zip(positions, SIZES)):
        value = improvements[size]["improvement_percent"]
        ax.bar(x, value, width=0.55, color=f"C{index}")
        ax.annotate(f"+{value:.1f}%", (x, value), xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_xticks(positions, [size.capitalize() for size in SIZES])
    ax.set_xlim(-0.35, 1.65)
    ax.set_ylim(50, 150)
    ax.set_yticks([50, 100, 150])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_ylabel("Relative improvement")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=results_root() / "goal-zero-launches")
    parser.add_argument("--output-dir", type=Path, default=plots_root())
    parser.add_argument("--rel-width", type=float, default=0.7, help="Fraction of one ICML column")
    args = parser.parse_args()
    improvements = collect_improvements(args.results_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    basename = args.output_dir / "antmaze_relative_improvement"
    with plt.rc_context(icml_rc(rel_width=args.rel_width)):
        for path in save_figure(create_figure(improvements), basename):
            print(path)
    caption = (
        "GoalZero (GAS) relative improvement over the best of HILP, FB, and TD-JEPA "
        "on AntMaze custom tasks, computed as 100 * (GoalZero / best baseline - 1). "
        "Scores are normalized returns averaged equally over GoEast, Multigoal, "
        "NoGoZones, and Path, using confirmation seeds 3–7 and checkpoints 800k, 900k, "
        "and 1M. Bars show ratios of aggregate means; no uncertainty is depicted.\n"
    )
    basename.with_suffix(".json").write_text(json.dumps(improvements, indent=2) + "\n")
    (args.output_dir / f"{basename.name}_caption.txt").write_text(caption)


if __name__ == "__main__":
    main()
