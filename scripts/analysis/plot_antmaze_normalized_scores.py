"""Plot absolute normalized returns for all methods across AntMaze dataset sizes.

Run with ``uv run --no-sync python -m scripts.analysis.plot_antmaze_normalized_scores``.
Scores use the same task aggregation as the relative-improvement plot.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import BoxStyle

from scripts.analysis.plot_antmaze_relative_improvement import LABELS, SIZES, collect_score_summaries
from scripts.analysis.utils.plotting import icml_rc, save_figure
from scripts.utils.experiment_paths import plots_root, results_root

METHOD_LABELS = {**LABELS, "gas": "GoalZero"}


def create_figure(scores):
    fig, ax = plt.subplots()
    width = 0.18
    for index, (method, label) in enumerate(METHOD_LABELS.items()):
        positions = [x + (index - 1.5) * width for x in range(len(SIZES))]
        summaries = [scores[size][method] for size in SIZES]
        means = [summary["mean"] for summary in summaries]
        errors = [
            [summary["mean"] - summary["ci95"][0] for summary in summaries],
            [summary["ci95"][1] - summary["mean"] for summary in summaries],
        ]
        ax.bar(positions, means, width=width, label=label, yerr=errors, capsize=2, error_kw={"elinewidth": 0.7, "capthick": 0.7})
    ax.set_xticks(range(len(SIZES)), [size.capitalize() for size in SIZES])
    ax.set_ylabel("Normalized return")
    ax.set_ylim(0, 100)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.85", linewidth=0.5)
    legend = ax.legend(ncol=2, loc="upper right", frameon=True, facecolor="white", edgecolor="0.8", framealpha=0.9, borderpad=0.4)

    def bottom_trimmed_box(x, y, width, height, mutation_size):
        # Keep the original top and side margins; trim only the frame's bottom.
        trim = 0.3 * mutation_size
        return BoxStyle.Round(pad=0, rounding_size=0.2)(x, y + trim, width, height - trim, mutation_size)

    legend.get_frame().set_boxstyle(bottom_trimmed_box)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=results_root() / "goal-zero-launches")
    parser.add_argument("--output-dir", type=Path, default=plots_root())
    parser.add_argument("--rel-width", type=float, default=1.0, help="Fraction of one ICML column")
    args = parser.parse_args()
    scores = collect_score_summaries(args.results_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    basename = args.output_dir / "antmaze_normalized_scores"
    with plt.rc_context(icml_rc(rel_width=args.rel_width)):
        for path in save_figure(create_figure(scores), basename):
            print(path)
    caption = (
        "Absolute normalized returns for HILP, FB, TD-JEPA, and GoalZero (GAS) "
        "on medium, large, and giant AntMaze datasets. Scores are averaged equally "
        "over GoEast, Multigoal, NoGoZones, and Path, using confirmation seeds 3–7 "
        "and checkpoints 800k, 900k, and 1M. Bars show aggregate means; error bars "
        "show two-sided Student's t 95% confidence intervals across training seeds, "
        "after averaging episodes, checkpoints, and tasks within each seed.\n"
    )
    basename.with_suffix(".json").write_text(json.dumps(scores, indent=2) + "\n")
    (args.output_dir / f"{basename.name}_caption.txt").write_text(caption)


if __name__ == "__main__":
    main()
