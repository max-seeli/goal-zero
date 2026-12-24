"""Compare native goal conditioning with GoalZero custom-task performance.

Run with ``uv run python -m scripts.analysis.plot_native_vs_custom``.
The default figure spans both ICML columns.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analysis.custom_task_table import ENVIRONMENTS, load_results, summarize_results as summarize_custom
from scripts.analysis.native_task_table import summarize_results as summarize_native
from scripts.analysis.utils.plotting import icml_rc, save_figure
from scripts.utils.experiment_paths import plots_root, results_root

METHODS = ("crl", "mqe", "gas")


def collect_score_summaries(root):
    return {
        environment: {
            method: {
                "native": summarize_native(load_results(root, method, "goal_conditioned", dataset)),
                "custom": summarize_custom(
                    load_results(root, method, "goal_zero_custom", dataset), tasks, horizon,
                )["Average"],
            }
            for method in METHODS
        }
        for environment, dataset, horizon, tasks in ENVIRONMENTS
    }


def annotate_method(ax, environment, method, native, custom, color):
    x, y = native["mean"], custom["mean"]
    if method == "crl" and environment != "Scene":
        anchor = (native["ci95"][1], y)
        offset, horizontal, vertical = (7, 0), "left", "center"
        if environment == "AntMaze":
            offset, vertical = (7, -6), "top"
    elif (environment == "AntMaze" and method == "mqe") or (environment == "Scene" and method == "crl"):
        anchor = (x, custom["ci95"][0])
        offset, horizontal, vertical = (0, -7), "center", "top"
    else:
        anchor = (x, custom["ci95"][1])
        offset, horizontal, vertical = (0, 7), "right" if method == "gas" else "center", "bottom"
    ax.annotate(
        method.upper(), anchor, xytext=offset, textcoords="offset points",
        ha=horizontal, va=vertical, color=color, fontsize=plt.rcParams["legend.fontsize"],
    )


def create_figure(scores):
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True)
    for ax, (environment, *_) in zip(axes, ENVIRONMENTS):
        summaries = scores[environment]
        x = np.array([summaries[method]["native"]["mean"] for method in METHODS])
        y = np.array([summaries[method]["custom"]["mean"] for method in METHODS])
        slope, intercept = np.polyfit(x, y, 1)
        endpoints = np.array([x.min(), x.max()])
        ax.plot(endpoints, slope * endpoints + intercept, "--", color="0.55", linewidth=0.9, zorder=1)
        for index, method in enumerate(METHODS):
            native, custom = summaries[method]["native"], summaries[method]["custom"]
            x_error = [[native["mean"] - native["ci95"][0]], [native["ci95"][1] - native["mean"]]]
            y_error = [[custom["mean"] - custom["ci95"][0]], [custom["ci95"][1] - custom["mean"]]]
            color = f"C{index}"
            ax.errorbar(
                native["mean"], custom["mean"], xerr=x_error, yerr=y_error,
                fmt="o", color=color, markersize=4.5, capsize=2,
                elinewidth=0.7, capthick=0.7, zorder=2,
            )
            annotate_method(ax, environment, method, native, custom, color)
        ax.set_title(environment + " Large" if environment != "Scene" else environment)
        ax.set(xlim=(0, 105), ylim=(-8, 95), xticks=[0, 50, 100], yticks=[0, 25, 50, 75])
        ax.set_axisbelow(True)
        ax.grid(color="0.85", linewidth=0.5)
    fig.supxlabel("Goal-conditioned success (%)")
    fig.supylabel("General reward task")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=results_root() / "goal-zero-launches")
    parser.add_argument("--output-dir", type=Path, default=plots_root())
    parser.add_argument("--rel-width", type=float, default=1.0, help="Fraction of the full ICML two-column width")
    args = parser.parse_args()
    scores = collect_score_summaries(args.results_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    basename = args.output_dir / "native_vs_custom"
    with plt.rc_context(icml_rc(column="full", rel_width=args.rel_width, nrows=2, ncols=3)):
        # Preserve the preset's exact two-column width in every exported format.
        for path in save_figure(create_figure(scores), basename, bbox_inches=None):
            print(path)
    basename.with_suffix(".json").write_text(json.dumps(scores, indent=2) + "\n")
    (args.output_dir / f"{basename.name}_caption.txt").write_text(
        "Native goal-conditioned success versus GoalZero custom-task normalized return "
        "for CRL, MQE, and GAS on AntMaze Large, HumanoidMaze Large, and Scene. "
        "Each point averages confirmation seeds 3–7, with episodes, checkpoints "
        "(800k, 900k, 1M), and tasks averaged equally within each seed. Custom "
        "returns are normalized per task before averaging. Each evaluation mode "
        "uses its independently selected configuration. Error bars show Student's t "
        "95% confidence intervals across the five seed averages. Gray dashed lines "
        "show descriptive linear fits across method means.\n"
    )


if __name__ == "__main__":
    main()
