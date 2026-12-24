"""Print the GAS kernel versus exact node-reward comparison as a LaTeX table.

Custom scores are normalized returns; native scores are success percentages.
Average episodes, checkpoints, and tasks within each seed, then report mean ±
Student's t 95% CI half-width across the five confirmation seeds. Change shows
the mean paired seed difference without an interval. Requires LaTeX booktabs and multirow.
"""

import argparse
import json
from pathlib import Path

from scripts.analysis.custom_task_table import ENVIRONMENTS as CUSTOM_ENVIRONMENTS
from scripts.analysis.custom_task_table import MAZE_TASKS, load_results
from scripts.analysis.custom_task_table import summarize_results as summarize_custom
from scripts.analysis.native_task_table import summarize_results as summarize_native
from scripts.experiments.reporting import summarize_seeds
from scripts.utils.experiment_paths import results_root

ENVIRONMENTS = (
    ("AntMaze Medium", "antmaze-medium-stitch-v0"),
    ("AntMaze Large", "antmaze-large-stitch-v0"),
    ("AntMaze Giant", "antmaze-giant-stitch-v0"),
    ("HumanoidMaze Large", "humanoidmaze-large-stitch-v0"),
    ("Scene", "scene-play-v0"),
)
SECTIONS = (
    (r"General\\reward", "goal_zero_custom", ENVIRONMENTS),
    (r"Goal-\\reaching", "goal_zero_native", tuple(ENVIRONMENTS[index] for index in (1, 3, 4))),
)


CUSTOM_TASKS = {dataset: (horizon, tasks) for _, dataset, horizon, tasks in CUSTOM_ENVIRONMENTS}
CUSTOM_TASKS.update({
    f"antmaze-{size}-stitch-v0": (1000, {name: f"antmaze-{size}-{suffix}-v2" for name, suffix in MAZE_TASKS.items()})
    for size in ("medium", "giant")
})


def score_summary(root: Path, dataset: str, mode: str) -> dict:
    results = load_results(root, "gas", mode, dataset)
    if mode.startswith("goal_zero_native"):
        manifest = json.loads((root / "gas" / dataset / "evaluation" / mode / "manifest.json").read_text())
        return summarize_native(results, manifest["checkpoints"])
    horizon, tasks = CUSTOM_TASKS[dataset]
    return summarize_custom(results, tasks, horizon)["Average"]


def change_summary(kernel: dict, exact: dict) -> dict:
    if kernel["seed_means"].keys() != exact["seed_means"].keys():
        raise ValueError("Kernel and exact rewards must use matching confirmation seeds")
    return summarize_seeds({seed: score - kernel["seed_means"][seed] for seed, score in exact["seed_means"].items()})


def format_score(summary: dict, signed: bool = False, show_ci: bool = True) -> str:
    mean = round(summary["mean"], 2) or 0.0
    value = f"{mean:+.2f}" if signed else f"{mean:.2f}"
    if signed and not show_ci and summary["mean"] > 3:
        value = rf"\mathbf{{{value}}}"
    ci = summary["ci95"]
    if ci is None or not show_ci:
        return f"${value}$"
    return rf"${value}{{\scriptstyle \pm {(ci[1] - ci[0]) / 2:.2f}}}$"


def create_table(root: Path) -> str:
    lines = [
        r"\begin{tabular}{llrrr}",
        r"    \toprule",
        r"    & Environment & Inferred & Exact & Change \\",
    ]
    for label, mode, environments in SECTIONS:
        lines.append(r"    \midrule")
        for index, (environment, dataset) in enumerate(environments):
            kernel = score_summary(root, dataset, mode)
            exact = score_summary(root, dataset, mode + "_exact")
            group = rf"\multirow{{{len(environments)}}}{{*}}{{\shortstack[l]{{{label}}}}}" if index == 0 else ""
            scores = " & ".join((
                format_score(kernel), format_score(exact),
                format_score(change_summary(kernel, exact), signed=True, show_ci=False),
            ))
            lines.append(rf"    {group} & {environment} & {scores} \\")
    lines.extend([r"    \bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=results_root() / "goal-zero-launches")
    parser.add_argument("--output", type=Path, help="Write a .tex file instead of printing to stdout")
    args = parser.parse_args()
    table = create_table(args.results_root)
    if args.output is None:
        print(table, end="")
    else:
        args.output.write_text(table)


if __name__ == "__main__":
    main()
