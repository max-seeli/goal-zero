"""Print the custom-task LaTeX table: HILP, FB, TD-JEPA, and Goal Zero with GAS.

Scores average episodes and checkpoints within each training seed. Environment
averages weight the displayed tasks equally. All ± values are Student's t 95%
CI half-widths across seeds.
"""

import argparse
import json
import statistics
from pathlib import Path

from scripts.experiments.reporting import CHECKPOINTS, report_task, summarize_seeds
from scripts.utils.experiment_paths import results_root

METHODS = (
    ("hilp", "reward_inference_custom"),
    ("fb", "reward_inference_custom"),
    ("td_jepa", "reward_inference_custom"),
    ("gas", "goal_zero_custom"),
)
MAZE_TASKS = {"GoEast": "go-east", "Multigoal": "multigoal", "NoGoZones": "no-go", "Path": "waypoints"}
ENVIRONMENTS = (
    (
        "AntMaze", "antmaze-large-stitch-v0", 1000,
        {name: f"antmaze-large-{suffix}-v2" for name, suffix in MAZE_TASKS.items()},
    ),
    (
        "HumanoidMaze", "humanoidmaze-large-stitch-v0", 2000,
        {name: f"humanoidmaze-large-{suffix}-v2" for name, suffix in MAZE_TASKS.items()},
    ),
    (
        "Scene", "scene-play-v0", 750,
        {
            "CubeHigh": "scene-cube-high-v1",
            "MaxDist": "scene-cube-gripper-distance-v1",
            "Sequence": "scene-rearrange-hard-window-first-v1",
        },
    ),
)


def load_results(root: Path, method: str, mode: str, dataset: str) -> dict:
    folder = root / method / dataset / "evaluation" / mode
    manifest = json.loads((folder / "manifest.json").read_text())
    selected = json.loads((folder / "selected.json").read_text())
    results = {}
    for seed in manifest["final_seeds"]:
        path = folder / "confirmation" / "results" / f"s{seed}.json"
        result = json.loads(path.read_text())
        if result["seed"] != seed or result["selected"] != selected:
            raise ValueError(f"Mismatched confirmation result: {path}")
        results[seed] = result
    return results


def summarize_results(results: dict, tasks: dict[str, str], max_episode_steps: int) -> dict:
    for seed, result in results.items():
        if [entry["step"] for entry in result["checkpoints"]] != list(CHECKPOINTS):
            raise ValueError(f"Seed {seed} must provide exactly checkpoints {CHECKPOINTS}")

    task_scores = {}
    for name, task_id in tasks.items():
        evaluations = {
            seed: {entry["step"]: entry["tasks"][task_id] for entry in result["checkpoints"]}
            for seed, result in results.items()
        }
        task_scores[name] = report_task(evaluations, task=name, max_episode_steps=max_episode_steps)["seed_means"]

    # Average within each seed to preserve covariance between tasks.
    task_scores["Average"] = {
        seed: statistics.mean(scores[seed] for scores in task_scores.values()) for seed in results
    }
    return {name: summarize_seeds(scores) for name, scores in task_scores.items()}


def format_score(summary: dict) -> str:
    mean = round(summary["mean"], 1) or 0.0
    ci = summary["ci95"]
    if ci is None:
        return f"${mean:.1f}$"
    return rf"${mean:.1f}{{\scriptstyle \pm {(ci[1] - ci[0]) / 2:.1f}}}$"


def create_table(root: Path) -> str:
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"    \toprule",
        r"    Environment & Task & HILP & FB & TD-JEPA & \method \\",
    ]
    for environment, dataset, horizon, tasks in ENVIRONMENTS:
        summaries = [summarize_results(load_results(root, method, mode, dataset), tasks, horizon) for method, mode in METHODS]
        environment_label = environment + r"\\(large)" if environment in ("AntMaze", "HumanoidMaze") else environment
        lines.append(r"    \midrule")
        for index, name in enumerate(tasks):
            label = rf"\multirow{{{len(tasks) + 1}}}{{*}}{{\shortstack[l]{{{environment_label}}}}}" if index == 0 else ""
            scores = " & ".join(format_score(summary[name]) for summary in summaries)
            lines.append(rf"    {label} & \texttt{{{name}}} & {scores} \\")
        lines.append(r"    \cmidrule(lr){2-6}")
        scores = " & ".join(format_score(summary["Average"]) for summary in summaries)
        lines.append(rf"        & Average & {scores} \\")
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
