"""Print native OGBench success percentages as a LaTeX table.

Average episodes, checkpoints, and tasks within each seed, then report mean ±
Student's t 95% confidence-interval half-width across confirmation seeds.
"""

import argparse
import json
import statistics
from pathlib import Path

from scripts.analysis.custom_task_table import load_results
from scripts.experiments.reporting import CHECKPOINTS, report_task, summarize_seeds
from scripts.utils.experiment_paths import results_root

ENVIRONMENTS = (
    ("AntMaze Large", "antmaze-large-stitch-v0"),
    ("HumanoidMaze Large", "humanoidmaze-large-stitch-v0"),
    ("Scene", "scene-play-v0"),
)
SECTIONS = (
    ("Zero-Shot", (
        ("HILP", "hilp", "reward_inference"),
        ("FB", "fb", "reward_inference"),
        ("TD-JEPA", "td_jepa", "reward_inference"),
        (r"FB $\pi$-Switch", "fb_pi_switch", "reward_inference"),
        (r"\method{} w/CRL", "crl", "goal_zero_native"),
        (r"\method{} w/MQE", "mqe", "goal_zero_native"),
        (r"\method{} w/GAS", "gas", "goal_zero_native"),
    )),
    ("Goal-Conditioned", (
        ("CRL", "crl", "goal_conditioned"),
        ("MQE", "mqe", "goal_conditioned"),
        ("GAS", "gas", "goal_conditioned"),
    )),
)


def summarize_results(results: dict, checkpoint_steps=CHECKPOINTS) -> dict:
    tasks = set(next(iter(results.values()))["checkpoints"][0]["tasks"])
    task_scores = []
    for seed, result in results.items():
        if any(set(entry["tasks"]) != tasks for entry in result["checkpoints"]):
            raise ValueError(f"Mismatched native tasks for seed {seed}")
        if [entry["step"] for entry in result["checkpoints"]] != list(checkpoint_steps):
            raise ValueError(f"Seed {seed} must provide exactly checkpoints {checkpoint_steps}")
    for task_id in sorted(tasks):
        evaluations = {
            seed: {entry["step"]: entry["tasks"][task_id] for entry in result["checkpoints"]}
            for seed, result in results.items()
        }
        task_scores.append(report_task(evaluations, checkpoint_steps=checkpoint_steps)["seed_means"])
    return summarize_seeds({
        seed: 100 * statistics.mean(scores[seed] for scores in task_scores)
        for seed in results
    })


def format_score(summary: dict) -> str:
    mean, ci = summary["mean"], summary["ci95"]
    if ci is None:
        return f"${mean:.1f}$"
    return rf"${mean:.1f} \pm {(ci[1] - ci[0]) / 2:.1f}$"


def create_table(root: Path) -> str:
    lines = [
        r"\begin{tabular}{lccc}",
        r"    \toprule",
        "    Method & " + " & ".join(name for name, _ in ENVIRONMENTS) + r" \\",
    ]
    for section, methods in SECTIONS:
        lines.extend([r"    \midrule", rf"    \multicolumn{{4}}{{l}}{{\textit{{{section}}}}} \\"])
        for label, method, mode in methods:
            scores = []
            for _, dataset in ENVIRONMENTS:
                folder = root / method / dataset / "evaluation" / mode
                manifest = json.loads((folder / "manifest.json").read_text())
                summary = summarize_results(load_results(root, method, mode, dataset), manifest["checkpoints"])
                scores.append(format_score(summary))
            lines.append("    " + label + " & " + " & ".join(scores) + r" \\")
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
