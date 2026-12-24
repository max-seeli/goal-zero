"""Print GoalZero timings by environment and zero-shot method averages as LaTeX tables."""

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from scripts.experiments.profiles import FINAL_SEEDS
from scripts.experiments.reporting import summarize_seeds
from scripts.utils.experiment_paths import results_root

ENVIRONMENTS = (
    ("AntMaze Large", "antmaze-large-stitch-v0"),
    ("HumanoidMaze Large", "humanoidmaze-large-stitch-v0"),
    ("Scene", "scene-play-v0"),
)
METHODS = {"gas": "GoalZero", "hilp": "HILP", "fb": "FB", "td_jepa": "TD-JEPA", "fb_pi_switch": r"FB $\pi$-Switch"}


def summarize_result(result):
    """Weight tasks equally for means; pool action samples for the p95."""
    tasks = list(result["tasks"].values())
    return {
        "nodes": None if tasks[0]["graph_num_nodes"] is None else statistics.mean(task["graph_num_nodes"] for task in tasks),
        "setup_ms": statistics.mean(statistics.mean(task["setup"]["samples_ms"]) for task in tasks),
        "action_ms": statistics.mean(statistics.mean(task["latency"]["all_actions"]["samples_ms"]) for task in tasks),
        "action_p95_ms": float(np.percentile([s for task in tasks for s in task["latency"]["all_actions"]["samples_ms"]], 95)),
    }


def load_summary(root, method, dataset, seed, step):
    checkpoint = (500000 if method == "fb_pi_switch" else 1000000) if step is None else step
    mode = "goal_zero_custom" if method == "gas" else "reward_inference_custom"
    path = root / method / dataset / mode / f"seed_{seed}_step_{checkpoint}.json"
    result = json.loads(path.read_text())
    if (result["seed"], result["step"]) != (seed, checkpoint):
        raise ValueError(f"Mismatched seed/checkpoint: {path}")
    return summarize_result(result)


def format_score(scores, decimals):
    summary = summarize_seeds(scores)
    half_width = (summary["ci95"][1] - summary["ci95"][0]) / 2
    return rf"${summary['mean']:,.{decimals}f} \pm {half_width:,.{decimals}f}$"


def create_table(root: Path, step=None, methods=tuple(METHODS)):
    summaries = {
        method: {seed: [load_summary(root, method, dataset, seed, step) for _, dataset in ENVIRONMENTS] for seed in FINAL_SEEDS}
        for method in dict.fromkeys(("gas", *methods))
    }
    lines = [
        r"% GoalZero, by environment",
        r"\begin{tabular}{lrrrr}",
        r"    \toprule",
        r"    Environment & Graph nodes & Mean setup (ms/task) & Mean action (ms) & p95 action (ms) \\",
        r"    \midrule",
    ]
    for index, (name, _) in enumerate(ENVIRONMENTS):
        scores = [
            format_score({seed: summaries["gas"][seed][index][key] for seed in FINAL_SEEDS}, decimals)
            for key, decimals in (("nodes", 1), ("setup_ms", 1), ("action_ms", 2), ("action_p95_ms", 2))
        ]
        lines.append("    " + " & ".join([name, *scores]) + r" \\")
    lines.extend(
        [
            r"    \bottomrule",
            r"\end{tabular}",
            "",
            r"% Method comparison, equally averaged over environments",
            r"\begin{tabular}{lrrr}",
            r"    \toprule",
            r"    Method & Mean setup (ms/task) & Mean action (ms) & Mean p95 action (ms) \\",
            r"    \midrule",
        ]
    )
    for method in methods:
        scores = [
            format_score({seed: statistics.mean(row[key] for row in summaries[method][seed]) for seed in FINAL_SEEDS}, decimals)
            for key, decimals in (("setup_ms", 1), ("action_ms", 2), ("action_p95_ms", 2))
        ]
        lines.append("    " + " & ".join([METHODS[method], *scores]) + r" \\")
    lines.extend([r"    \bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=results_root() / "timing")
    parser.add_argument("--step", type=int, help="Defaults to final checkpoints: 500k for FB pi-Switch, 1M otherwise")
    parser.add_argument(
        "--methods",
        choices=tuple(METHODS),
        nargs="+",
        default=list(METHODS),
        help="Methods in the averaged comparison; the first table always shows GoalZero",
    )
    parser.add_argument("--output", type=Path, help="Write both LaTeX tables to a .tex file instead of printing to stdout")
    args = parser.parse_args()
    table = create_table(args.results_root, args.step, args.methods)
    if args.output is None:
        print(table, end="")
    else:
        args.output.write_text(table)


if __name__ == "__main__":
    main()
