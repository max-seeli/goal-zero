"""Export saved exploration metrics as a booktabs LaTeX table."""

import argparse
import json
from pathlib import Path

from scripts.utils.experiment_paths import plots_root

METHODS = (
    ("frank_wolfe", "GoalZero w/ Frank-Wolfe"),
    ("random_goal", "Random goal"),
    ("random_actions", "Random actions"),
)


def create_table(metrics):
    columns = (("coverage_percent", 2), ("normalized_entropy", 4))
    best = {key: max(metrics[method][key] for method, _ in METHODS) for key, _ in columns}
    lines = [
        r"% Requires \usepackage{booktabs} in the document preamble.",
        r"\begin{tabular}{lrr}",
        r"    \toprule",
        r"    Method & Coverage (\%) $\uparrow$ & Normalized entropy $\uparrow$ \\",
        r"    \midrule",
    ]
    for method, label in METHODS:
        entry = metrics[method]
        scores = []
        for key, precision in columns:
            score = f"{entry[key]:.{precision}f}"
            if entry[key] == best[key]:
                score = rf"\textbf{{{score}}}"
            scores.append(score)
        lines.append("    " + label + " & " + " & ".join(scores) + r" \\")
    lines.extend([r"    \bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=plots_root() / "exploration_metrics.json")
    parser.add_argument("--output", type=Path, help="Write a .tex file instead of printing to stdout")
    args = parser.parse_args()
    table = create_table(json.loads(args.metrics.read_text()))
    if args.output is None:
        print(table, end="")
    else:
        args.output.write_text(table)


if __name__ == "__main__":
    main()
