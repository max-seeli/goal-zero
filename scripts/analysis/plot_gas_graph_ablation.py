"""Export a compact GAS graph ablation LaTeX table from report.json."""

import argparse
import json
from pathlib import Path

from scripts.experiments.reporting import summarize_seeds
from scripts.utils.experiment_paths import plots_root, results_root

# All four custom AntMaze Giant tasks have b=-1, g=0, and H=1000.
EPISODE_LENGTH = 1000
VARIANTS = (
    ("temporal_local", "TE + clusters\nLocal"),
    ("uniform_local", "Uniform\nLocal"),
    ("temporal_dense", "TE + clusters\nAll edges"),
    ("uniform_dense", "Uniform\nAll edges"),
)


def create_table(report):
    lines = [
        r"% Requires \usepackage{booktabs} in the document preamble.",
        r"\begin{tabular}{llr}",
        r"    \toprule",
        r"    Nodes & Edges & Normalized return $\uparrow$ \\",
        r"    \midrule",
    ]
    variants = [(name, label) for name, label in VARIANTS if name != "temporal_dense" or name in report["variants"]]
    for name, label in variants:
        nodes, edges = label.split("\n")
        entry = report["variants"][name]
        summary = summarize_seeds({seed: 100 * (1 + value / EPISODE_LENGTH) for seed, value in entry["seed_means"].items()})
        mean = summary["mean"]
        ci = summary["ci95"]
        score = f"${mean:.1f}$" if ci is None else rf"${mean:.1f} \pm {ci[1] - mean:.1f}$"
        if name == "temporal_local":
            score = r"{\boldmath" + score + "}"
        lines.append(rf"    {nodes} & {edges} & {score} \\")
    lines.extend([r"    \bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=results_root() / "goal-zero-gas-graph-ablation" / "report.json")
    parser.add_argument("--output-dir", type=Path, default=plots_root())
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "gas_graph_ablation_paper.tex"
    path.write_text(create_table(report))
    print(path)
    entry = report["variants"]["temporal_local"]
    seeds = len(entry["seed_means"])
    tasks = len(entry["task_means"])
    caption = (
        "Graph-construction ablation on AntMaze Giant Stitch. Entries show mean normalized "
        f"return S=100*(1+R/H), with H={EPISODE_LENGTH}, baseline b=-1, and reference g=0 "
        "for all four tasks. Scores are unclipped; the episode limit H is used even for "
        "episodes that terminate early. Uncertainties are two-sided Student's t 95% "
        f"confidence-interval half-widths across {seeds} training seeds (n-1 degrees of freedom); "
        "no confidence interval is reported for a single seed. "
        f"Returns are averaged equally over the {tasks} custom reward tasks and "
        "evaluated checkpoints within each seed before computing statistics across seeds. "
        "Edge variants share nodes within each node construction. All variants have the same node count per checkpoint. "
        "Higher returns are better.\n"
    )
    (output_dir / "gas_graph_ablation_paper_caption.txt").write_text(caption)


if __name__ == "__main__":
    main()
