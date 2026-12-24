# Paper plots and tables

Run commands from the repository root. Plots default to `<root>/results/plots/`,
where `<root>` is the configured [storage root](../README.md#data-and-storage).
Use `--output-dir` to change a plot directory or `--output` to change the Scene
render path.

| Command in `scripts.analysis` | Output filename stem |
| --- | --- |
| `plot_antmaze_reward_tasks` | `antmaze_reward_suite` (with a size suffix when selected) |
| `plot_antmaze_relative_improvement` | `antmaze_relative_improvement` |
| `plot_antmaze_normalized_scores` | `antmaze_normalized_scores` |
| `plot_native_vs_custom` | `native_vs_custom` |
| `plot_exploration` | `exploration_visitation` |
| `plot_gas_graph_ablation` | `gas_graph_ablation_paper.tex` (LaTeX table) |
| `render_scene_environment` | `scene_initial` |

## Performance plots

`plot_antmaze_normalized_scores` shows HILP, FB, TD-JEPA, and Goal-Zero across
AntMaze Medium, Large, and Giant. Each score averages the four normalized custom
task returns. Error bars are Student's t 95% confidence intervals across training
seeds after averaging tasks and checkpoints within each seed.
`plot_antmaze_relative_improvement` shows Goal-Zero's relative improvement over
the highest-scoring baseline in each environment, using the same scores.
Both commands export PDF, SVG, PNG, score JSON, and caption text.

`plot_native_vs_custom` compares CRL, MQE, and GAS across AntMaze Large,
HumanoidMaze Large, and Scene. The x-axis shows native goal-conditioned success;
the y-axis shows Goal-Zero's average normalized custom-task return. Points use
confirmation results with 95% confidence intervals across seeds. Dashed lines
show descriptive linear fits. The command exports PDF, SVG, PNG, score JSON,
and caption text.

```bash
uv run python -m scripts.analysis.plot_antmaze_normalized_scores
uv run python -m scripts.analysis.plot_antmaze_relative_improvement
uv run python -m scripts.analysis.plot_native_vs_custom
```

Inputs default to `<root>/results/goal-zero-launches/`; use `--results-root` to
select another campaign directory. See [Experiments](experiments.md#selection-and-reporting)
for normalization and aggregation conventions.

## Graph ablation table

```bash
uv run python -m scripts.analysis.plot_gas_graph_ablation
```

This reads the [GAS graph ablation](experiments.md#gas-graph-ablation) report and
exports a table of node construction, edge construction, and normalized return,
plus caption text. The temporal-local score is bold. Scores show the mean and
Student's t 95% confidence-interval half-width across seeds; a single seed has
no confidence interval.

Include the table with `\input{gas_graph_ablation_paper.tex}` and load `booktabs`.
Native-task, custom-task, and compute benchmark table commands are documented
in [Experiments](experiments.md). Exploration plots and tables are documented
below.

## Exploration analysis

Generate exploration visitation plots and coverage tables from saved runs of
`frank_wolfe`, `random_goal`, and `random_actions`:

```bash
uv run python -m scripts.analysis.plot_exploration \
  --run-dirs /path/to/frank_wolfe /path/to/random_goal /path/to/random_actions
uv run python -m scripts.analysis.exploration_table --output exploration.tex
```

The plot command writes `exploration_metrics.json` to the default plot directory;
the table command reads that file. Use `--output-dir` and `--metrics` to change
these paths. The table requires `booktabs`.

Run trajectories with `uv run python -m scripts.experiments.exploration --help`.

## Figure style

[`icml_rc`](../scripts/analysis/utils/plotting.py) supplies the shared tueplots
ICML 2024 style. Use it inside `plt.rc_context` when creating and saving figures:

```python
import matplotlib.pyplot as plt

from scripts.analysis.utils.plotting import icml_rc, save_figure
from scripts.utils.experiment_paths import plots_root

output_dir = plots_root()
output_dir.mkdir(parents=True, exist_ok=True)
with plt.rc_context(icml_rc(column="half")):
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 4], label="Method")
    ax.set(xlabel="Steps", ylabel="Return")
    ax.legend()
    save_figure(fig, output_dir / "return")
```

- `column="half"` uses one ICML column; `column="full"` spans both columns.
- `rel_width` scales both figure dimensions while keeping font sizes fixed.
  `nrows` and `ncols` set subplot geometry.
- Labels and titles use 10 pt text; ticks and legends use 8 pt text. Default
  fonts are Matplotlib's bundled STIX. `usetex=True` requires a LaTeX installation
  with the `times` package.
- `save_figure` exports PDF, SVG, and 600 dpi PNG, then closes the figure. Supply
  a path without an extension. The default `bbox_inches="tight"` crops output;
  pass `bbox_inches=None` to preserve the full canvas.
- PDF embeds TrueType fonts, and SVG preserves editable text. Plot-specific
  settings control content such as colormaps and maze aspect ratios.
