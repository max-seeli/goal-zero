# Experiments

The three-stage Slurm workflow compares HILP, FB, TD-JEPA, FB pi-Switch, MQE, GAS, and CRL on state datasets. Dataset coverage and parameter sweeps are defined in the [experiment grids](../scripts/experiments/grids/).

| Grid | Datasets |
| --- | --- |
| `ogbench_antmaze` | AntMaze Medium, Large, and Giant Stitch |
| `ogbench_humanoidmaze` | HumanoidMaze Large Stitch |
| `ogbench_manipulation` | Scene Play |

## Launching and configuration

After preparing the datasets with `./setup.sh`, run `./run_all.sh` from the repository root to submit the configured campaigns to Slurm. Each campaign covers one method and dataset pair. Use `./run_all.sh --dry-run` to preview the manifests or `./run_all.sh --output-root /path/to/campaigns` to use a different output directory.

| Datasets | Methods | Evaluation modes |
| --- | --- | --- |
| AntMaze Large, HumanoidMaze Large, Scene Play | HILP, FB, TD-JEPA, FB pi-Switch | `reward_inference`, `reward_inference_custom` |
| AntMaze Large, HumanoidMaze Large, Scene Play | CRL, MQE | `goal_zero_custom`, `goal_zero_native`, `goal_conditioned` |
| AntMaze Large, HumanoidMaze Large, Scene Play | GAS | `goal_zero_custom`, `goal_zero_native`, `goal_conditioned`, `goal_conditioned_custom` |
| AntMaze Medium and Giant | HILP, FB, TD-JEPA, FB pi-Switch | `reward_inference_custom` |
| AntMaze Medium and Giant | GAS | `goal_zero_custom` |

Run from the repository root. Remove `--dry-run` to submit jobs.

```bash
uv run python -m scripts.experiments.workflow launch mqe --dataset antmaze-medium-stitch-v0 --dry-run
uv run python -m scripts.experiments.workflow launch gas --dataset antmaze-medium-stitch-v0 humanoidmaze-large-stitch-v0 --dry-run
```

Pass one of `hilp`, `fb`, `td_jepa`, `fb_pi_switch`, `mqe`, `gas`, or `crl` as the method. Select one or more datasets with `--dataset` or omit it to launch all configured datasets. Use `--modes` to select evaluation modes, such as `--modes goal_zero_native goal_conditioned`. By default, each campaign includes all supported modes. Use `--train-only` to submit the shared training sweep on its own. To add an evaluation later, run `launch` again with the same output root, method and dataset, and pass the new mode in `--modes`. The launcher reuses matching training and skips modes that already have matching submissions. The launcher automatically uses each dataset's grid and rejects duplicate grid entries and unknown dataset selections before submission. Dry runs print the requested training and evaluation manifests without writing files or submitting jobs.

The grid JSON files define fixed overrides and Cartesian products of parameters. Training keys are dotted `TrainConfig` fields; planning keys are dotted `GoalZeroEvalConfig` fields. GAS planning uses its training horizon. Shared defaults and evaluation modes are in [`profiles.py`](../scripts/experiments/profiles.py), and orchestration is in [`workflow.py`](../scripts/experiments/workflow.py).

FB pi-Switch implements Switching Successor Measures with representation and low-level actor pretraining followed by high-level actor training. It freezes the pretrained representations and low-level actor during the high-level stage. Its advantage proxy and direction weighting are enabled by default.

Set `GOAL_ZERO_ROOT` in the checkout's `.env` as described in the [setup instructions](../README.md#data-and-storage). Training reads reward-free OGBench replay from `<root>/data/`. Reward-based evaluators label sampled transitions for each task. Results default to `<root>/results/goal-zero-launches/<method>/<dataset>/`. Change the base with `--output-root`.

```text
<method>/<dataset>/
├── training/              # Shared manifest, jobs, logs, and sweep checkpoints
└── evaluation/
    └── <mode>/            # Mode manifest, jobs, and logs
        ├── screening/
        ├── selected.json
        ├── confirmation/
        └── report.json
```

## Selection and reporting

1. **Train:** sweep training configurations with seeds 0-2 for 1M updates, saving checkpoints at 800k, 900k, and 1M. GAS first trains its backbone for an additional 1M updates. FB pi-Switch uses 1M pretraining updates followed by 500k hierarchy updates, saving hierarchy checkpoints at 400k, 450k, and 500k.
2. **Select:** evaluate every applicable training/planning combination at all three checkpoints with 30 episodes per task. Select independently for each evaluation mode by averaging equally over tasks, checkpoints, and seeds.
3. **Confirm:** retrain each mode's selected configuration with seeds 3-7. Evaluate all three checkpoints with 50 episodes per task. Average checkpoints within each seed, then report the mean and 95% confidence interval across seeds as described below.

Training workers perform training and save checkpoints. Evaluation runs in the mode's screening and confirmation workers. Screening for each mode waits for shared training. Each mode then has its own Slurm `afterok` chain for screening, selection, confirmation, and reporting. A failed evaluation blocks downstream work for that mode.

### Reporting conventions

For each task and training seed, average episodes within each checkpoint, then average the three checkpoint scores equally.

When multiple seeds are available, report the mean and a 95% confidence interval across these per-seed averages. Variance is computed only between training seeds: neither checkpoints nor evaluation episodes count as independent seeds. With a single seed, report its checkpoint average without a confidence interval.

Each mode's `evaluation/<mode>/report.json` records the selected settings, the metric, and a `tasks` mapping keyed by task ID. Each task entry has a `mean` and `ci95` with the lower and upper endpoints.

For goal-reaching tasks (native OGBench tasks), report success rates, regardless of evaluation mode. For all custom tasks, report normalized, undiscounted cumulative rewards using the following convention.

### Custom-task return normalization

Custom reward functions include positive, negative, and mixed rewards. Normalize the mean episode return $\bar R$ as

$$
S = 100\,\frac{\bar R / T_{\max} - b}{g - b},
$$

where $T_{\max}$ is the maximum episode length and $b$ and $g$ are task-specific baseline and reference rewards per step. Use the maximum episode length, including when episodes terminate early, rather than the observed episode length.

A score of 0 corresponds to receiving the baseline reward throughout the episode, as would a policy remaining indefinitely at an initial state with reward $b$. A score of 100 corresponds to receiving the reference reward throughout the episode. For most tasks, this reference ignores the time required to reach states that provide that reward and is therefore unattainable. Scores remain unclipped: negative scores can occur, for example when entering no-go zones, and scores above 100 are possible.

| Custom task | Baseline $b$ | Reference $g$ | Normalized score |
| --- | --- | --- | --- |
| `GoEast` | $-1$ | $0$ | $100\,(1+\bar R/T_{\max})$ |
| `Multigoal` | $-1$ | $0$ | $100\,(1+\bar R/T_{\max})$ |
| `NoGoZones` | $-1$ | $0$ | $100\,(1+\bar R/T_{\max})$ |
| `Path` | $-1$ | $0$ | $100\,(1+\bar R/T_{\max})$ |
| `CubeHigh` | $0$ | $1$ | $100\,\bar R/T_{\max}$ |
| `MaxDist` | $0$ | $1\,\mathrm{m}$ | $100\,\bar R/(T_{\max}\cdot 1\,\mathrm{m})$ |
| `Sequence` | $-5$ | $0$ | $100\,(1+\bar R/(5T_{\max}))$ |

`Path` denotes the maze waypoint task, `MaxDist` the cube-gripper distance task, and `Sequence` the ordered Scene rearrangement task. Normalize scores before computing the mean and confidence interval across seeds, so both are expressed on the normalized scale.

### Reporting utility

[`scripts.experiments.reporting`](../scripts/experiments/reporting.py) implements these conventions for one task at a time. Pass a mapping from training seed to checkpoint step to episode metric lists, using the evaluators' `success` and `reward` keys. Every seed must contain exactly the requested checkpoint steps. Defaults are 800k, 900k, and 1M; pass `checkpoint_steps=(400_000, 450_000, 500_000)` for FB pi-Switch. For example, extract one custom task from saved confirmation results:

```python
from scripts.experiments.reporting import report_task

# results_by_seed maps each training seed to its loaded confirmation result JSON.
evaluations = {
    seed: {entry["step"]: entry["tasks"][task_id] for entry in result["checkpoints"]}
    for seed, result in results_by_seed.items()
}
summary = report_task(evaluations, task="GoEast", max_episode_steps=1000)
```

Use the task's actual maximum episode length. For native OGBench tasks, call `report_task(evaluations)` to read success rates as fractions in [0, 1], independent of evaluation mode. Custom tasks read original episode returns and use the names in the normalization table. The result includes `mean`, `ci95` (lower and upper endpoints), `seed_means`, `seed_std`, and `n_seeds`. Confidence intervals use a two-sided Student's t interval with $n-1$ degrees of freedom; `ci95` and `seed_std` are `None` for one seed. Scores and interval endpoints remain unclipped.

`normalize_return(mean_return, task, max_episode_steps)` also works directly on a mean episode return. `summarize_seeds(seed_scores)` summarizes scores that have already been averaged within each seed. The campaign uses `report_task` to generate `report.json` from the saved episode metrics.

### Native-task LaTeX table

Generate a table of native OGBench success percentages for AntMaze Large,
HumanoidMaze Large, and Scene:

```bash
uv run python -m scripts.analysis.native_task_table --output native_task_table.tex
```

The table groups HILP, FB, TD-JEPA, FB pi-Switch (native reward inference), and
Goal-Zero with CRL/MQE/GAS under Zero-Shot, followed by native goal-conditioned
CRL, MQE, and GAS. It reads confirmation results from
`<root>/results/goal-zero-launches/` using the checkout's `.env`; override this
with `--results-root`. Episodes, checkpoints, and native tasks are averaged
equally within each seed, then the table reports mean ± Student's t 95%
confidence-interval half-width across seeds. Averaging tasks within seeds
preserves their covariance. The table requires `booktabs` and a definition of
`\method`.

### Custom-task LaTeX table

Generate the AntMaze Large, HumanoidMaze Large, and Scene table from the saved
confirmation results. The columns are HILP, FB, TD-JEPA (custom reward inference),
and `\method` (GAS with custom Goal-Zero).

```bash
uv run python -m scripts.analysis.custom_task_table --output custom_task_table.tex
```

The default input is `<root>/results/goal-zero-launches/`, using the checkout's
`.env`; override it with `--results-root`. Scores use the custom-return
normalization above and show mean ± Student's t 95% confidence-interval half-width
across confirmation seeds. Episodes and checkpoints are averaged within seeds.
Environment averages weight the displayed task rows equally, then compute
uncertainty across seeds, preserving covariance between tasks.
The LaTeX table requires `booktabs`, `multirow`, and a definition of `\method`.

## Evaluation behavior

Reward-based evaluations use 10,000 replay reward examples per checkpoint. Goal-Zero infers rewards and plans over a learned-distance graph. Custom goal conditioning instead chooses the full observation with the highest raw task reward from that example bank, retaining it throughout all rollouts of that task. MQE and CRL act directly toward goals; GAS uses its temporal-efficiency graph and low-level policy for goal conditioning.

All native-task modes select using success, including reward inference and Goal-Zero; custom-task modes select using raw, undiscounted episode return. Final reporting follows the conventions above. Planning reward shifts are 1; return normalization uses the original task rewards before these planning shifts.

## Custom tasks

Custom task names are `GoEast`, `Multigoal`, `NoGoZones`, `Path`, `CubeHigh`, `MaxDist`, and `Sequence`. Configuration `name` fields, reporting names, and figure metadata use this spelling and capitalization. Environment-specific `task_id` values remain stable identifiers for datasets and task variants; they are distinct from task names.

Maze tasks are `GoEast`, `Multigoal`, `NoGoZones`, and `Path`; definitions are in [`maze_custom.py`](../metamotivo/envs/maze_custom.py). HumanoidMaze Large shares AntMaze Large's layout and custom rewards, but uses separate models and its native 2,000-step limit.

Scene has three custom tasks, defined in [`manipulation_custom.py`](../metamotivo/envs/manipulation_custom.py):

| Task | Reward or objective |
| --- | --- |
| `CubeHigh` | `clip((z_cube - 0.02) / 0.18, 0, 1)` |
| `MaxDist` | Cube-to-pinch distance in metres |
| `Sequence` (native task 5 reset) | Open window → open drawer → put cube inside → close drawer |

The `Sequence` reward is minus the number of unmet native goal components, minus 10 per violated ordering condition at each step. The ordering penalty applies whenever the drawer is open beyond its closed tolerance or contains the cube while the window is not open; the window must remain open after insertion. Complete goals include button lock states. All Scene custom tasks use identical post-action reward functions online and in replay, run for 750 steps, and have no binary success or goal termination.

## High-reward graph nodes

To add high-reward goals, set `num_high_reward_nodes` in `GoalZeroEvalConfig`, or add `"num_high_reward_nodes": [50]` to the method’s planning grid. For each task, Goal-Zero adds that many distinct observations from the existing reward examples, ranked by their task labels. It scores the added nodes with the same fitted reward model and keeps the original nodes and edges. The default is 0.

To reevaluate the selected GAS `goal_zero_custom` configurations on AntMaze Large,
HumanoidMaze Large, and Scene Play with `num_high_reward_nodes=50`, run
`uv run python -m scripts.experiments.custom_heuristic launch` (or add `--dry-run`
to inspect the manifests). This reuses the confirmation checkpoints for
seeds 3–7, evaluates 50 episodes per task at each saved checkpoint, and writes the
confirmation results and report under `evaluation/goal_zero_custom_heuristic/`
in each method/dataset directory. All other evaluation settings remain the same.

## GAS graph ablation

[`gas_graph_ablation.py`](../scripts/experiments/gas_graph_ablation.py) evaluates frozen GAS checkpoints on the four AntMaze Giant Stitch custom tasks using the full replay dataset:

| Variant | Nodes | Edges |
| --- | --- | --- |
| `temporal_local` | Temporal-efficiency filtering and sequential clustering | Predicted distance ≤ training horizon, plus connectivity bridges |
| `temporal_dense` | Same nodes as `temporal_local` | All directed edges between distinct nodes |
| `uniform_local` | Uniform replay samples with replacement, matching the temporal node count | Same local-edge rule and bridges |
| `uniform_dense` | Same nodes as `uniform_local` | All directed edges between distinct nodes |

Variants share reward examples, reward settings, rollout seeds, and controller attachment radius. No variant uses a trust penalty. Defaults are temporal-constant planning, TE threshold 0.9, bandwidth 1, reward shift 1, and primitive discount 0.995.

Supply one saved training directory per seed. The default output directory is `<root>/results/goal-zero-gas-graph-ablation/`. Use `--output-root` to override it.

```bash
uv run python -m scripts.experiments.gas_graph_ablation launch \
  --run-dir /path/to/gas/seed_3 /path/to/gas/seed_4 \
  --dry-run
```

The launcher never retrains. Defaults are 50 episodes per task at 800k, 900k, and 1M policy updates. Reporting averages checkpoints within each seed, then seeds equally, and includes paired differences between variants; checkpoints are not independent seeds.

## Goal-Zero compute benchmark

```bash
uv run python -m scripts.experiments.benchmark_goal_zero launch --dry-run
uv run python -m scripts.experiments.benchmark_goal_zero launch
uv run python -m scripts.analysis.goal_zero_benchmark_table --output tables.tex
```

The launcher submits exactly one Slurm job per method: Goal-Zero, HILP, FB,
TD-JEPA, and FB pi-Switch. Each requests `--gpus=rtx_4090:1`, 24 hours,
eight CPUs, and 4 GB per CPU, with the checkout's node exclusions. Workers fail
if the allocated GPU is not an RTX 4090. `--methods` restricts the methods.
`--dry-run` validates all checkpoints and prints manifests without submitting.

Within each method job, AntMaze Large, HumanoidMaze Large, and Scene run
sequentially. Each dataset processes the five confirmation seeds (3–7) in order,
using the selected custom-task configuration and the final checkpoint:
1M updates, or 500k hierarchy updates after 1M pretraining for FB pi-Switch.
Each seed runs in a fresh local process within the same Slurm allocation.
Existing checkpoints are reused without training.

For every task and seed, one untimed setup warms up the computation, followed
by exactly five recorded setup measurements. Setup includes reward labelling
from 10,000 replay examples and native reward/task-context inference; Goal-Zero
also includes optional graph extension and graph solving. Shared replay loading,
graph construction, and reward-distance preparation are timed separately.
Action latency measures 200 rollout steps after 20 warmup steps, including
planning, actor inference, and transfers. Environment reset/step is excluded;
episodes reset on termination, truncation, or success. CUDA timings synchronize
before and after each measured operation.

Inputs default to `<root>/results/goal-zero-launches/`, using the checkout's
`.env`. Results go to `<root>/results/timing/<method>/<dataset>/<mode>/`, one
`seed_<seed>_step_<step>.json` per seed, with raw samples, graph sizes, and
hardware/configuration metadata. Method manifests, job IDs, and Slurm logs live
under `<root>/results/timing/<method>/`. Use `--source-root` and `--output-root`
to override the launcher's input/output bases.

The analysis script outputs two LaTeX tables requiring `booktabs`: Goal-Zero by
environment (including graph nodes), and methods averaged equally across
environments (without graph nodes). For each seed/environment, setup and mean
action latency weight tasks equally; p95 pools the 200-step samples across tasks,
and graph nodes are averaged across tasks. The method table averages these
statistics, including p95, equally over environments **within each seed**.
Every cell reports mean ± a two-sided Student's t 95% confidence-interval
half-width across exactly five seed values (four degrees of freedom).
Setup repeats, rollout steps, tasks, and environments are not independent seeds.
The analysis `--methods` option
controls the second table; the first always includes Goal-Zero. Its
`--results-root` defaults to `<root>/results/timing/`.
