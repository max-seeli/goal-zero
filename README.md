# Goal-Zero

PyTorch implementation of **Goal-Zero**, which adapts pretrained goal-conditioned policies to reward-defined tasks through graph planning. Goal-Zero builds a graph from offline replay using learned temporal distances, estimates task rewards from labeled replay examples, and solves a discounted planning problem to select goals for the frozen policy.

The implementation supports **GAS, CRL, and MQE** backbones. Experiments compare Goal-Zero with native goal-conditioned policies and reward-inference baselines including HILP, FB, TD-JEPA, and FB pi-Switch on [OGBench](https://github.com/seohongpark/ogbench). Goal-Zero evaluation currently uses state observations.

## Installation

Use Python 3.11 and [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv sync --locked
```

This creates the local `.venv`. Run commands with `uv run` from the repository root. The experiment profiles use CUDA, and the campaign launcher submits jobs through Slurm.

## Data and storage

Copy the storage configuration template:

```bash
cp .env.example .env
```

Set `GOAL_ZERO_ROOT` in `.env` to the directory that will contain `data/` and `results/`. The default, `.`, uses the checkout. Relative paths resolve from the checkout; exported environment variables take precedence over `.env`. For Slurm runs, choose storage accessible from both login and compute nodes. Set `GOAL_ZERO_SLURM_EXCLUDE` to a comma-separated list of nodes to exclude when needed.

Download and process the experiment datasets:

```bash
./setup.sh
```

| Environment | Dataset |
| --- | --- |
| AntMaze Medium | `antmaze-medium-stitch-v0` |
| AntMaze Large | `antmaze-large-stitch-v0` |
| AntMaze Giant | `antmaze-giant-stitch-v0` |
| HumanoidMaze Large | `humanoidmaze-large-stitch-v0` |
| Scene | `scene-play-v0` |

Raw downloads use OGBench's cache. Processed episodes are written to `<root>/data/<dataset>/buffer/`. Pass `--dataset-path` to `./setup.sh` to use a different raw dataset directory, or `--output-folder` to change the processed data root.

To prepare a single dataset:

```bash
uv run python -m scripts.data_processing.ogbench.extract_all \
  --datasets antmaze-large-stitch-v0
```

## Training and evaluation

Preview a GAS campaign evaluating Goal-Zero on custom reward tasks:

```bash
uv run python -m scripts.experiments.workflow launch gas \
  --dataset antmaze-large-stitch-v0 \
  --modes goal_zero_custom --dry-run
```

Remove `--dry-run` to submit the campaign to Slurm. Replace `gas` with `crl` or `mqe` to use another Goal-Zero backbone. Use `goal_zero_native` for native goal-reaching tasks or `goal_conditioned` for the backbone's native goal-conditioned evaluation.

The workflow has three stages:

1. **Train:** sweep training configurations with seeds 0–2.
2. **Select:** evaluate training and planning configurations across saved checkpoints and select a configuration separately for each evaluation mode.
3. **Confirm:** retrain the selected configuration with seeds 3–7 and report performance across those seeds.

Results default to `<root>/results/goal-zero-launches/<method>/<dataset>/`. Each campaign contains shared training outputs and separate evaluation directories with manifests, selected settings, episode metrics, and reports. Use `--output-root` to change the campaign directory.

To preview or submit the full experiment suite:

```bash
./run_all.sh --dry-run
./run_all.sh
```

See [Experiments](docs/experiments.md) for the grids, evaluation modes, checkpoint schedules, selection procedure, return normalization, and confidence intervals.

## Code structure

| Path | Contents |
| --- | --- |
| [`metamotivo/goal_zero/`](metamotivo/goal_zero/) | Backbone interface, discretization, graph construction, reward regression, planning, and goal selection |
| [`metamotivo/agents/`](metamotivo/agents/) | Goal-conditioned backbones and baseline agents |
| [`metamotivo/evaluations/`](metamotivo/evaluations/) | Goal-Zero, goal-conditioned, and reward-inference evaluation |
| [`metamotivo/envs/`](metamotivo/envs/) | OGBench integration and custom reward tasks |
| [`metamotivo/exploration/`](metamotivo/exploration/) | Frank–Wolfe optimization and exploration execution |
| [`scripts/experiments/`](scripts/experiments/) | Experiment grids, Slurm orchestration, ablations, and reporting |
| [`scripts/analysis/`](scripts/analysis/) | Figures and tables |
| [`tests/`](tests/) | Algorithm, evaluation, and workflow tests |

## Development

```bash
uv run pytest -q
make check-style
```

## Acknowledgements and license

This repository is a modified version of [TD-JEPA](https://github.com/facebookresearch/td_jepa), which builds on [Meta Motivo](https://github.com/facebookresearch/metamotivo). Goal-Zero adds graph planning, reward adaptation, exploration, custom tasks, and experiment workflows, retaining the `metamotivo` Python namespace and upstream copyright notices.

Original Goal-Zero contributions and modifications are licensed under [CC BY-NC 4.0](LICENSE), unless otherwise stated. Inherited TD-JEPA and Meta Motivo material remains under its existing CC BY-NC 4.0 terms. Copyright remains with the respective rights holders.

Upstream portions of GAS, MQE, CRL, FB pi-Switch, DrQ-v2, and the OGBench maze layouts have MIT notices preserved in [Third-party notices](THIRD_PARTY_NOTICES.md). These notices do not replace the terms for inherited CC BY-NC material or Goal-Zero contributions. See the notices for file scope, source revisions, and modification details.
