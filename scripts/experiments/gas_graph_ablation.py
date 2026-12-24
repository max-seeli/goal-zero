"""Paired Goal Zero graph ablation on frozen GAS AntMaze Giant Stitch checkpoints."""

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from metamotivo.agents.gas.model import GASModel
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.envs.maze_custom import ANTMAZE_REWARD_TASKS
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig, GoalZeroEvaluationProblem
from metamotivo.goal_zero import (
    TemporalDenseGraphConfig,
    UniformDenseGraphConfig,
    UniformLocalGraphConfig,
    build_graph,
    symmetric_step_distances,
)
from metamotivo.nn_models import eval_mode
from scripts.experiments.profiles import CHECKPOINTS
from scripts.utils.experiment_paths import results_root
from scripts.utils.launcher_utils import SlurmStage, submit_slurm_pipeline, write_json

DATASET = "antmaze-giant-stitch-v0"
VARIANTS = ("temporal_local", "uniform_local", "uniform_dense", "temporal_dense")
MODULE = "scripts.experiments.gas_graph_ablation"


def build_manifest(
    run_dirs,
    root,
    steps=CHECKPOINTS,
    episodes=50,
    te_threshold=0.9,
    bandwidth=1.0,
    primitive_discount=0.995,
    planner_mode="temporal_constant",
):
    runs = []
    for directory in run_dirs:
        directory = Path(directory).resolve()
        saved = json.loads((directory / "config.json").read_text())
        if saved["agent"]["name"] != "GASAgent" or saved["data"]["domain"] != DATASET:
            raise ValueError(f"Expected a GAS run trained on {DATASET}: {directory}")
        data = OGBenchDataConfig.model_validate(saved["data"])
        if data.obs_type != "state" or data.load_n_episodes is not None:
            raise ValueError("The ablation requires the full state dataset (load_n_episodes=None)")
        evaluation_seed = saved["seed"] * 10_000 + 5_000
        config = GoalZeroEvalConfig(
            env={**saved["env"], "seed": evaluation_seed},
            tasks=list(ANTMAZE_REWARD_TASKS["giant"]),
            num_episodes=episodes,
            reward_shift=1.0,
            graph={"name": "temporal_local", "horizon": saved["agent"]["train"]["horizon"], "te_threshold": te_threshold},
            planner={"mode": planner_mode, "primitive_discount": primitive_discount},
            reward_model={"bandwidth": bandwidth},
        )
        if config.env.domain != DATASET or config.planner.mode == "one_step":
            raise ValueError("Expected Giant Stitch evaluation with distance-dependent discounting")
        runs.append(
            {
                "directory": str(directory),
                "seed": saved["seed"],
                "data": data.model_dump(),
                "batch_size": saved["agent"]["train"]["batch_size"],
                "evaluation": config.model_dump(),
            }
        )
    if not runs or len({run["seed"] for run in runs}) != len(runs):
        raise ValueError("Supply one GAS training run per distinct seed")
    if not steps or any(step <= 0 for step in steps) or len(set(steps)) != len(steps):
        raise ValueError("Checkpoint steps must be positive and unique")
    jobs = []
    for index, run in enumerate(runs):
        for step in steps:
            checkpoint = Path(run["directory"]) / "checkpoints" / "policy" / f"step_{step}" / "model"
            if not checkpoint.is_dir():
                raise FileNotFoundError(checkpoint)
            jobs.append({"run": index, "step": step, "checkpoint": str(checkpoint)})
    return {
        "dataset": DATASET,
        "root": str(Path(root).resolve()),
        "variants": list(VARIANTS),
        "steps": list(steps),
        "runs": runs,
        "jobs": jobs,
    }


def dense_problem(problem):
    graph = problem.offline_graph
    return replace(
        problem,
        offline_graph=replace(
            graph,
            adjacency=~np.eye(len(graph.nodes), dtype=bool),
            diagnostics={
                **graph.diagnostics,
                "bridge_edges": torch.empty((0, 2), dtype=torch.long),
                "bridge_distances": torch.empty((0, 2), dtype=torch.float64),
            },
        ),
    )


def paired_problems(model, replay, config):
    """Share reward examples, match node counts, and reuse nodes across edge masks."""
    temporal = config.build().prepare_problem(model, replay)
    common = dict(
        num_states=len(temporal.offline_nodes),
        # Keep graph sampling independent of the reward-example RNG stream.
        seed=config.env.seed + 1,
        horizon=config.graph.horizon,
        pair_batch_size=config.graph.pair_batch_size,
        max_dense_bytes=config.graph.max_dense_bytes,
    )
    local_config = UniformLocalGraphConfig(**common)
    local_graph = build_graph(model, replay, local_config, config.representation_batch_size)
    local = GoalZeroEvaluationProblem(
        local_graph,
        temporal.reward_examples,
        temporal.reward_states,
        symmetric_step_distances(model, local_graph.states, temporal.reward_states, config.reward_model.distance_batch_size),
    )
    temporal_dense_config = TemporalDenseGraphConfig(**config.graph.model_dump(exclude={"name"}))
    return (
        (config, temporal),
        (config.model_copy(update={"graph": local_config}), local),
        (config.model_copy(update={"graph": UniformDenseGraphConfig(**common)}), dense_problem(local)),
        (config.model_copy(update={"graph": temporal_dense_config}), dense_problem(temporal)),
    )


def result_path(manifest, item):
    return Path(manifest["root"]) / "results" / f"run_{item['run']}_step_{item['step']}.json"


@torch.no_grad()
def run_worker(manifest, index):
    item = manifest["jobs"][index]
    run = manifest["runs"][item["run"]]
    config = GoalZeroEvalConfig.model_validate_json(json.dumps(run["evaluation"]))
    model = GASModel.load(item["checkpoint"], device="cuda")
    data = OGBenchDataConfig.model_validate(run["data"])
    replay = data.build("cpu", run["batch_size"], config.env.frame_stack)
    results = {}
    with eval_mode(model):
        for candidate, problem in paired_problems(model, replay, config):
            name = candidate.graph.name
            print(f"Evaluating {name}: seed={run['seed']} step={item['step']} nodes={len(problem.offline_nodes)}", flush=True)
            metrics, _ = candidate.build().run(
                timestep=item["step"],
                agent_or_model=model,
                replay_buffer=replay,
                logger=None,
                prepared_problem=problem,
            )
            task_ids = [candidate.env.task_id(task) for task in candidate.tasks]
            if set(metrics) != set(task_ids):
                raise ValueError(f"Unexpected tasks for {name}: {set(metrics)}")
            scores = {task: statistics.mean(metrics[task]["reward"]) for task in task_ids}
            graph = problem.offline_graph
            results[name] = {
                "evaluation": candidate.model_dump(),
                "metric": "reward",
                "tasks": metrics,
                "task_scores": scores,
                "score": statistics.mean(scores.values()),
                "graph": {
                    "num_nodes": len(graph.nodes),
                    "num_edges": int(graph.adjacency.sum()),
                    "bridge_count": len(graph.diagnostics["bridge_edges"]),
                    "representative_indices": graph.diagnostics["representative_indices"].tolist(),
                },
            }
    write_json(result_path(manifest, item), {**item, "seed": run["seed"], "variants": results})


def report(manifest):
    # Average checkpoints within each training seed before estimating variability.
    observations = {name: {} for name in VARIANTS}
    for item in manifest["jobs"]:
        result = json.loads(result_path(manifest, item).read_text())
        if any(result[key] != value for key, value in item.items()) or set(result["variants"]) != set(VARIANTS):
            raise ValueError(f"Mismatched ablation result: {result_path(manifest, item)}")
        seed = str(manifest["runs"][item["run"]]["seed"])
        expected = {task["task_id"] for task in manifest["runs"][item["run"]]["evaluation"]["tasks"]}
        for name, entry in result["variants"].items():
            if set(entry["task_scores"]) != expected:
                raise ValueError(f"Incomplete task scores for {name}, seed {seed}")
            for task, score in entry["task_scores"].items():
                observations[name].setdefault(seed, {}).setdefault(task, []).append(score)
    summary = {}
    for name, seeds in observations.items():
        per_seed = {seed: {task: statistics.mean(scores) for task, scores in tasks.items()} for seed, tasks in seeds.items()}
        seed_means = {seed: statistics.mean(tasks.values()) for seed, tasks in per_seed.items()}
        task_means = {task: statistics.mean(tasks[task] for tasks in per_seed.values()) for task in next(iter(per_seed.values()))}
        summary[name] = {
            "metric": "reward",
            "task_means": task_means,
            "mean": statistics.mean(seed_means.values()),
            "seed_task_means": per_seed,
            "seed_means": seed_means,
            "seed_std": statistics.stdev(seed_means.values()) if len(seed_means) > 1 else None,
        }
    comparisons = {}
    for source, target in (
        ("temporal_local", "uniform_local"),
        ("uniform_local", "uniform_dense"),
        ("temporal_local", "temporal_dense"),
        ("temporal_dense", "uniform_dense"),
    ):
        deltas = {seed: summary[target]["seed_means"][seed] - value for seed, value in summary[source]["seed_means"].items()}
        comparisons[f"{target}_minus_{source}"] = {
            "seed_deltas": deltas,
            "mean": statistics.mean(deltas.values()),
            "seed_std": statistics.stdev(deltas.values()) if len(deltas) > 1 else None,
            "task_deltas": {task: summary[target]["task_means"][task] - value for task, value in summary[source]["task_means"].items()},
        }
    result = {"dataset": DATASET, "variants": summary, "paired_differences": comparisons}
    write_json(Path(manifest["root"]) / "report.json", result)
    return result


def submit(manifest):
    path = str(Path(manifest["root"]) / "manifest.json")
    return submit_slurm_pipeline(
        manifest,
        {
            "evaluate": SlurmStage(
                "evaluate",
                ["-m", MODULE, "worker", "--manifest", path, "--stage", "evaluate", "--index"],
                array_size=len(manifest["jobs"]),
            ),
            "report": SlurmStage("report", ["-m", MODULE, "report", "--manifest", path]),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--run-dir", type=Path, nargs="+", required=True, help="Saved GAS training runs, one per seed")
    launch.add_argument("--output-root", type=Path, default=results_root() / "goal-zero-gas-graph-ablation")
    launch.add_argument("--steps", type=int, nargs="+", default=list(CHECKPOINTS))
    launch.add_argument("--episodes", type=int, default=50)
    launch.add_argument("--te-threshold", type=float, default=0.9)
    launch.add_argument("--bandwidth", type=float, default=1.0)
    launch.add_argument("--primitive-discount", type=float, default=0.995)
    launch.add_argument("--planner-mode", choices=("temporal_constant", "temporal_interpolated"), default="temporal_constant")
    launch.add_argument("--dry-run", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("--manifest", type=Path, required=True)
    worker.add_argument("--stage", choices=("evaluate",), required=True)
    worker.add_argument("--index", type=int, required=True)
    summary = sub.add_parser("report")
    summary.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch":
        manifest = build_manifest(
            args.run_dir,
            args.output_root,
            args.steps,
            args.episodes,
            args.te_threshold,
            args.bandwidth,
            args.primitive_discount,
            args.planner_mode,
        )
        print(json.dumps(manifest if args.dry_run else submit(manifest), indent=2))
    else:
        manifest = json.loads(args.manifest.read_text())
        if args.command == "worker":
            run_worker(manifest, args.index)
        else:
            print(json.dumps(report(manifest), indent=2))


if __name__ == "__main__":
    main()
