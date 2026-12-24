"""Measure selected zero-shot checkpoints without retraining."""

import argparse
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig, _reported_success
from metamotivo.evaluations.reward_examples import sample_reward_examples
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig
from metamotivo.goal_zero import load_goal_zero_backend
from metamotivo.nn_models import eval_mode
from metamotivo.utils import set_seed_everywhere
from scripts.experiments.profiles import FINAL_SEEDS, training_checkpoints
from scripts.experiments.workflow import MODEL_TYPES, checkpoint_path, evaluation_config, train_config_for
from scripts.utils.experiment_paths import REPO_ROOT, local_setting, results_root
from scripts.utils.launcher_utils import SLURM_RESOURCES, _sbatch, write_json

MODULE = "scripts.experiments.benchmark_goal_zero"
DATASETS = ("antmaze-large-stitch-v0", "humanoidmaze-large-stitch-v0", "scene-play-v0")
METHODS = ("gas", "hilp", "fb", "td_jepa", "fb_pi_switch")


def evaluation_mode(method):
    return "goal_zero_custom" if method == "gas" else "reward_inference_custom"


def timed(device, function):
    """Wall time including transfers and completed GPU work."""
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    value = function()
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return value, perf_counter() - start


def summarize(seconds):
    values = np.asarray(seconds) * 1000
    return {
        "count": len(values),
        "mean_ms": float(values.mean()),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples_ms": values.tolist(),
    }


@torch.no_grad()
def benchmark_actions(model, controller, env, seed, warmup, samples, context=None):
    """Time the evaluation control loop, excluding env.reset/step and warmup."""
    set_seed_everywhere(seed)
    observation, _ = env.reset(seed=seed)
    remaining = 0
    decision = None
    all_times, replanning_times, actor_times = [], [], []
    for index in range(warmup + samples):
        replan = controller is not None and remaining == 0

        def action():
            nonlocal decision
            if replan:
                decision = controller.plan(torch.as_tensor(observation, dtype=torch.float32))
            obs = torch.as_tensor(observation, device=model.device, dtype=torch.float32).unsqueeze(0)
            output = model.act_goal(obs, decision.goal, mean=True) if controller is not None else model.act(obs, context, mean=True)
            return output.cpu().numpy()[0]

        output, elapsed = timed(model.device, action)
        if index >= warmup:
            all_times.append(elapsed)
            (replanning_times if replan else actor_times).append(elapsed)
        if controller is not None:
            remaining = (controller.execution.low_level_steps if replan else remaining) - 1
        observation, _, terminated, truncated, info = env.step(output)
        if terminated or truncated or _reported_success(info):
            observation, _ = env.reset(seed=seed + index + 1)
            remaining = 0
    return {
        "all_actions": summarize(all_times),
        "actions_with_planning": summarize(replanning_times) if replanning_times else None,
        "actions_without_planning": summarize(actor_times) if actor_times else None,
    }


def build_manifest(source_root, root):
    source_root = source_root.resolve()
    source = json.loads((source_root / "manifest.json").read_text())
    selected = json.loads((source_root / "selected.json").read_text())
    step = training_checkpoints(source["method"])[-1]
    jobs = []
    for seed in FINAL_SEEDS:
        config = train_config_for(source, selected["train"], seed, "confirmation")
        evaluation = evaluation_config(source, config, source["planning"][selected["planning"]], seed, 1, True)
        checkpoint = checkpoint_path(config, step)
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        jobs.append(
            {
                "seed": seed,
                "step": step,
                "checkpoint": str(checkpoint),
                "model_name": config.agent.model.name,
                "data": config.data.model_dump(),
                "batch_size": config.agent.train.batch_size,
                "evaluation": evaluation.model_dump(),
            }
        )
    return {
        "root": str(root.resolve()),
        "source_root": str(source_root),
        "method": source["method"],
        "selected": selected,
        "setup_repeats": 5,
        "warmup_actions": 20,
        "action_samples": 200,
        "threads": 8,
        "jobs": jobs,
    }


@torch.no_grad()
def run_worker(manifest, index, device="cuda"):
    from metamotivo.data_loading.ogbench import OGBenchDataConfig

    item = manifest["jobs"][index]
    torch.set_num_threads(manifest["threads"])
    set_seed_everywhere(item["seed"])
    goal_zero = item["evaluation"]["name"] == "goal_zero_eval"
    config_type = GoalZeroEvalConfig if goal_zero else RewardInferenceEvalConfig
    config = config_type.model_validate_json(json.dumps(item["evaluation"]))
    evaluation = config.build()

    def load():
        if goal_zero:
            return load_goal_zero_backend(item["checkpoint"], device=device)
        return MODEL_TYPES[item["model_name"]].load(item["checkpoint"], device=device)

    model, load_seconds = timed(device, load)
    replay, replay_seconds = timed(
        device, lambda: OGBenchDataConfig.model_validate(item["data"]).build("cpu", item["batch_size"], config.env.frame_stack)
    )
    tasks = {}
    with eval_mode(model):

        def prepare_problem():
            if goal_zero:
                return evaluation.prepare_problem(model, replay).to(device)
            return sample_reward_examples(replay, config.num_reward_examples, config.env.seed)

        problem, preparation_seconds = timed(device, prepare_problem)
        for task in config.tasks:
            task_id = config.env.task_id(task)
            print(f"Benchmarking {task_id}", flush=True)
            # Warm up task setup once before the repeated measurements.
            task_state = evaluation.prepare_task(model, problem, task)
            setup_seconds = []
            for _ in range(manifest["setup_repeats"]):
                task_state, elapsed = timed(device, lambda: evaluation.prepare_task(model, problem, task))
                setup_seconds.append(elapsed)
            env = config.env.evaluation_task(task)
            try:
                latency = benchmark_actions(
                    model,
                    task_state if goal_zero else None,
                    env,
                    config.env.seed,
                    manifest["warmup_actions"],
                    manifest["action_samples"],
                    context=None if goal_zero else task_state,
                )
            finally:
                env.close()
            tasks[task_id] = {
                "setup": summarize(setup_seconds),
                "latency": latency,
                "graph_num_nodes": len(task_state.offline_graph.nodes) if goal_zero else None,
                "graph_num_edges": int(task_state.offline_graph.adjacency.sum()) if goal_zero else None,
                "value_iterations": task_state.offline_solution.iterations if goal_zero else None,
            }
    result = {
        "seed": item["seed"],
        "step": item["step"],
        "checkpoint": item["checkpoint"],
        "source_root": manifest["source_root"],
        "selected": manifest["selected"],
        "evaluation": config.model_dump(),
        "hardware": {
            "hostname": platform.node(),
            "cpu": platform.processor(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "threads": torch.get_num_threads(),
        },
        "protocol": {
            "setup_repeats": manifest["setup_repeats"],
            "setup_warmup_repeats": 1,
            "warmup_actions": manifest["warmup_actions"],
            "action_samples": manifest["action_samples"],
            "timing": "Synchronized wall clock; batch size 1; env reset/step excluded from action latency",
            "setup": (
                "Reward labelling, reward inference, optional graph extension, and controller/MDP construction"
                if goal_zero
                else "Reward labelling, transfers, and task-context inference"
            ),
        },
        "shared_seconds": {
            "checkpoint_load": load_seconds,
            "replay_load": replay_seconds,
            "problem_preparation": preparation_seconds,
        },
        "tasks": tasks,
    }
    path = Path(manifest["root"]) / f"seed_{item['seed']}_step_{item['step']}.json"
    write_json(path, result)
    print(path, flush=True)
    return result


def method_manifests(source_root, output_root, methods=METHODS):
    """One job per method, with datasets and five confirmation seeds in order."""
    return [
        {
            "root": str((output_root / method).resolve()),
            "method": method,
            "datasets": [
                build_manifest(
                    source_root / method / dataset / "evaluation" / evaluation_mode(method),
                    output_root / method / dataset / evaluation_mode(method),
                )
                for dataset in DATASETS
            ],
        }
        for method in methods
    ]


def submit(manifest):
    root = Path(manifest["root"])
    path = root / "manifest.json"
    write_json(path, manifest)
    (root / "logs").mkdir(exist_ok=True)
    options = [
        *(arg for arg in SLURM_RESOURCES if not arg.startswith("--gpus=")),
        "--gpus=rtx_4090:1",
        f"--job-name=timing-{manifest['method']}",
        f"--chdir={REPO_ROOT}",
        f"--output={root / 'logs' / '%j.out'}",
        f"--error={root / 'logs' / '%j.err'}",
    ]
    excluded = local_setting("GOAL_ZERO_SLURM_EXCLUDE")
    if excluded:
        options.append(f"--exclude={excluded}")
    job = _sbatch(options, shlex.join(["uv", "run", "python", "-m", MODULE, "worker", "--manifest", str(path)]))
    write_json(root / "jobs.json", {"benchmark": job})
    return job


def run_method(path):
    if "RTX 4090" not in torch.cuda.get_device_name():
        raise RuntimeError("Timing experiments require an RTX 4090")
    manifest = json.loads(path.read_text())
    for dataset_index, dataset in enumerate(manifest["datasets"]):
        for seed_index in range(len(dataset["jobs"])):
            # Isolate replay/model allocations while remaining inside this method's Slurm job.
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    MODULE,
                    "seed-worker",
                    "--manifest",
                    str(path),
                    "--dataset-index",
                    str(dataset_index),
                    "--seed-index",
                    str(seed_index),
                ],
                check=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch", help="Submit one RTX 4090 job per method")
    launch.add_argument("--source-root", type=Path, default=results_root() / "goal-zero-launches")
    launch.add_argument("--output-root", type=Path, default=results_root() / "timing")
    launch.add_argument("--methods", choices=METHODS, nargs="+", default=list(METHODS))
    launch.add_argument("--dry-run", action="store_true")
    for name in ("worker", "seed-worker"):
        worker = sub.add_parser(name)
        worker.add_argument("--manifest", type=Path, required=True)
        if name == "seed-worker":
            worker.add_argument("--dataset-index", type=int, required=True)
            worker.add_argument("--seed-index", type=int, required=True)
    args = parser.parse_args()
    if args.command == "worker":
        run_method(args.manifest)
    elif args.command == "seed-worker":
        manifest = json.loads(args.manifest.read_text())
        run_worker(manifest["datasets"][args.dataset_index], args.seed_index)
    else:
        manifests = method_manifests(args.source_root, args.output_root, args.methods)
        print(json.dumps(manifests if args.dry_run else {m["method"]: submit(m) for m in manifests}, indent=2))


if __name__ == "__main__":
    main()
