"""Launch shared training and independent evaluation pipelines on Slurm."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

from metamotivo.agents.crl.model import CRLModel
from metamotivo.agents.fb.flow_bc.model import FBFlowBCModel
from metamotivo.agents.fb.model import FBModel
from metamotivo.agents.fb_pi_switch.model import FBPiSwitchModel
from metamotivo.agents.gas.graph import GASRadiusGraphConfig, GASTEDiscretizerConfig
from metamotivo.agents.gas.model import GASModel
from metamotivo.agents.hilp.flow_bc.model import HilpFlowBCModel
from metamotivo.agents.hilp.model import HilpModel
from metamotivo.agents.mqe.model import MQEModel
from metamotivo.agents.td_jepa.flow_bc.model import TDJEPAFlowBCModel
from metamotivo.agents.td_jepa.model import TDJEPAModel
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig
from scripts.experiments.profiles import (
    FINAL_SEEDS,
    SCREEN_SEEDS,
    apply_overrides,
    evaluation_modes,
    make_train_config,
    training_checkpoints,
)
from scripts.experiments.reporting import report_task
from scripts.utils.experiment_paths import data_root, results_root
from scripts.utils.launcher_utils import SLURM_ARRAY_SIZE, SlurmStage, submit_slurm_pipeline, write_json

GRID_DIR = Path(__file__).parent / "grids"
MODEL_TYPES = {
    "FBPiSwitchModel": FBPiSwitchModel,
    "HilpModel": HilpModel,
    "HilpFlowBCModel": HilpFlowBCModel,
    "FBModel": FBModel,
    "FBFlowBCModel": FBFlowBCModel,
    "TDJEPAModel": TDJEPAModel,
    "TDJEPAFlowBCModel": TDJEPAFlowBCModel,
    "MQEModel": MQEModel,
    "GASModel": GASModel,
    "CRLModel": CRLModel,
}


def combinations(grid: dict) -> list[dict]:
    if not grid:
        return [{}]
    if any(not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("Every grid axis must contain at least one value")
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def evaluation_config(manifest: dict, train_config, planning: dict, seed: int, episodes: int, final: bool = False):
    mode = manifest["mode"]
    env = train_config.env.model_dump()
    env["seed"] = seed * 10_000 + (5_000 if final else 0)
    tasks = evaluation_modes(manifest["method"], manifest["dataset"])[mode.removesuffix("_heuristic")]
    if "_custom" in mode and "custom_tasks" in manifest:
        tasks = manifest["custom_tasks"]
    if mode.startswith("reward_inference"):
        return RewardInferenceEvalConfig(env=env, tasks=tasks, num_episodes=episodes, reward_shift=manifest["reward_shift"])
    if mode in {"goal_conditioned", "goal_conditioned_custom"}:
        search = manifest["method"] == "gas"
        discretizer, graph = None, None
        if search:
            work_dir = Path(train_config.work_dir)
            cache_dir = work_dir / "gas_graph_cache"
            if not final:
                run_dir = work_dir.relative_to(manifest["training_root"])
                cache_dir = Path(manifest["root"]) / "screening" / run_dir / "gas_graph_cache"
            horizon = train_config.agent.train.horizon
            discretizer = GASTEDiscretizerConfig(
                horizon=horizon,
                te_threshold=train_config.agent.train.te_threshold,
                cache_dir=str(cache_dir),
            )
            graph = GASRadiusGraphConfig(horizon=horizon)
        return GoalConditionedEvalConfig(
            env=env,
            tasks=tasks,
            num_episodes=episodes,
            name_in_logs=mode,
            goal_source="max_reward_example" if mode == "goal_conditioned_custom" else "environment",
            search=search,
            discretizer=discretizer,
            graph=graph,
        )
    base = {
        "env": env,
        "tasks": tasks,
        "num_episodes": episodes,
        "reward_shift": manifest["reward_shift"],
        "graph": {"name": "temporal_local", "horizon": 8, "te_threshold": 0.9},
        "planner": {"mode": "temporal_constant"},
        "reward_model": {"bandwidth": 4.0},
    }
    result = apply_overrides(base, planning)
    if manifest["method"] == "gas":
        if "graph.horizon" in planning:
            raise ValueError("GAS planning horizon must equal its training horizon")
        result["graph"]["horizon"] = train_config.agent.train.horizon
    return GoalZeroEvalConfig.model_validate(result)


def build_manifest(method: str, dataset: str, grid: dict, root: Path, modes: list[str] | None = None) -> dict:
    root = root.resolve()
    training = grid["training"][method]
    dataset_fixed = grid.get("dataset_overrides", {}).get(dataset, {}).get(method, {})
    fixed = {"data.dataset_root": str(data_root()), **training.get("fixed", {}), **dataset_fixed}
    train_overrides = [{**fixed, **trial} for trial in combinations(training.get("grid", {}))]
    planning = combinations(grid.get("planning", {}).get(method, {}))
    available_modes = evaluation_modes(method, dataset)
    unknown = set(modes or ()) - available_modes.keys()
    if unknown:
        raise ValueError(f"Unsupported evaluation modes for {method} on {dataset}: {', '.join(sorted(unknown))}")
    common = {
        "method": method,
        "dataset": dataset,
        "trials": train_overrides,
        "checkpoints": list(training_checkpoints(method)),
        "screen_seeds": list(SCREEN_SEEDS),
    }
    training_root = root / "training"
    training_manifest = {
        **common,
        "root": str(training_root),
        "train": [{"train": index, "seed": seed} for index in range(len(train_overrides)) for seed in SCREEN_SEEDS],
    }
    configs = [train_config_for(training_manifest, index, SCREEN_SEEDS[0], "training") for index in range(len(train_overrides))]
    evaluations = {}
    for mode in available_modes:
        if modes is not None and mode not in modes:
            continue
        mode_planning = planning if mode.startswith("goal_zero") else [{}]
        manifest = {
            **common,
            "root": str(root / "evaluation" / mode),
            "training_root": str(training_root),
            "mode": mode,
            "reward_shift": grid["reward_shift"],
            "planning": mode_planning,
            "final_seeds": list(FINAL_SEEDS),
            "screening": [
                {"train": index, "planning": plan_index, "seed": seed}
                for index in range(len(train_overrides))
                for plan_index in range(len(mode_planning))
                for seed in SCREEN_SEEDS
            ],
            "confirmation": [{"seed": seed} for seed in FINAL_SEEDS],
        }
        for config in configs:
            for values in mode_planning:
                evaluation_config(manifest, config, values, SCREEN_SEEDS[0], 30)
        evaluations[mode] = manifest
    return {"method": method, "dataset": dataset, "root": str(root), "training": training_manifest, "evaluation": evaluations}


def training_run_dir(root: Path, train_index: int, seed: int) -> Path:
    return root / f"train_{train_index}" / f"seed_{seed}"


def train_config_for(manifest: dict, train_index: int, seed: int, stage: str):
    if stage == "training":
        path = training_run_dir(Path(manifest.get("training_root", manifest["root"])), train_index, seed)
    else:
        path = Path(manifest["root"]) / "confirmation" / f"seed_{seed}"
    overrides = {**manifest["trials"][train_index], "evaluation": None}
    return make_train_config(manifest["method"], manifest["dataset"], overrides, seed, str(path))


def checkpoint_path(config, step: int) -> Path:
    stage = "policy" if config.agent.name == "GASAgent" else "train"
    return Path(config.work_dir) / "checkpoints" / stage / f"step_{step}" / "model"


def result_path(manifest: dict, stage: str, item: dict) -> Path:
    root = Path(manifest["root"])
    if stage == "screening":
        return root / stage / "results" / f"t{item['train']}_p{item['planning']}_s{item['seed']}.json"
    return root / stage / "results" / f"s{item['seed']}.json"


def evaluate_checkpoint(
    manifest: dict,
    config,
    planning: dict,
    seed: int,
    step: int,
    episodes: int,
    final=False,
    replay_buffer=None,
) -> dict:
    checkpoint = checkpoint_path(config, step)
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    model_name = config.agent.model.name
    model = MODEL_TYPES[model_name].load(str(checkpoint), device="cuda")
    replay = replay_buffer if replay_buffer is not None else config.data.build("cpu", config.agent.train.batch_size, config.env.frame_stack)
    evaluation = evaluation_config(manifest, config, planning, seed, episodes, final)
    metrics, _ = evaluation.build().run(timestep=step, agent_or_model=model, replay_buffer=replay, logger=None)
    task_ids = [config.env.task_id(task) for task in evaluation.tasks]
    if set(metrics) != set(task_ids):
        raise ValueError(f"Evaluation returned {set(metrics)}, expected {set(task_ids)}")
    mode = manifest["mode"]
    metric_name = "reward" if "_custom" in mode else "success"
    task_scores = {task: statistics.mean(metrics[task][metric_name]) for task in task_ids}
    return {
        "mode": mode,
        "seed": seed,
        "step": step,
        "checkpoint": str(checkpoint),
        "metric": metric_name,
        "task_scores": task_scores,
        "score": statistics.mean(task_scores.values()),
        "tasks": metrics,
    }


def run_worker(manifest: dict, stage: str, index: int):
    item = manifest[stage][index]
    seed = item["seed"]
    if stage == "train":
        config = train_config_for(manifest, item["train"], seed, "training")
        config.build().train()
        (Path(config.work_dir) / "completed").touch()
        return

    final = stage == "confirmation"
    if final:
        winner = json.loads((Path(manifest["root"]) / "selected.json").read_text())
        config = train_config_for(manifest, winner["train"], seed, "confirmation")
        config.build().train()
        item = {**item, "selected": winner}
        plan_index = winner["planning"]
    else:
        config = train_config_for(manifest, item["train"], seed, "training")
        plan_index = item["planning"]
    planning = manifest["planning"][plan_index]
    replay = config.data.build("cpu", config.agent.train.batch_size, config.env.frame_stack)
    results = [
        evaluate_checkpoint(manifest, config, planning, seed, step, 50 if final else 30, final, replay) for step in manifest["checkpoints"]
    ]
    write_json(result_path(manifest, stage, item), {**item, "checkpoints": results})


def select_winners(manifest: dict) -> dict:
    candidates = []
    for train_index in range(len(manifest["trials"])):
        for plan_index in range(len(manifest["planning"])):
            seed_scores = []
            for seed in manifest["screen_seeds"]:
                item = {"train": train_index, "planning": plan_index, "seed": seed}
                path = result_path(manifest, "screening", item)
                result = json.loads(path.read_text())
                if (
                    any(result[key] != value for key, value in item.items())
                    or [entry["step"] for entry in result["checkpoints"]] != manifest["checkpoints"]
                ):
                    raise ValueError(f"Mismatched screening result: {path}")
                checkpoint_scores = [statistics.mean(entry["task_scores"].values()) for entry in result["checkpoints"]]
                seed_scores.append(statistics.mean(checkpoint_scores))
            candidates.append(
                {"train": train_index, "planning": plan_index, "score": statistics.mean(seed_scores), "seed_scores": seed_scores}
            )
    winner = max(candidates, key=lambda candidate: candidate["score"])
    write_json(Path(manifest["root"]) / "selected.json", winner)
    return winner


def report(manifest: dict) -> dict:
    winner = json.loads((Path(manifest["root"]) / "selected.json").read_text())
    mode = manifest["mode"]
    custom = "_custom" in mode
    first_seed = manifest["final_seeds"][0]
    config = train_config_for(manifest, winner["train"], first_seed, "confirmation")
    planning = manifest["planning"][winner["planning"]]
    evaluation = evaluation_config(manifest, config, planning, first_seed, 50, final=True)
    tasks = {config.env.task_id(task): task for task in evaluation.tasks}
    per_task = {task_id: {} for task_id in tasks}
    for seed in manifest["final_seeds"]:
        path = result_path(manifest, "confirmation", {"seed": seed})
        result = json.loads(path.read_text())
        checkpoints = result["checkpoints"]
        if (
            result["seed"] != seed
            or result["selected"] != winner
            or [entry["step"] for entry in checkpoints] != manifest["checkpoints"]
            or any(set(entry["tasks"]) != tasks.keys() for entry in checkpoints)
        ):
            raise ValueError(f"Mismatched confirmation result: {path}")
        for task_id, scores in per_task.items():
            scores[seed] = {entry["step"]: entry["tasks"][task_id] for entry in checkpoints}

    task_summaries = {}
    for task_id, task in tasks.items():
        if custom:
            env = evaluation.env.evaluation_task(task)
            try:
                stats = report_task(
                    per_task[task_id],
                    task=task.name,
                    max_episode_steps=env.spec.max_episode_steps,
                    checkpoint_steps=manifest["checkpoints"],
                )
            finally:
                env.close()
        else:
            stats = report_task(per_task[task_id], checkpoint_steps=manifest["checkpoints"])
        task_summaries[task_id] = {"mean": stats["mean"], "ci95": stats["ci95"]}
    summary = {"selected": winner, "metric": "normalized_return" if custom else "success", "tasks": task_summaries}
    write_json(Path(manifest["root"]) / "report.json", summary)
    return summary


def _run_job(manifest_path: str, stage: str, index: str | None = None) -> None:
    manifest = json.loads(Path(manifest_path).read_text())
    if index is not None:
        run_worker(manifest, stage, int(index))
    else:
        {"select": select_winners, "report": report}[stage](manifest)


def worker_command(manifest_path: Path) -> list[str]:
    entry = "from sys import argv; from scripts.experiments.workflow import _run_job; _run_job(*argv[1:])"
    return ["-c", entry, str(manifest_path)]


def existing_jobs(manifest: dict) -> dict | None:
    root = Path(manifest["root"])
    path = root / "manifest.json"
    if not path.exists():
        return None
    jobs_path = root / "jobs.json"
    if not jobs_path.is_file():
        raise FileExistsError(f"Submission incomplete at {root}: {jobs_path.name} is missing")
    if json.loads(path.read_text()) != manifest:
        raise ValueError(f"Existing configuration differs at {path}")
    return json.loads(jobs_path.read_text())


def submit_campaign(campaign: dict) -> dict:
    training = campaign["training"]
    training_root = Path(training["root"])
    job_name = f"{campaign['method']}-{campaign['dataset']}"
    training_jobs = existing_jobs(training)
    evaluations = [(manifest, existing_jobs(manifest)) for manifest in campaign["evaluation"].values()]
    if training_jobs is None:
        worker = worker_command(training_root / "manifest.json")
        training_jobs = submit_slurm_pipeline(
            training, {"train": SlurmStage("train", [*worker, "train"], len(training["train"]))}, job_name_prefix=job_name
        )
        dependencies = training_jobs["train"]
    else:
        # Slurm may no longer know about an array once its completed jobs age out.
        dependencies = [
            job_id
            for start, job_id in zip(range(0, len(training["train"]), SLURM_ARRAY_SIZE), training_jobs["train"], strict=True)
            if any(
                not (training_run_dir(training_root, item["train"], item["seed"]) / "completed").is_file()
                for item in training["train"][start : start + SLURM_ARRAY_SIZE]
            )
        ]

    evaluation_jobs = {}
    for manifest, jobs in evaluations:
        if jobs is None:
            worker = worker_command(Path(manifest["root"]) / "manifest.json")
            jobs = submit_slurm_pipeline(
                manifest,
                {
                    "screen": SlurmStage("screen", [*worker, "screening"], len(manifest["screening"])),
                    "select": SlurmStage("select", [*worker, "select"]),
                    "confirm": SlurmStage("confirm", [*worker, "confirmation"], len(manifest["confirmation"])),
                    "report": SlurmStage("report", [*worker, "report"]),
                },
                dependencies=dependencies,
                job_name_prefix=f"{job_name}-{manifest['mode']}",
            )
        evaluation_jobs[manifest["mode"]] = jobs
    return {"training": training_jobs, "evaluation": evaluation_jobs}


def launch(method: str, datasets: list[str] | None, output_root: Path, dry_run: bool, modes: list[str] | None = None):
    selected = []
    campaigns = []
    dataset_grids = {}
    for grid_path in sorted(GRID_DIR.glob("*.json")):
        grid = json.loads(grid_path.read_text())
        for dataset in grid["datasets"]:
            if dataset in dataset_grids:
                raise ValueError(
                    f"Dataset {dataset!r} appears more than once in grids {dataset_grids[dataset][0]!r} and {grid_path.stem!r}"
                )
            dataset_grids[dataset] = (grid_path.stem, grid)
    unknown = set(datasets or ()) - dataset_grids.keys()
    if unknown:
        raise ValueError(f"Unknown datasets: {', '.join(sorted(unknown))}")
    for dataset, (_, grid) in dataset_grids.items():
        if datasets and dataset not in datasets:
            continue
        root = output_root / method / dataset
        manifest = build_manifest(method, dataset, grid, root, modes)
        if dry_run:
            print(json.dumps(manifest))
        else:
            campaigns.append(manifest)
    if not dry_run:
        for manifest in campaigns:
            selected.append({"dataset": manifest["dataset"], "jobs": submit_campaign(manifest)})
        print(json.dumps(selected, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    launcher = sub.add_parser("launch", help="Launch experiments for a method")
    launcher.add_argument("method", choices=("hilp", "fb", "td_jepa", "fb_pi_switch", "mqe", "gas", "crl"))
    launcher.add_argument("--dataset", nargs="+", help="Datasets to run (defaults to all configured datasets)")
    scope = launcher.add_mutually_exclusive_group()
    scope.add_argument("--modes", nargs="+", help="Evaluation modes to run (defaults to all supported modes)")
    scope.add_argument("--train-only", action="store_true", help="Submit shared training without evaluation")
    launcher.add_argument("--output-root", type=Path)
    launcher.add_argument("--dry-run", action="store_true", help="Print every expanded stage job without submitting")
    args = parser.parse_args(argv)
    launch(
        args.method,
        args.dataset,
        args.output_root or results_root() / "goal-zero-launches",
        args.dry_run,
        [] if args.train_only else args.modes,
    )


if __name__ == "__main__":
    main()
