"""Run one frozen-policy AntMaze exploration method and save its trajectories."""

import argparse
import json
from pathlib import Path
from typing import get_args

import numpy as np
import torch
from ogbench.utils import make_env_and_datasets

from metamotivo.agents.gas.goal_conditioned import GASGoalController
from metamotivo.agents.gas.graph import GASRadiusGraphConfig, GASTEDiscretizerConfig, build_gas_graph
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.exploration.experiment import ExplorationConfig, Method, run_experiment
from metamotivo.goal_zero.backend import load_goal_zero_backend
from metamotivo.goal_zero.graph import build_graph
from metamotivo.nn_models import eval_mode
from scripts.utils.experiment_paths import results_root


def latest_checkpoint(run_dir, stage):
    checkpoints = list((Path(run_dir) / "checkpoints" / stage).glob("step_*/model"))
    if not checkpoints:
        raise FileNotFoundError(f"No {stage} checkpoints found in {run_dir}")
    return max(checkpoints, key=lambda path: int(path.parent.name.removeprefix("step_")))


def run(run_dir, output_dir, method, config_path=None, device="cuda", num_episodes=None, episode_steps=None):
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    saved = json.loads((run_dir / "config.json").read_text())
    stage = "policy" if saved["agent"]["name"] == "GASAgent" else "train"
    if config_path is None:
        horizon = saved["agent"]["train"]["horizon"] if stage == "policy" else 8
        values = {"env": saved["env"], "graph": {"name": "temporal_local", "horizon": horizon}}
    else:
        values = json.loads(Path(config_path).read_text())
    values["method"] = method
    if num_episodes is not None:
        values["num_episodes"] = num_episodes
    if episode_steps is not None:
        values["episode_steps"] = episode_steps
    config = ExplorationConfig.model_validate_json(json.dumps(values))
    if config.env.domain != saved["env"]["domain"]:
        raise ValueError("Exploration domain must match the checkpoint")
    native_gas = None
    if config.method == "random_goal":
        if saved["agent"]["name"] != "GASAgent":
            raise ValueError("The random-goal baseline requires a GAS checkpoint for native graph execution")
        horizon = saved["agent"]["train"]["horizon"]
        native_gas = (
            GASTEDiscretizerConfig(
                horizon=horizon, te_threshold=saved["agent"]["train"]["te_threshold"], cache_dir=str(run_dir / "gas_graph_cache")
            ),
            GASRadiusGraphConfig(horizon=horizon),
        )
    data = OGBenchDataConfig.model_validate(saved["data"])
    if data.obs_type != "state" or saved["env"]["frame_stack"] != 1:
        raise ValueError("Exploration requires a single-frame state checkpoint")
    if config.graph.name == "temporal_local" or native_gas is not None:
        data = data.model_copy(update={"buffer_type": "parallel"})
    checkpoint = latest_checkpoint(run_dir, stage) if config.method != "random_actions" else None
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "config.json").exists():
        raise FileExistsError(f"Exploration output already exists: {output_dir}")
    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint.resolve()) if checkpoint is not None else None,
                "data": data.model_dump(),
                "experiment": config.model_dump(),
                "random_goal_execution": "gas_graph_search" if native_gas is not None else None,
                "gas_discretizer": native_gas[0].model_dump() if native_gas is not None else None,
                "gas_graph": native_gas[1].model_dump() if native_gas is not None else None,
            },
            indent=2,
        )
        + "\n"
    )
    model, graph, gas_controller = None, None, None
    if config.method != "random_actions":
        model = load_goal_zero_backend(checkpoint, device=device)
        replay = data.build("cpu", saved["agent"]["train"]["batch_size"], 1)
    if model is not None:
        with torch.no_grad(), eval_mode(model):
            graph = build_graph(model, replay, config.graph)
            gas_controller = None
            if native_gas is not None:
                nodes = native_gas[0].build().discretize(replay, model)
                gas_graph = build_gas_graph(nodes, native_gas[1])
                gas_controller = GASGoalController(gas_graph, native_gas[1].horizon)
                np.savez_compressed(
                    output_dir / "gas_graph.npz",
                    observations=gas_graph.nodes.cpu().numpy(),
                    representations=gas_graph.representations.cpu().numpy(),
                    adjacency=gas_graph.adjacency,
                    edge_distances=gas_graph.edge_distances,
                )
    env = make_env_and_datasets(config.env.domain, env_only=True, terminate_at_goal=False, max_episode_steps=config.episode_steps)
    try:
        return run_experiment(model, graph, env, config, output_dir, gas_controller)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=get_args(Method), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/exploration/<method> under GOAL_ZERO_ROOT")
    parser.add_argument("--config", type=Path, help="Optional ExplorationConfig JSON")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-episodes", type=int, help="Override the configured episode count")
    parser.add_argument("--episode-steps", type=int, help="Override the configured episode length")
    args = parser.parse_args()
    output_dir = args.output_dir or results_root() / "exploration" / args.method
    print(
        json.dumps(
            run(args.run_dir, output_dir, args.method, args.config, args.device, args.num_episodes, args.episode_steps),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
