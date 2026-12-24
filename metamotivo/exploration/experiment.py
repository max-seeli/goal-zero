"""Single-method AntMaze exploration with a shared execution protocol."""

import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import pydantic
import torch

from metamotivo.base import BaseConfig
from metamotivo.envs.ogbench import ANT_DOMAINS, OGBenchEnvConfig
from metamotivo.goal_zero.backend import symmetric_step_distances
from metamotivo.goal_zero.controller import GoalZeroController, PolicyExecutionConfig
from metamotivo.goal_zero.graph import GoalZeroGraphConfig, MDPPlannerConfig, TemporalLocalGraphConfig
from metamotivo.nn_models import eval_mode
from metamotivo.utils import set_seed_everywhere

from .frank_wolfe import FrankWolfeConfig, solve_frank_wolfe

Method = Literal["frank_wolfe", "random_goal", "random_actions"]


class ExplorationConfig(BaseConfig):
    env: OGBenchEnvConfig
    method: Method = "frank_wolfe"
    graph: GoalZeroGraphConfig = TemporalLocalGraphConfig()
    planner: MDPPlannerConfig = MDPPlannerConfig()
    frank_wolfe: FrankWolfeConfig = FrankWolfeConfig()
    execution: PolicyExecutionConfig = PolicyExecutionConfig(planning_strategy="nearest_graph", goal_lookahead=3, low_level_steps=20)
    component_selection: Literal["sampled", "ordered"] = "ordered"
    num_episodes: int = pydantic.Field(default=200, gt=0)
    episode_steps: int = pydantic.Field(default=1000, gt=0)
    start_xy: tuple[float, float] | None = None

    def model_post_init(self, context):
        del context
        if self.env.domain not in ANT_DOMAINS or self.env.obs_type != "state" or self.env.frame_stack != 1:
            raise ValueError("Exploration requires single-frame AntMaze state observations")


@dataclass(frozen=True)
class StartState:
    qpos: np.ndarray
    qvel: np.ndarray
    observation: np.ndarray


def make_start(env, seed, xy=None):
    maze = env.unwrapped
    if xy is None:
        centers = np.array([maze.ij_to_xy(cell) for cell in zip(*np.nonzero(maze.maze_map == 0))])
        midpoint = (centers.min(0) + centers.max(0)) / 2
        xy = centers[np.square(centers - midpoint).sum(1).argmin()]
    if not np.isfinite(xy).all() or maze.maze_map[maze.xy_to_ij(xy)] != 0:
        raise ValueError("The initial position must be inside the walkable maze")
    set_seed_everywhere(seed)
    env.action_space.seed(seed)
    env.reset(seed=seed, options={"task_id": 1})
    maze.set_xy(xy)
    return StartState(maze.data.qpos.copy(), maze.data.qvel.copy(), maze.get_ob().copy())


def rollout(env, act, start, seed, steps):
    set_seed_everywhere(seed)
    env.reset(seed=seed)
    env.unwrapped.set_state(start.qpos, start.qvel)
    observation = env.unwrapped.get_ob()
    if not np.allclose(observation, start.observation, atol=1e-6):
        raise RuntimeError("Restored initial observation does not match the cached state")
    positions = np.empty((steps, 2))
    for step in range(steps):
        positions[step] = observation[:2]
        observation, _, terminated, truncated, _ = env.step(act(observation))
        if terminated or (truncated and step + 1 != steps):
            raise RuntimeError(f"Exploration episode ended unexpectedly at step {step + 1}")
    return positions


class NodeRewards:
    """Pseudo-rewards for FW execution, using actual representative observations."""

    def __init__(self, states, rewards, batch_size):
        self.states, self.rewards, self.batch_size = states, torch.as_tensor(rewards), batch_size

    def predict(self, model, states):
        indices = symmetric_step_distances(model, states, self.states, self.batch_size).argmin(1)
        return self.rewards[indices]


def goal_action(model, observation, goal):
    tensor = torch.as_tensor(observation, dtype=torch.float32, device=model.device).unsqueeze(0)
    return model.act_goal(tensor, goal, mean=True).cpu().numpy()[0]


def episode_policy(method, model, graph, states, solution, config, env, rng, gas_controller=None, episode_index=0):
    """Select one controller/final goal per episode; compute an action every step."""
    if method == "random_actions":
        return lambda obs: rng.uniform(env.action_space.low, env.action_space.high).astype(env.action_space.dtype), {}
    if method == "random_goal":
        if gas_controller is None:
            raise ValueError("The random-goal baseline requires GAS's native graph controller")
        index = int(rng.integers(len(states)))
        goal = states[index].representations[0, 0].cpu().numpy()
        initialized = False

        def act(observation):
            nonlocal initialized
            tensor = torch.as_tensor(observation, dtype=torch.float32, device=model.device).unsqueeze(0)
            source = model.state_representations(tensor)[0, 0].cpu().numpy()
            if not initialized:
                gas_controller.reset(source, goal)
                initialized = True
            target = torch.as_tensor(gas_controller.plan(source), dtype=torch.float32, device=model.device).unsqueeze(0)
            return model.act_latent_goal(tensor, target, mean=True).cpu().numpy()[0]

        return act, {"goal_node": index}
    if config.component_selection == "ordered":
        index = int(np.argsort(-solution.weights, kind="stable")[episode_index])
    else:
        index = int(rng.choice(len(solution.components), p=solution.weights))
    component = solution.components[index]
    controller = GoalZeroController(
        model,
        graph,
        NodeRewards(states, component.node_rewards, config.graph.pair_batch_size),
        config.graph,
        config.planner,
        config.execution,
        offline_rewards=torch.from_numpy(component.node_rewards),
        offline_solution=component.solution,
    )
    step, goal = 0, None

    def act(observation):
        nonlocal step, goal
        if step % config.execution.low_level_steps == 0:
            goal = controller.plan(torch.as_tensor(observation, dtype=torch.float32)).goal
        step += 1
        return goal_action(model, observation, goal)

    return act, {"component": index}


@torch.no_grad()
def run_experiment(model, graph, env, config, output_dir, gas_controller=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = make_start(env, config.env.seed, config.start_xy)
    np.savez_compressed(output_dir / "start_state.npz", qpos=start.qpos, qvel=start.qvel, observation=start.observation)
    with eval_mode(model) if model is not None else nullcontext():
        states, solution = None, None
        if graph is not None:
            graph = replace(graph, states=graph.states.to(model.device))
            states = model.encode_states(graph.nodes).to(model.device)
            initial_state = model.encode_states(torch.as_tensor(start.observation, dtype=torch.float32).unsqueeze(0))
            start_node = int(symmetric_step_distances(model, initial_state, states, config.graph.pair_batch_size).argmin())
            initial = np.eye(1, len(graph.nodes), start_node).ravel()
            np.savez_compressed(
                output_dir / "graph.npz",
                observations=graph.nodes.cpu().numpy(),
                representations=graph.states.representations.cpu().numpy(),
                adjacency=graph.adjacency,
                edge_distances=graph.edge_distances,
                initial_distribution=initial,
            )
        if config.method == "frank_wolfe":

            def progress(record):
                print(
                    f"FW: components={record['components']} entropy={record['utility']:.6f} gap={record['gap']:.6g}",
                    flush=True,
                )

            solution = solve_frank_wolfe(
                graph, config.graph, config.planner, config.frank_wolfe, initial_distribution=initial, progress=progress
            )
            if config.component_selection == "ordered" and config.num_episodes > len(solution.components):
                raise ValueError("Ordered execution requires num_episodes <= the number of FW components")
            np.savez_compressed(
                output_dir / "frank_wolfe.npz",
                weights=solution.weights,
                occupancy=solution.occupancy,
                policies=np.stack([c.solution.policy for c in solution.components]),
                values=np.stack([c.solution.values for c in solution.components]),
                node_rewards=np.stack([c.node_rewards for c in solution.components]),
                component_occupancies=np.stack([c.occupancy for c in solution.components]),
            )
            (output_dir / "optimization.json").write_text(
                json.dumps({"converged": solution.converged, "history": solution.history}, indent=2) + "\n"
            )
        positions = np.empty((config.num_episodes, config.episode_steps, 2))
        episodes = []
        methods = ("frank_wolfe", "random_goal", "random_actions")
        stream = np.random.SeedSequence(config.env.seed).spawn(3)[methods.index(config.method)]
        for index, episode_stream in enumerate(stream.spawn(config.num_episodes)):
            seed = config.env.seed + index
            act, selection = episode_policy(
                config.method,
                model,
                graph,
                states,
                solution,
                config,
                env,
                np.random.default_rng(episode_stream),
                gas_controller,
                episode_index=index,
            )
            positions[index] = rollout(env, act, start, seed, config.episode_steps)
            episodes.append({"seed": seed, "length": config.episode_steps, **selection})
            print(f"{config.method}: episode {index + 1}/{config.num_episodes}", flush=True)
        np.savez_compressed(output_dir / "trajectories.npz", positions_xy=positions)
        (output_dir / "episodes.json").write_text(json.dumps(episodes, indent=2) + "\n")
        return {
            "method": config.method,
            "num_episodes": len(episodes),
            "episode_steps": config.episode_steps,
            "output_dir": str(output_dir),
        }
