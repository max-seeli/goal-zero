"""Dataset and agent defaults for the three-stage experiment launchers."""

from copy import deepcopy

from metamotivo.envs.manipulation_custom import MANIPULATION_REWARD_TASKS
from metamotivo.envs.maze_custom import ANTMAZE_REWARD_TASKS, HUMANOIDMAZE_REWARD_TASKS, maze_size_from_domain
from metamotivo.envs.ogbench import ALL_TASKS as OGBENCH_TASKS
from metamotivo.train import TrainConfig
from scripts.utils.experiment_paths import data_root

CHECKPOINTS = (800_000, 900_000, 1_000_000)
SCREEN_SEEDS = (0, 1, 2)
FINAL_SEEDS = (3, 4, 5, 6, 7)


def training_checkpoints(method: str) -> tuple[int, ...]:
    return (400_000, 450_000, 500_000) if method == "fb_pi_switch" else CHECKPOINTS


def set_dotted(config: dict, key: str, value):
    target = config
    parts = key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = deepcopy(value)


def apply_overrides(config: dict, overrides: dict) -> dict:
    result = deepcopy(config)
    for key, value in overrides.items():
        set_dotted(result, key, value)
    return result


def dataset_config(dataset: str) -> tuple[dict, dict, list]:
    tasks = OGBENCH_TASKS[dataset]
    env = {"domain": dataset, "task": tasks[0]}
    data = {"domain": dataset, "dataset_root": str(data_root())}
    return env, data, tasks


def evaluation_modes(method: str, dataset: str) -> dict[str, list]:
    tasks = OGBENCH_TASKS[dataset]
    if dataset.startswith("antmaze-"):
        custom_tasks = ANTMAZE_REWARD_TASKS[maze_size_from_domain(dataset)]
    elif dataset.startswith("humanoidmaze-"):
        custom_tasks = HUMANOIDMAZE_REWARD_TASKS[maze_size_from_domain(dataset)]
    elif dataset == "scene-play-v0":
        custom_tasks = MANIPULATION_REWARD_TASKS
    else:
        custom_tasks = None
    if method in {"hilp", "fb", "td_jepa", "fb_pi_switch"}:
        modes = {"reward_inference": tasks}
        if custom_tasks:
            modes["reward_inference_custom"] = list(custom_tasks)
        return modes
    modes = {"goal_conditioned": tasks, "goal_zero_native": tasks}
    if custom_tasks:
        modes["goal_zero_custom"] = list(custom_tasks)
        modes["goal_conditioned_custom"] = list(custom_tasks)
    return modes


def _historical_agent(method: str) -> dict:
    common = {"compile": True}
    if method == "hilp":
        common.update(
            {
                "name": "HilpFlowBCAgent",
                "model": {
                    "device": "cuda",
                    "center_features": True,
                    "actor_encode_obs": False,
                    "archi": {
                        "L_dim": 50,
                        "z_dim": 50,
                        "successor_features": {"hidden_dim": 512, "hidden_layers": 2},
                        "features": {"hidden_dim": 512, "hidden_layers": 4, "norm": False},
                        "left_encoder": {"name": "BackwardArchi", "hidden_dim": 512, "hidden_layers": 4, "norm": True},
                        "actor": {"name": "noise_conditioned_actor", "hidden_dim": 512, "hidden_layers": 2},
                    },
                },
                "train": {
                    "batch_size": 256,
                    "discount": 0.99,
                    "sf_target_tau": 0.005,
                    "features_target_tau": 0.005,
                    "expectile": 0.5,
                    "prob_random_goal": 0.375,
                },
            }
        )
    elif method == "fb":
        common.update(
            {
                "name": "FBFlowBCAgent",
                "model": {
                    "device": "cuda",
                    "actor_encode_obs": False,
                    "archi": {
                        "L_dim": 50,
                        "z_dim": 50,
                        "f": {"name": "ForwardArchi", "hidden_dim": 512, "hidden_layers": 2},
                        "b": {"name": "BackwardArchi", "hidden_dim": 512, "hidden_layers": 4, "norm": True},
                        "left_encoder": {"name": "BackwardArchi", "hidden_dim": 512, "hidden_layers": 4, "norm": True},
                        "actor": {"name": "noise_conditioned_actor", "hidden_dim": 512, "hidden_layers": 2},
                    },
                },
                "train": {
                    "batch_size": 256,
                    "discount": 0.99,
                    "f_target_tau": 0.005,
                    "b_target_tau": 0.005,
                },
            }
        )
    elif method == "td_jepa":
        common.update(
            {
                "name": "TDJEPAFlowBCAgent",
                "model": {
                    "device": "cuda",
                    "actor_use_full_encoder": False,
                    "archi": {
                        "phi_dim": 50,
                        "psi_dim": 50,
                        "phi_predictor": {"hidden_dim": 512, "hidden_layers": 2},
                        "psi_predictor": {"hidden_dim": 512, "hidden_layers": 2},
                        "phi_mlp_encoder": {"hidden_dim": 512, "hidden_layers": 4, "norm": True},
                        "psi_mlp_encoder": {"hidden_dim": 512, "hidden_layers": 4, "norm": True},
                        "actor": {"name": "noise_conditioned_actor", "hidden_dim": 512, "hidden_layers": 2},
                    },
                },
                "train": {
                    "batch_size": 256,
                    "discount": 0.99,
                    "phi_ortho_coef": 1.0,
                    "psi_ortho_coef": 1.0,
                    "encoder_target_tau": 0.005,
                    "predictor_target_tau": 0.005,
                    "scale_train_goals": True,
                },
            }
        )
    else:
        raise ValueError(method)
    common["model"]["archi"]["actor_vf"] = {"hidden_dim": 512, "hidden_layers": 4}
    return common


def base_agent(method: str) -> dict:
    if method == "fb_pi_switch":
        return {"name": "FBPiSwitchAgent", "model": {"device": "cuda"}, "compile": True}
    if method in {"hilp", "fb", "td_jepa"}:
        return _historical_agent(method)
    if method == "mqe":
        return {"name": "MQEAgent", "model": {"device": "cuda"}, "train": {"batch_size": 256}}
    if method == "crl":
        return {"name": "CRLAgent", "model": {"device": "cuda"}, "train": {"batch_size": 1024}}
    if method == "gas":
        return {"name": "GASAgent", "model": {"device": "cuda"}, "train": {"pretrain_steps": 1_000_000}}
    raise ValueError(method)


def make_train_config(method: str, dataset: str, overrides: dict, seed: int, work_dir: str) -> TrainConfig:
    env, data, tasks = dataset_config(dataset)
    if method in {"hilp", "mqe", "gas", "crl", "fb_pi_switch"}:
        data["buffer_type"] = "parallel"
    if method == "mqe":
        data.update({"future": 0.995, "intermediate_future": 0.95, "sample_uniform_future": True})
    if method in {"crl", "fb_pi_switch"}:
        data.update({"future": 0.99, "sample_uniform_future": True})
    evaluation = None
    if method in {"hilp", "fb", "td_jepa", "fb_pi_switch"}:
        evaluation = {
            "name": "reward_inference_eval",
            "env": env,
            "tasks": tasks,
            "num_episodes": 10,
            "reward_shift": 1.0,
        }
    elif method != "gas":
        evaluation = {"name": "goal_conditioned_eval", "env": env, "tasks": tasks, "num_episodes": 10}
    checkpoints = training_checkpoints(method)
    config = {
        "work_dir": work_dir,
        "seed": seed,
        "agent": base_agent(method),
        "data": data,
        "env": env,
        "evaluation": evaluation,
        "num_updates": checkpoints[-1],
        "save_steps": list(checkpoints),
        "eval_every": checkpoints[-1],
    }
    return TrainConfig.model_validate(apply_overrides(config, overrides))
