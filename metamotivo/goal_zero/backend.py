"""The only backbone operations used by shared Goal Zero planning."""

import json
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import torch

from metamotivo.agents.crl.model import CRLModel
from metamotivo.agents.gas.model import GASModel
from metamotivo.agents.mqe.model import MQEModel
from metamotivo.agents.step_distance import EncodedStates, checkpoint_distance_discount
from metamotivo.base_model import load_model

GoalZeroBackendName = Literal["mqe", "gas", "crl"]


@runtime_checkable
class GoalZeroBackend(Protocol):
    device: str

    def encode_states(self, observations: torch.Tensor, batch_size: int = 4096) -> EncodedStates: ...
    def cluster_centroids(self, states: EncodedStates, assignments: torch.Tensor) -> tuple[EncodedStates, torch.Tensor]: ...
    def blockwise_centroids(self, observations, assignments, means, batch_size) -> tuple[EncodedStates, torch.Tensor]: ...
    def step_distance(self, states: EncodedStates, goals: EncodedStates) -> torch.Tensor: ...
    def pairwise_step_distances(self, states: EncodedStates, goals: EncodedStates, batch_size: int = 4096) -> torch.Tensor: ...
    def act_goal(self, obs: torch.Tensor, goal: EncodedStates, mean: bool = True) -> torch.Tensor: ...
    def distance_diagnostics(self) -> dict[str, float]: ...


def require_goal_zero_backend(model):
    if not isinstance(model, GoalZeroBackend):
        raise TypeError(f"Goal Zero requires the shared step-distance interface; got {type(model).__name__}")
    return model


def goal_zero_backend_name(backend) -> GoalZeroBackendName:
    name = backend if isinstance(backend, str) else backend.cfg.name
    names = {
        "MQEAgent": "mqe",
        "MQEModel": "mqe",
        "GASAgent": "gas",
        "GASModel": "gas",
        "CRLAgent": "crl",
        "CRLModel": "crl",
    }
    if name not in names:
        raise ValueError(f"Unsupported Goal Zero backend: {name}")
    return names[name]


def load_goal_zero_backend(path: str | Path, device=None, distance_discount=None):
    config = json.loads((Path(path) / "config.json").read_text())
    models = {"MQEModel": MQEModel, "GASModel": GASModel, "CRLModel": CRLModel}
    if config["name"] not in models:
        raise ValueError(f"Unsupported Goal Zero model: {config['name']}")
    beta = checkpoint_distance_discount(path, distance_discount)
    return require_goal_zero_backend(
        load_model(
            path,
            device,
            strict=True,
            config_class=models[config["name"]].config_class,
            config_overrides={"distance_discount": beta},
        )
    )


def symmetric_step_distances(model, source, target, batch_size=4096):
    forward = model.pairwise_step_distances(source, target, batch_size)
    reverse = model.pairwise_step_distances(target, source, batch_size).T
    return (forward + reverse) / 2
