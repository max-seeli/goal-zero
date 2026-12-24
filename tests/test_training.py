import json
import random

import gymnasium as gym
import numpy as np
import pytest
import torch

from metamotivo.agents.crl.agent import CRLAgentConfig
from metamotivo.agents.fb.agent import FBAgentConfig, FBAgentTrainConfig
from metamotivo.agents.fb.model import FBModelConfig
from metamotivo.agents.gas.agent import GASAgentConfig, GASAgentTrainConfig
from metamotivo.agents.hilp.agent import HilpAgentConfig
from metamotivo.agents.mqe.agent import MQEAgentConfig
from metamotivo.agents.td_jepa.agent import TDJEPAAgentConfig
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig
from metamotivo.train import TrainConfig, preserve_rng_state

DOMAIN = "antmaze-medium-navigate-v0"


class FakeEnv:
    observation_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def close(self):
        pass


class FakeAgent:
    def __init__(self, config, events):
        self.config = config
        self.events = events

    def update(self, replay_buffer, step):
        assert replay_buffer == {"train": "replay"}
        self.events.append((self.config.train.stage if hasattr(self.config.train, "stage") else "train", step))
        return {"loss": torch.tensor(float(step))}

    def save(self, path):
        from pathlib import Path

        (Path(path) / "model").mkdir(parents=True)


class FakeEvaluation:
    def __init__(self, calls):
        self.calls = calls

    def run(self, *, timestep, agent_or_model, replay_buffer, logger):
        assert replay_buffer == {"train": "replay"}
        assert logger is None
        self.calls.append(timestep)
        return {"task": {"success": [1.0]}}, {"eval/success": 1.0}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_evaluation_preserves_training_random_streams():
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    expected = (random.random(), np.random.rand(), torch.rand(()).item())
    random.seed(11)
    np.random.seed(11)
    torch.manual_seed(11)
    with preserve_rng_state():
        random.random()
        np.random.rand()
        torch.rand(())
    assert (random.random(), np.random.rand(), torch.rand(()).item()) == expected


def test_crl_discount_matches_future_sampling(tmp_path):
    config = TrainConfig(
        work_dir=str(tmp_path),
        seed=0,
        num_updates=1,
        agent=CRLAgentConfig(train={"discount": 0.93}),
        data=OGBenchDataConfig(
            domain=DOMAIN, dataset_root="unused", buffer_type="parallel", future=0.93, sample_uniform_future=True
        ),
        env=OGBenchEnvConfig(domain=DOMAIN, task="task"),
    )
    assert config.build().cfg is config
    assert TrainConfig.model_validate_json(config.model_dump_json()).agent.train.discount == 0.93
    incompatible = config.model_dump()
    incompatible["data"]["future"] = 0.99
    with pytest.raises(ValueError, match="train.discount must equal"):
        TrainConfig.model_validate(incompatible)


def test_train_saves_evaluated_checkpoints_and_gas_stages(monkeypatch, tmp_path):
    env = OGBenchEnvConfig(domain=DOMAIN, task="task")
    monkeypatch.setattr(OGBenchEnvConfig, "build", lambda self: (FakeEnv(), {}))
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda self, *args: {"train": "replay"})
    events, calls = [], []
    monkeypatch.setattr(FBAgentConfig, "build", lambda self, *args: FakeAgent(self, events))
    monkeypatch.setattr(GASAgentConfig, "build", lambda self, *args: FakeAgent(self, events))
    monkeypatch.setattr(RewardInferenceEvalConfig, "build", lambda self: FakeEvaluation(calls))
    monkeypatch.setattr(GoalConditionedEvalConfig, "build", lambda self: FakeEvaluation(calls))

    fb = TrainConfig(
        work_dir=str(tmp_path / "fb"),
        seed=7,
        num_updates=3,
        log_every=2,
        eval_every=2,
        save_every=3,
        agent=FBAgentConfig(model=FBModelConfig(device="cpu"), train=FBAgentTrainConfig(batch_size=2)),
        data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused"),
        env=env,
        evaluation=RewardInferenceEvalConfig(env=env, tasks=["task"]),
    )
    assert TrainConfig.model_validate_json(fb.model_dump_json()) == fb
    fb.build().train()
    assert events == [("train", 0), ("train", 1), ("train", 2)]
    assert calls == [2, 3]
    assert (tmp_path / "fb/checkpoints/train/step_2/model").is_dir()
    assert (tmp_path / "fb/checkpoints/train/step_3/model").is_dir()
    assert read_jsonl(tmp_path / "fb/evaluation.jsonl")[0]["checkpoint"].endswith("step_2/model")

    events.clear()
    calls.clear()
    gas = TrainConfig(
        work_dir=str(tmp_path / "gas"),
        seed=7,
        num_updates=3,
        log_every=2,
        eval_every=2,
        save_every=3,
        agent=GASAgentConfig(model={"device": "cpu"}, train=GASAgentTrainConfig(pretrain_steps=2, batch_size=2)),
        data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused", buffer_type="parallel"),
        env=env,
        evaluation=GoalConditionedEvalConfig(
            env=env, tasks=["task"], search=True, discretizer={"horizon": 8}, graph={"horizon": 8}
        ),
    )
    gas.build().train()
    assert events == [("tdr", 0), ("tdr", 1), ("policy", 0), ("policy", 1), ("policy", 2)]
    assert calls == [2, 3]
    assert (tmp_path / "gas/checkpoints/tdr/step_2/model").is_dir()
    assert json.loads((tmp_path / "gas/complete.json").read_text())["checkpoint"].endswith("policy/step_3/model")


@pytest.mark.parametrize("agent_name", ["mqe", "gas"])
def test_mqe_and_gas_train_without_evaluation(monkeypatch, tmp_path, agent_name):
    env = OGBenchEnvConfig(domain=DOMAIN, task="task")
    data = OGBenchDataConfig(domain=DOMAIN, dataset_root="unused", buffer_type="parallel")
    if agent_name == "mqe":
        agent = MQEAgentConfig(model={"device": "cpu"}, train={"batch_size": 2})
        data = data.model_copy(update={"intermediate_future": 0.95, "sample_uniform_future": True})
    else:
        agent = GASAgentConfig(model={"device": "cpu"}, train=GASAgentTrainConfig(pretrain_steps=2, batch_size=2))

    events = []
    monkeypatch.setattr(type(env), "build", lambda self: (FakeEnv(), {}))
    monkeypatch.setattr(type(data), "build", lambda self, *args: {"train": "replay"})
    monkeypatch.setattr(type(agent), "build", lambda self, *args: FakeAgent(self, events))
    config = TrainConfig(
        work_dir=str(tmp_path / agent_name),
        seed=7,
        num_updates=3,
        log_every=1,
        eval_every=1,
        save_every=3,
        agent=agent,
        data=data,
        env=env,
    )
    assert TrainConfig.model_validate_json(config.model_dump_json()) == config
    checkpoint = config.build().train()

    expected = (
        ([("tdr", step) for step in range(2)] + [("policy", step) for step in range(3)])
        if agent_name == "gas"
        else [("train", step) for step in range(3)]
    )
    assert events == expected
    assert (checkpoint / "model").is_dir()
    assert json.loads((tmp_path / f"{agent_name}/complete.json").read_text())["checkpoint"] == str(checkpoint / "model")
    assert not (tmp_path / f"{agent_name}/evaluation.jsonl").exists()
    assert len(read_jsonl(tmp_path / f"{agent_name}/training.jsonl")) == len(expected)


def test_training_rejects_mismatched_eval_and_missing_mqe_sampling(tmp_path):
    env = OGBenchEnvConfig(domain=DOMAIN, task="task")
    common = dict(work_dir=str(tmp_path), seed=1, num_updates=1, env=env)
    with pytest.raises(ValueError, match="reward inference"):
        TrainConfig(
            **common,
            agent=FBAgentConfig(model=FBModelConfig(device="cpu"), train=FBAgentTrainConfig()),
            data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused"),
            evaluation=GoalConditionedEvalConfig(env=env, tasks=["task"]),
        )
    with pytest.raises(ValueError, match="intermediate_future"):
        TrainConfig(
            **common,
            agent=MQEAgentConfig(model={"device": "cpu"}),
            data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused", buffer_type="parallel", sample_uniform_future=True),
            evaluation=GoalConditionedEvalConfig(env=env, tasks=["task"]),
        )
    with pytest.raises(ValueError, match="GAS evaluation requires graph search"):
        TrainConfig(
            **common,
            agent=GASAgentConfig(model={"device": "cpu"}),
            data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused", buffer_type="parallel"),
            evaluation=GoalConditionedEvalConfig(env=env, tasks=["task"]),
        )
    with pytest.raises(ValueError, match="GAS graph horizon must match"):
        TrainConfig(
            **common,
            agent=GASAgentConfig(model={"device": "cpu"}),
            data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused", buffer_type="parallel"),
            evaluation=GoalConditionedEvalConfig(
                env=env, tasks=["task"], search=True, discretizer={"horizon": 12}, graph={"horizon": 12}
            ),
        )
    config = TrainConfig(
        **common,
        agent=FBAgentConfig(model=FBModelConfig(device="cpu"), train=FBAgentTrainConfig()),
        data=OGBenchDataConfig(domain=DOMAIN, dataset_root="unused"),
    )
    assert config.evaluation is None


@pytest.mark.parametrize("agent_name", ["HilpAgent", "FBAgent", "TDJEPAAgent", "CRLAgent", "MQEAgent", "GASAgent"])
def test_all_backbone_configs_roundtrip(agent_name, tmp_path):
    env = OGBenchEnvConfig(domain=DOMAIN, task="task")
    agent_types = {
        "HilpAgent": HilpAgentConfig,
        "FBAgent": FBAgentConfig,
        "TDJEPAAgent": TDJEPAAgentConfig,
        "CRLAgent": CRLAgentConfig,
        "MQEAgent": MQEAgentConfig,
        "GASAgent": GASAgentConfig,
    }
    agent = agent_types[agent_name](model={"device": "cpu"}, train={})
    goal_conditioned = agent_name in ("CRLAgent", "MQEAgent", "GASAgent")
    data = OGBenchDataConfig(
        domain=DOMAIN,
        dataset_root="unused",
        buffer_type="parallel",
        intermediate_future=0.95 if agent_name == "MQEAgent" else None,
        sample_uniform_future=agent_name in ("CRLAgent", "MQEAgent"),
    )
    if agent_name == "GASAgent":
        evaluation = GoalConditionedEvalConfig(
            env=env, tasks=["task"], search=True, discretizer={"horizon": 8}, graph={"horizon": 8}
        )
    elif goal_conditioned:
        evaluation = GoalConditionedEvalConfig(env=env, tasks=["task"])
    else:
        evaluation = RewardInferenceEvalConfig(env=env, tasks=["task"])
    config = TrainConfig(
        work_dir=str(tmp_path / agent_name),
        seed=0,
        num_updates=1,
        agent=agent,
        data=data,
        env=env,
        evaluation=evaluation,
    )
    assert TrainConfig.model_validate_json(config.model_dump_json()) == config
