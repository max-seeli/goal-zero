"""Train offline backbones and evaluate their native task policies."""

import json
import random
import sys
import typing as tp
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pydantic
import torch

from metamotivo.agents import Agent
from metamotivo.agents.crl.agent import CRLAgentConfig
from metamotivo.agents.fb_pi_switch.agent import FBPiSwitchAgentConfig
from metamotivo.agents.gas.agent import GASAgentConfig
from metamotivo.agents.hilp.agent import HilpAgentConfig
from metamotivo.agents.mqe.agent import MQEAgentConfig
from metamotivo.base import BaseConfig
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig
from metamotivo.utils import set_seed_everywhere

AgentConfig = tp.Annotated[Agent, pydantic.Field(discriminator="name")]
EvalConfig = tp.Annotated[RewardInferenceEvalConfig | GoalConditionedEvalConfig, pydantic.Field(discriminator="name")]


@contextmanager
def preserve_rng_state():
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def append_json(path: Path, record: dict) -> None:
    with path.open("a") as file:
        file.write(json.dumps(record) + "\n")


class TrainConfig(BaseConfig):
    work_dir: str
    seed: int
    agent: AgentConfig
    data: OGBenchDataConfig
    env: OGBenchEnvConfig
    evaluation: EvalConfig | None = None
    num_updates: int = pydantic.Field(gt=0)
    log_every: int = pydantic.Field(default=1_000, gt=0)
    eval_every: int = pydantic.Field(default=100_000, gt=0)
    save_every: int = pydantic.Field(default=100_000, gt=0)
    save_steps: list[int] | None = None
    buffer_device: tp.Literal["cpu", "cuda"] = "cpu"

    def model_post_init(self, context):
        del context
        if self.data.domain != self.env.domain or self.data.obs_type != self.env.obs_type:
            raise ValueError("Training data and environment must have the same domain and observation type")
        if self.save_steps is not None and (
            not self.save_steps
            or sorted(set(self.save_steps)) != self.save_steps
            or any(step <= 0 or step > self.num_updates for step in self.save_steps)
        ):
            raise ValueError("save_steps must be sorted, unique, and within num_updates")
        if self.evaluation is not None:
            if (
                self.evaluation.env.domain != self.env.domain
                or self.evaluation.env.obs_type != self.env.obs_type
                or self.evaluation.env.frame_stack != self.env.frame_stack
            ):
                raise ValueError("Training and evaluation environments must match in domain and observations")

            goal_conditioned = isinstance(self.agent, (CRLAgentConfig, MQEAgentConfig, GASAgentConfig))
            if goal_conditioned != isinstance(self.evaluation, GoalConditionedEvalConfig):
                raise ValueError("CRL/MQE/GAS require goal-conditioned evaluation; zero-shot agents require reward inference")
            if isinstance(self.evaluation, RewardInferenceEvalConfig) and self.env.obs_type != "state":
                raise ValueError("Reward inference currently requires state replay observations")
            if isinstance(self.evaluation, GoalConditionedEvalConfig):
                if isinstance(self.agent, GASAgentConfig):
                    if not self.evaluation.search:
                        raise ValueError("GAS evaluation requires graph search")
                    if self.evaluation.graph.horizon != self.agent.train.horizon:
                        raise ValueError("GAS graph horizon must match its policy training horizon")
                elif self.evaluation.search:
                    raise ValueError("Graph search evaluation requires GAS")
        if isinstance(self.agent, GASAgentConfig) and self.env.obs_type != "state":
            raise ValueError("GAS requires state observations")

        if (
            isinstance(self.agent, (HilpAgentConfig, CRLAgentConfig, MQEAgentConfig, GASAgentConfig, FBPiSwitchAgentConfig))
            and self.data.buffer_type != "parallel"
        ):
            raise ValueError("HILP, CRL, MQE, GAS, and FB pi-Switch require a parallel replay buffer")
        if isinstance(self.agent, (HilpAgentConfig, CRLAgentConfig, MQEAgentConfig)) and not 0 < self.data.future < 1:
            raise ValueError("HILP, CRL, and MQE require geometric future observations")
        if isinstance(self.agent, (CRLAgentConfig, MQEAgentConfig)):
            if self.agent.train.actor_goal_sampling == "uniform_future" and not self.data.sample_uniform_future:
                raise ValueError("Uniform actor goals require sample_uniform_future=True")
            if self.agent.train.actor_goal_sampling == "geometric_future" and self.data.actor_future is None:
                raise ValueError("Geometric actor goals require actor_future")
        if isinstance(self.agent, MQEAgentConfig):
            if self.data.intermediate_future is None:
                raise ValueError("MQE requires intermediate_future sampling")
        if isinstance(self.agent, GASAgentConfig) and self.agent.train.stage != "pipeline":
            raise ValueError("TrainConfig runs the full GAS pipeline; set agent.train.stage='pipeline'")
        if isinstance(self.agent, GASAgentConfig) and self.agent.tdr_checkpoint is not None:
            raise ValueError("The GAS pipeline trains its own TDR checkpoint")
        if isinstance(self.agent, (CRLAgentConfig, FBPiSwitchAgentConfig)) and self.agent.train.discount != self.data.future:
            raise ValueError("CRL and FB pi-Switch train.discount must equal data.future")
        if isinstance(self.agent, FBPiSwitchAgentConfig):
            if not self.data.sample_uniform_future:
                raise ValueError("FB pi-Switch requires sample_uniform_future=True")
            if self.agent.train.stage != "representation":
                raise ValueError("TrainConfig runs the full FB pi-Switch pipeline; start with stage='representation'")

    def build(self):
        return Trainer(self)


class Trainer:
    def __init__(self, config: TrainConfig):
        self.cfg = config
        self.work_dir = Path(config.work_dir).resolve()

    def _save(self, agent, stage: str, step: int) -> Path:
        path = self.work_dir / "checkpoints" / stage / f"step_{step}"
        agent.save(str(path))
        return path

    def _evaluate(self, agent, replay_buffer, stage: str, step: int, checkpoint: Path) -> None:
        with preserve_rng_state():
            metrics, scalars = self.cfg.evaluation.build().run(
                timestep=step, agent_or_model=agent, replay_buffer=replay_buffer, logger=None
            )
        append_json(
            self.work_dir / "evaluation.jsonl",
            {"stage": stage, "step": step, "checkpoint": str(checkpoint / "model"), "scalars": scalars, "tasks": metrics},
        )

    def _run_stage(self, agent, replay_buffer, stage: str, num_updates: int, *, evaluate: bool, save_steps: list[int] | None) -> Path:
        last_checkpoint = None
        for step in range(1, num_updates + 1):
            metrics = agent.update(replay_buffer, step - 1)
            if step % self.cfg.log_every == 0 or step == num_updates:
                append_json(
                    self.work_dir / "training.jsonl",
                    {"stage": stage, "step": step, "metrics": {key: float(value.detach()) for key, value in metrics.items()}},
                )
            eval_due = evaluate and (step % self.cfg.eval_every == 0 or step == num_updates)
            save_due = step in save_steps if save_steps is not None else step % self.cfg.save_every == 0
            if save_due or step == num_updates or eval_due:
                last_checkpoint = self._save(agent, stage, step)
            if eval_due:
                self._evaluate(agent, replay_buffer, stage, step, last_checkpoint)
        return last_checkpoint

    def train(self) -> Path:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        config_path = self.work_dir / "config.json"
        serialized = self.cfg.model_dump_json(indent=2)
        if config_path.exists() and json.loads(config_path.read_text()) != json.loads(serialized):
            raise ValueError(f"Existing run has a different configuration: {config_path}")
        if (self.work_dir / "started").exists():
            raise FileExistsError(f"Training output already exists: {self.work_dir}")
        config_path.write_text(serialized)
        (self.work_dir / "started").touch(exist_ok=False)

        set_seed_everywhere(self.cfg.seed)
        env, _ = self.cfg.env.build()
        try:
            obs_space = env.observation_space
            action_dim = env.action_space.shape[0]
        finally:
            env.close()

        replay_buffer = self.cfg.data.build(self.cfg.buffer_device, self.cfg.agent.train.batch_size, self.cfg.env.frame_stack)
        if isinstance(self.cfg.agent, GASAgentConfig):
            tdr_config = self.cfg.agent.model_copy(update={"train": self.cfg.agent.train.model_copy(update={"stage": "tdr"})})
            tdr_agent = tdr_config.build(obs_space, action_dim)
            tdr_path = self._run_stage(tdr_agent, replay_buffer, "tdr", self.cfg.agent.train.pretrain_steps, evaluate=False, save_steps=[])
            policy_config = self.cfg.agent.model_copy(
                update={
                    "train": self.cfg.agent.train.model_copy(update={"stage": "policy"}),
                    "tdr_checkpoint": str(tdr_path / "model"),
                }
            )
            agent = policy_config.build(obs_space, action_dim)
            stage = "policy"
        else:
            agent = self.cfg.agent.build(obs_space, action_dim)
            stage = "train"
            if isinstance(self.cfg.agent, FBPiSwitchAgentConfig):
                self._run_stage(agent, replay_buffer, "representation", self.cfg.agent.train.pretrain_steps, evaluate=False, save_steps=[])
                agent.set_stage("hierarchy")
        checkpoint = self._run_stage(
            agent, replay_buffer, stage, self.cfg.num_updates, evaluate=self.cfg.evaluation is not None, save_steps=self.cfg.save_steps
        )
        (self.work_dir / "complete.json").write_text(
            json.dumps({"checkpoint": str(checkpoint / "model"), "stage": stage, "step": self.cfg.num_updates}, indent=2)
        )
        return checkpoint


if __name__ == "__main__":
    config = TrainConfig.model_validate_json(Path(sys.argv[1]).read_text())
    print(config.build().train())
