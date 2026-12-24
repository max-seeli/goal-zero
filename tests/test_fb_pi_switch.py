import json

import gymnasium as gym
import numpy as np
import pytest
import torch
from torch.distributions import Independent, Normal

from metamotivo.agents.fb_pi_switch.agent import FBPiSwitchAgent, FBPiSwitchAgentConfig, awr_loss, expectile_loss
from metamotivo.agents.fb_pi_switch.model import FBPiSwitchModel, switching_advantage
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.train import TrainConfig
from scripts.experiments.profiles import make_train_config
from scripts.experiments.workflow import GRID_DIR, MODEL_TYPES, build_manifest, checkpoint_path, evaluation_config, train_config_for


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_agent():
    torch.manual_seed(8)
    return FBPiSwitchAgentConfig(
        compile=False,
        model={"device": "cpu", "archi": {"z_dim": 3, "hidden_dim": 16, "hidden_layers": 2}},
        train={"batch_size": 8, "pretrain_steps": 2},
    ).build(gym.spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32), 2)


class Replay:
    def __init__(self):
        self.obs = torch.randn(8, 5)

    def sample(self, size):
        assert size == 8
        return {
            "observation": self.obs.clone(),
            "next": {"observation": self.obs + 0.1},
            "future_observation": self.obs + 0.2,
            "uniform_future_observation": self.obs + 0.3,
            "action": torch.randn(8, 2).clamp(-1, 1),
        }


def test_switching_advantage_matches_exact_hitting_time_policy():
    # Stochastic dynamics and signed rewards exercise both pre- and post-hit return.
    local = torch.tensor([[0.2, 0.6, 0.2], [0.1, 0.5, 0.4], [0.4, 0.3, 0.3]], dtype=torch.float64)
    task = torch.tensor([[0.5, 0.2, 0.3], [0.2, 0.1, 0.7], [0.1, 0.1, 0.8]], dtype=torch.float64)
    reward = torch.tensor([-2.0, 0.5, 3.0], dtype=torch.float64)
    identity = torch.eye(3, dtype=torch.float64)
    gamma, w = 0.9, 1
    m_local = torch.linalg.inv(identity - gamma * local)
    m_task = torch.linalg.inv(identity - gamma * task)
    task_value = m_task @ reward
    system = identity - gamma * local
    system[w] = identity[w]
    rhs = reward.clone()
    rhs[w] = task_value[w]
    switched_value = torch.linalg.solve(system, rhs)
    z_w = identity[w].expand(3, -1)
    args = (m_local, m_local[w].expand(3, -1), m_task[w].expand(3, -1), m_task, z_w, reward)
    full = switching_advantage(*args, proxy=False)
    torch.testing.assert_close(full, switched_value - task_value)
    torch.testing.assert_close(full[w], torch.tensor(0.0, dtype=torch.float64))
    omitted_term = m_local[:, w] / m_local[w, w] * (m_local[w] @ reward)
    torch.testing.assert_close(switching_advantage(*args), full + omitted_term)


def test_expectile_and_awr_use_reference_weighting():
    residual = torch.tensor([[2.0, -3.0], [4.0, 1.0]], requires_grad=True)
    advantage = torch.tensor([1.0, -1.0])
    expected = (0.7 * (4 + 16) + 0.3 * (9 + 1)) / 4
    torch.testing.assert_close(expectile_loss(residual, advantage, 0.7), torch.tensor(expected))
    dist = Independent(Normal(torch.zeros(2, 3), torch.ones(2, 3)), 1)
    targets = torch.ones(2, 3)
    adv_heads = torch.tensor([[100.0, -1.0], [0.0, 2.0]])
    expected = -(torch.tensor([[5.0, -2.0], [0.0, 4.0]]).exp() * dist.log_prob(targets)).mean()
    torch.testing.assert_close(awr_loss(dist, targets, adv_heads, 2), expected)


@pytest.mark.parametrize("broadcast", [False, True])
def test_representation_direction_weighting_modes(broadcast):
    agent = small_agent()
    agent.cfg = agent.cfg.model_copy(update={"train": agent.cfg.train.model_copy(update={"reference_direction_broadcast": broadcast})})
    model, cfg = agent._model, agent.cfg.train
    obs, nxt = torch.randn(8, 5), torch.randn(8, 5)
    goals, z = obs.roll(1, 0), torch.randn(8, 3)
    with torch.no_grad():
        b, goal_b = model._backward(obs), model._backward(goals)
        f = model.forward_representation(obs, z)
        residual = (obs == goals).all(-1) + cfg.discount * (model.forward_representation(nxt, z, target=True) * goal_b).sum(-1)
        residual = residual - (f * goal_b).sum(-1)
        covariance = b.T @ b / len(obs) + cfg.covariance_regularization * torch.eye(3)
        intrinsic = (torch.linalg.solve(covariance, b.T).T * z).sum(-1) / 3
        delta_v = cfg.discount * (model.forward_representation(nxt, z) * z).sum(-1).min(0).values - (f * z).sum(-1).mean(0)
        terms = []
        for head in range(2):
            for transition in range(8):
                # Upstream mixes every reward with every transition. The paper
                # pairs each transition only with its own intrinsic reward.
                reward_indices = range(8) if broadcast else [transition]
                for reward_index in reward_indices:
                    advantage = intrinsic[reward_index] + delta_v[transition]
                    weight = cfg.expectile if advantage >= 0 else 1 - cfg.expectile
                    terms.append(weight * residual[head, transition].square())
        expected = 2 * torch.stack(terms).mean()
    actual, _ = agent.representation_loss(obs, nxt, goals, z)
    torch.testing.assert_close(actual, expected)


def test_training_stages_freeze_networks_and_round_trip(tmp_path):
    agent = small_agent()
    replay = {"train": Replay()}
    before = {k: v.clone() for k, v in agent._model.state_dict().items()}
    metrics = agent.update(replay, 0)
    assert all(torch.isfinite(v) for v in metrics.values())
    after = agent._model.state_dict()
    assert any(not torch.equal(before[k], v) for k, v in after.items() if k.startswith("_forward."))
    assert any(not torch.equal(before[k], v) for k, v in after.items() if k.startswith("_backward."))
    assert any(not torch.equal(before[k], v) for k, v in after.items() if k.startswith("_actor."))
    assert all(torch.equal(before[k], v) for k, v in after.items() if k.startswith("_high_actor."))
    tau = agent.cfg.train.target_tau
    for key, value in after.items():
        if key.startswith("_target_forward."):
            source_key = key.replace("_target_forward.", "_forward.")
            torch.testing.assert_close(value, before[key].lerp(after[source_key], tau))

    agent.set_stage("hierarchy")
    before = {k: v.clone() for k, v in agent._model.state_dict().items()}
    for step in range(3):
        assert torch.isfinite(agent.update(replay, step)["high_actor_loss"])
    after = agent._model.state_dict()
    assert any(not torch.equal(before[k], v) for k, v in after.items() if k.startswith("_high_actor."))
    assert all(torch.equal(before[k], v) for k, v in after.items() if not k.startswith("_high_actor."))
    assert all(p.grad is None for p in agent._model._target_forward.parameters())

    obs = torch.randn(4, 5)
    rewards = torch.tensor([[-2.0], [1.0], [3.0], [-1.0]])
    with torch.no_grad():
        expected = agent._model.project_z((agent._model._backward(obs) * rewards).mean(0, keepdim=True))
    z = agent._model.reward_inference(obs, rewards)
    torch.testing.assert_close(z, expected)
    torch.testing.assert_close(agent._model.reward_inference(obs, 5 * rewards), z)
    actions = agent._model.act(obs, z)
    assert actions.shape == (4, 2) and actions.abs().max() <= 1
    agent.save(str(tmp_path))
    loaded = FBPiSwitchModel.load(str(tmp_path / "model"), device="cpu")
    torch.testing.assert_close(loaded.act(obs, z), actions)
    resumed = FBPiSwitchAgent.load(str(tmp_path), device="cpu")
    assert resumed.cfg.train.stage == "hierarchy"
    torch.testing.assert_close(resumed._model.act(obs, z), actions)
    torch.manual_seed(44)
    agent.update(replay, 4)
    torch.manual_seed(44)
    resumed.update(replay, 4)
    for key, value in agent._model.state_dict().items():
        torch.testing.assert_close(resumed._model.state_dict()[key], value)


@pytest.mark.parametrize("grid_name", ["ogbench_antmaze", "ogbench_humanoidmaze", "ogbench_manipulation"])
def test_launchers_support_both_reward_inference_modes(grid_name, tmp_path):
    grid = json.loads((GRID_DIR / f"{grid_name}.json").read_text())
    domain = grid["datasets"][0]
    manifest = build_manifest("fb_pi_switch", domain, grid, tmp_path)
    assert set(manifest["evaluation"]) == {"reward_inference", "reward_inference_custom"}
    config = train_config_for(manifest["training"], 0, 0, "training")
    assert TrainConfig.model_validate_json(config.model_dump_json()) == config
    assert config.data.buffer_type == "parallel" and config.data.sample_uniform_future
    assert config.agent.train.pretrain_steps == 1_000_000
    assert config.num_updates == config.eval_every == 500_000
    assert config.save_steps == manifest["training"]["checkpoints"] == [400_000, 450_000, 500_000]
    assert MODEL_TYPES[config.agent.model.name] is FBPiSwitchModel
    assert checkpoint_path(config, 500_000).parts[-3:] == ("train", "step_500000", "model")
    for mode, entry in manifest["evaluation"].items():
        assert entry["checkpoints"] == config.save_steps
        evaluation = evaluation_config(entry, config, {}, 0, 2)
        assert evaluation.name == "reward_inference_eval"
        assert all(isinstance(task, str) for task in evaluation.tasks) == (mode == "reward_inference")


def test_antmaze_giant_uses_longer_discount(tmp_path):
    grid = json.loads((GRID_DIR / "ogbench_antmaze.json").read_text())
    manifest = build_manifest("fb_pi_switch", "antmaze-giant-stitch-v0", grid, tmp_path)
    config = train_config_for(manifest["training"], 0, 0, "training")
    assert config.agent.train.discount == config.data.future == 0.995


def test_trainer_runs_pretraining_before_hierarchy(monkeypatch, tmp_path):
    agent = small_agent()
    replay = {"train": Replay()}
    domain = "antmaze-medium-stitch-v0"
    config = make_train_config("fb_pi_switch", domain, {}, 0, str(tmp_path)).model_dump()
    config.update(agent=agent.cfg.model_dump(), num_updates=2, save_steps=[1, 2], log_every=1, evaluation=None)
    env = gym.Env()
    env.observation_space = agent.obs_space
    env.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    monkeypatch.setattr(OGBenchEnvConfig, "build", lambda self: (env, {}))
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda *args: replay)
    checkpoint = TrainConfig.model_validate(config).build().train()
    assert checkpoint == tmp_path / "checkpoints/train/step_2"
    records = [json.loads(line) for line in (tmp_path / "training.jsonl").read_text().splitlines()]
    assert [r["stage"] for r in records] == ["representation", "representation", "train", "train"]
    pretrained = FBPiSwitchAgent.load(str(tmp_path / "checkpoints/representation/step_2"))
    trained = FBPiSwitchAgent.load(str(checkpoint))
    assert pretrained.cfg.train.stage == "representation"
    assert trained.cfg.train.stage == "hierarchy"
    for key, value in pretrained._model.state_dict().items():
        if not key.startswith("_high_actor."):
            torch.testing.assert_close(trained._model.state_dict()[key], value)
