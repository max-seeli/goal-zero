import copy

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.gas import GASAgent, GASAgentConfig, GASAgentTrainConfig, GASModelArchiConfig, GASModelConfig
from metamotivo.agents.gas.dataset import GASDataset, first_crossing_indices
from metamotivo.agents.gas.model import direction
from metamotivo.buffers.parallel import ParallelBuffer
from metamotivo.data_loading.base import load_trajectories
from metamotivo.goal_zero import goal_zero_backend_name, load_goal_zero_backend, require_goal_zero_backend


@pytest.fixture
def model_config():
    return GASModelConfig(device="cpu", archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=3))


def make_agent(model_config, stage="tdr", **kwargs):
    space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
    cfg = GASAgentConfig(model=model_config, train=GASAgentTrainConfig(stage=stage, batch_size=8, horizon=2, **kwargs), compile=False)
    return cfg.build(space, 2)


@pytest.fixture
def dataset():
    observations = torch.arange(32, dtype=torch.float32).reshape(8, 4) / 10
    ends = torch.tensor([3] * 4 + [7] * 4)
    return GASDataset(
        {
            "observations": observations,
            "next_observations": observations + 0.1,
            "actions": torch.linspace(-0.8, 0.8, 16).reshape(8, 2),
            "ends": ends,
        },
        [],
    )


def test_native_backend_round_trip(model_config, tmp_path):
    model = make_agent(model_config)._model
    states, goals = torch.randn(5, 4), torch.randn(3, 4)
    model.save(tmp_path / "model")
    loaded = load_goal_zero_backend(tmp_path / "model", device="cpu")
    assert require_goal_zero_backend(loaded) is loaded
    assert goal_zero_backend_name(loaded) == "gas"
    assert goal_zero_backend_name("GASAgent") == "gas"
    reps = loaded.state_representations(states)
    assert reps.shape == (1, 5, 3)
    torch.testing.assert_close(reps[0], model.tdr[0](states))
    expected = torch.linalg.vector_norm(reps[0][:, None] - loaded.state_representations(goals)[0][None], dim=-1)
    torch.testing.assert_close(loaded.pairwise_state_distances(states, goals, 2), expected)
    torch.testing.assert_close(loaded.state_distance(states, states), torch.zeros(5))
    torch.testing.assert_close(loaded.reachability(states[:3], goals), -expected[:3].diagonal())
    torch.testing.assert_close(loaded.act(states[:3], goals), model.act(states[:3], goals))
    latent = loaded.state_representations(goals)[0]
    torch.testing.assert_close(loaded.act_latent_goal(states[:3], latent), loaded.act(states[:3], goals))
    assert loaded.critic(states[:3], torch.zeros(3, 2), goals).shape == (2, 3)
    assert torch.isfinite(loaded.act_latent_goal(states, reps[0])).all()


def test_episode_export_and_action_alignment(tmp_path):
    paths = []
    for index, length in enumerate((4, 3)):
        path = tmp_path / f"{index}.npz"
        observations = (np.arange(length) + index * 100).astype(np.float32)[:, None]
        np.savez(path, observation=observations, physics=observations, action=observations + 10, discount=np.ones((length, 1)))
        paths.append(path)
    replay = ParallelBuffer(paths, load_trajectories, batch_size=2, frame_stack=2, obs_type="state", num_workers=0)
    data = replay.get_ordered_transitions()
    assert data["observations"].tolist() == [[0, 0], [0, 1], [1, 2], [100, 100], [100, 101]]
    assert data["next_observations"].tolist() == [[0, 1], [1, 2], [2, 3], [100, 101], [101, 102]]
    assert data["actions"].flatten().tolist() == [11, 12, 13, 111, 112]
    assert data["ends"].tolist() == [2, 2, 2, 4, 4]


def test_first_crossing_respects_episodes_and_nonmonotone_distances():
    features = torch.tensor([[0.0], [0.0], [3.0], [1.0], [8.0], [9.0]])
    ends = torch.tensor([3, 3, 3, 3, 5, 5])
    assert first_crossing_indices(features, ends, 2).tolist() == [2, 2, 3, 3, 5, 5]


def test_tdr_sampling_matches_reference_random_draws(dataset):
    np.random.seed(5)
    indices = np.random.randint(8, size=100)
    random_goals = np.random.randint(8, size=100)
    future = np.minimum(indices + np.random.geometric(0.2, size=100), dataset.data["ends"][indices].numpy())
    goals = np.where(np.random.rand(100) < 0.625 / 1.000001, future, random_goals)
    np.random.rand(100)
    np.random.rand()
    expected_rng = np.random.get_state()
    np.random.seed(5)
    batch = dataset.sample_tdr(100, 0.8)
    torch.testing.assert_close(batch["goals"], dataset.data["observations"][goals])
    torch.testing.assert_close(batch["observations"], dataset.data["observations"][indices])
    np.testing.assert_equal(batch["masks"].numpy(), indices != goals)
    np.testing.assert_equal(np.random.get_state()[1], expected_rng[1])
    assert np.random.get_state()[2] == expected_rng[2]


def test_policy_goals_are_geometrically_capped(dataset, model_config):
    model = make_agent(model_config)._model
    dataset.prepare(model, 2)
    dataset.subgoal_indices = torch.tensor([2, 3, 3, 3, 6, 7, 7, 7])
    np.random.seed(15)
    indices = np.random.randint(8, size=100)
    goals = np.minimum(indices + np.random.geometric(0.5, size=100), dataset.subgoal_indices[indices].numpy())
    np.random.rand()
    expected_rng = np.random.get_state()
    np.random.seed(15)
    batch = dataset.sample_policy(100, 0.5)
    torch.testing.assert_close(batch["phi_goals"], dataset.features[goals])
    np.testing.assert_equal(np.random.get_state()[1], expected_rng[1])
    assert np.random.get_state()[2] == expected_rng[2]
    assert (goals <= dataset.data["ends"][indices].numpy()).all()
    assert (goals < dataset.subgoal_indices[indices].numpy()).any()


def test_tdr_loss_matches_reference_equations(model_config, dataset):
    agent = make_agent(model_config)
    batch = dataset.sample_tdr(8, 0.99)
    model, cfg = agent._model, agent.cfg.train
    with torch.no_grad():
        next_values = model.tdr_values(batch["next_observations"], batch["goals"], target=True).numpy()
        old_values = model.tdr_values(batch["observations"], batch["goals"], target=True).numpy()
        current = model.tdr_values(batch["observations"], batch["goals"]).numpy()
    rewards, masks = batch["rewards"].numpy(), batch["masks"].numpy()
    advantage = rewards + cfg.discount * masks * next_values.min(0) - old_values.mean(0)
    weight = np.where(advantage >= 0, cfg.tdr_expectile, 1 - cfg.tdr_expectile)
    expected = ((rewards + cfg.discount * masks * next_values - current) ** 2 * weight).mean(1).sum()
    loss, _ = agent.tdr_loss(batch)
    assert float(loss.detach()) == pytest.approx(expected, rel=1e-5)
    loss.backward()
    assert all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters()) for net in model.tdr)
    assert all(p.grad is None for p in model.target_tdr.parameters())


def test_policy_losses_match_reference_equations_and_critic_gradient(model_config, dataset):
    agent = make_agent(model_config, "policy")
    dataset.prepare(agent._model, 2)
    batch = dataset.sample_policy(8, 0.99)
    skills = torch.tensor([[1.0, 0.0, 0.0]]).expand(8, -1)
    model, cfg = agent._model, agent.cfg.train
    with torch.no_grad():
        rewards = ((batch["phi_next_obs"] - batch["phi_obs"]) * skills).sum(-1)
        targets = model.directional_critic(batch["observations"], batch["actions"], skills, target=True).min(0).values
        v = model.directional_values(batch["observations"], skills)
        adv = targets - v
        expected_v = (torch.where(adv >= 0, cfg.expectile, 1 - cfg.expectile) * adv.square()).mean()
        backup = rewards + cfg.discount * model.directional_values(batch["next_observations"], skills)
        policy_skills = direction(batch["phi_obs"], batch["phi_goals"])
        dist = model.actor_distribution(batch["observations"], policy_skills)
        actor_q = model.directional_critic(batch["observations"], dist.mean.clamp(-1, 1), policy_skills).min(0).values
        expected_actor = -actor_q.mean() / (actor_q.abs().mean() + 1e-6) - cfg.alpha * dist.log_prob(batch["actions"]).mean()
    loss, metrics = agent.policy_loss(batch, skills)
    expected_q = (model.directional_critic(batch["observations"], batch["actions"], skills) - backup).square().mean(1).sum()
    assert float(metrics["value_loss"]) == pytest.approx(float(expected_v), rel=1e-5)
    assert float(metrics["actor_loss"]) == pytest.approx(float(expected_actor), rel=1e-5)
    assert float(metrics["critic_loss"]) == pytest.approx(float(expected_q.detach()), rel=1e-5)
    parameters = list(model.critics.parameters())
    expected_grad = torch.autograd.grad(expected_q, parameters)
    loss.backward()
    for param, grad in zip(parameters, expected_grad):
        torch.testing.assert_close(param.grad, grad)
    assert all(p.grad is None for p in model.tdr.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.actor_net.parameters())


def test_pre_update_targets_frozen_tdr_and_resume(model_config, dataset, tmp_path):
    tdr_agent = make_agent(model_config)
    tdr_agent.dataset = dataset
    initial = copy.deepcopy(tdr_agent._model.tdr.state_dict())
    tdr_agent.update({}, 0)
    for name, value in tdr_agent._model.target_tdr.state_dict().items():
        torch.testing.assert_close(value, initial[name])
    assert any(not torch.equal(v, initial[k]) for k, v in tdr_agent._model.tdr.state_dict().items())

    agent = make_agent(model_config, "policy")
    agent.dataset = dataset
    dataset.prepare(agent._model, 2)
    initial_tdr = copy.deepcopy(agent._model.tdr.state_dict())
    agent.update({}, 0)
    agent.save(tmp_path / "checkpoint")
    agent.update({}, 1)
    expected = copy.deepcopy(agent._model.state_dict())
    resumed = GASAgent.load(tmp_path / "checkpoint", device="cpu")
    resumed.dataset = dataset
    resumed.update({}, 1)
    assert resumed.completed_updates == 2
    for key, value in resumed._model.state_dict().items():
        torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
    for key, value in resumed._model.tdr.state_dict().items():
        torch.testing.assert_close(value, initial_tdr[key], rtol=0, atol=0)


def test_frozen_feature_cache_identity(model_config, dataset, tmp_path):
    model = make_agent(model_config)._model
    dataset.prepare(model, 2, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("features-*.pt"))) == 1
    another = GASDataset(dataset.data, dataset.identity)
    another.prepare(model, 2, cache_dir=tmp_path)
    torch.testing.assert_close(another.features, dataset.features)
    another.prepare(model, 3, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("features-*.pt"))) == 2
    with torch.no_grad():
        next(model.tdr.parameters()).add_(0.1)
    another.prepare(model, 2, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("features-*.pt"))) == 3


def test_policy_inherits_reference_adam_counter(model_config, dataset, tmp_path):
    pretrained = make_agent(model_config)
    pretrained.dataset = dataset
    for step in range(3):
        pretrained.update({}, step)
    pretrained.save(tmp_path / "tdr")
    config = GASAgentConfig(
        compile=False,
        model=model_config, train=GASAgentTrainConfig(stage="policy", batch_size=8, horizon=2), tdr_checkpoint=str(tmp_path / "tdr/model")
    )
    policy = config.build(pretrained.obs_space, 2)
    for state in policy.optimizer.state.values():
        assert state["step"].item() == 3
        assert torch.count_nonzero(state["exp_avg"]) == torch.count_nonzero(state["exp_avg_sq"]) == 0


def tiny_agent(objective="directional", stage="policy", checkpoint=None):
    model = GASModelConfig(
        device="cpu",
        archi=GASModelArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=2),
        goal_conditioning="direction_distance" if objective == "goal_iql" else "direction",
    )
    cfg = GASAgentConfig(
        compile=False,
        model=model, train=GASAgentTrainConfig(stage=stage, policy_objective=objective, batch_size=8), tdr_checkpoint=checkpoint
    )
    return cfg.build(gymnasium.spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32), 2)


def test_goal_iql_keeps_absolute_goal_and_stops_reached_or_episode_end_backups():
    agent = tiny_agent("goal_iql")
    model = agent._model
    batch = {
        "observations": torch.zeros(3, 3),
        "next_observations": torch.ones(3, 3),
        "actions": torch.zeros(3, 2),
        "phi_obs": torch.tensor([[0.0, 0.0]] * 3),
        "phi_next_obs": torch.tensor([[3.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
        "phi_goals": torch.tensor([[4.0, 0.0]] * 3),
        "episode_masks": torch.tensor([1.0, 1.0, 0.0]),
    }
    inputs = []
    original = model.directional_values

    def values(obs, skills):
        inputs.append(skills.detach().clone())
        return original(obs, skills)

    model.directional_values = values
    with torch.no_grad():
        expected_next = model.goal_features(batch["phi_next_obs"], batch["phi_goals"])
        expected_backup = torch.tensor([-1.0, -1.0, -1.0])
        expected_backup[1] += 0.99 * original(batch["next_observations"][1:2], expected_next[1:2])[0]
    loss, metrics = agent.policy_loss(batch)
    assert metrics["goal_backup_mean"] == pytest.approx(float(expected_backup.mean()))
    torch.testing.assert_close(inputs[0], torch.tensor([[1.0, 0.0, 1.0], [1.0, 0.0, 3.0], [1.0, 0.0, 3.0]]))
    loss.backward()
    assert all(p.grad is None for p in model.tdr.parameters())
    assert any(p.grad is not None for p in model.actor_net.parameters())


def test_new_policy_architecture_loads_only_tdr_and_resumes_exactly(tmp_path):
    tdr = tiny_agent(stage="tdr")
    tdr._model.tdr_updates.fill_(42)
    tdr._model.save(tmp_path / "tdr")
    agent = tiny_agent("goal_iql", checkpoint=str(tmp_path / "tdr"))
    for actual, expected in zip(agent._model.tdr.parameters(), tdr._model.tdr.parameters()):
        torch.testing.assert_close(actual, expected)
    assert not any(p.requires_grad for p in agent._model.tdr.parameters())
    assert agent._model.actor_net[0].in_features == 6
    assert tdr._model.actor_net[0].in_features == 5
    obs = torch.randn(12, 3)
    dataset = GASDataset(
        {"observations": obs, "next_observations": obs + 0.1, "actions": torch.zeros(12, 2), "ends": torch.tensor([5] * 6 + [11] * 6)}, []
    )
    dataset.prepare(agent._model, 8)
    agent.dataset = dataset
    agent.update(None, 0)
    agent.save(tmp_path / "checkpoint")
    agent.update(None, 1)
    restored = type(agent).load(tmp_path / "checkpoint", device="cpu")
    restored.dataset = dataset
    restored.update(None, 1)
    for key, value in agent._model.state_dict().items():
        torch.testing.assert_close(restored._model.state_dict()[key], value, rtol=0, atol=0)
    assert int(restored._model.tdr_updates) == 42


def test_removed_gas_goal_sampler_options_are_rejected():
    for option in ({"goal_sampler": "native"}, {"near_goal_mean": 4.0}):
        with pytest.raises(ValueError, match="extra_forbidden"):
            GASAgentTrainConfig(**option)
