import math

import gymnasium
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from metamotivo.agents.crl.agent import CRLAgentConfig, CRLAgentTrainConfig
from metamotivo.agents.crl.model import CRLModelArchiConfig, CRLModelConfig
from metamotivo.agents.crl.nn_models import CRLActorArchiConfig, CRLCriticArchiConfig
from metamotivo.nn_models import AugmentatorArchiConfig, DrQEncoderArchiConfig
from metamotivo.normalizers import RGBNormalizerConfig


class StaticReplayBuffer:
    def __init__(self, batch):
        self.batch = batch

    def sample(self, batch_size):
        assert batch_size == self.batch["observation"].shape[0]
        return {key: value.clone() for key, value in self.batch.items()}


def make_state_agent(batch_size=4, actor_random_goal_prob=0.0, actor_goal_sampling="uniform_future", discount=0.99, latent_dim=8):
    obs_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
    config = CRLAgentConfig(
        compile=False,
        model=CRLModelConfig(
            device="cpu",
            archi=CRLModelArchiConfig(
                critic=CRLCriticArchiConfig(hidden_dim=16, hidden_layers=2, latent_dim=latent_dim, num_parallel=2),
                actor=CRLActorArchiConfig(hidden_dim=16, hidden_layers=2),
            ),
        ),
        train=CRLAgentTrainConfig(
            batch_size=batch_size,
            discount=discount,
            alpha=0.1,
            actor_goal_sampling=actor_goal_sampling,
            actor_random_goal_prob=actor_random_goal_prob,
        ),
    )
    return config.build(obs_space, action_dim=2)


def make_batch(batch_size=4):
    generator = torch.Generator().manual_seed(7)
    return {
        "observation": torch.randn(batch_size, 5, generator=generator),
        "action": torch.rand(batch_size, 2, generator=generator) * 2 - 1,
        "future_observation": torch.randn(batch_size, 5, generator=generator),
        "actor_future_observation": torch.randn(batch_size, 5, generator=generator),
        "uniform_future_observation": torch.randn(batch_size, 5, generator=generator),
    }


def test_pairwise_logits_and_contrastive_loss_match_reference():
    agent = make_state_agent()
    critic = agent._model._critic
    phi = torch.tensor(
        [
            [[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]],
            [[-1.0, 1.0, 2.0], [2.0, 0.0, 1.0]],
        ]
    )
    psi = torch.tensor(
        [
            [[2.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
            [[1.0, 2.0, 0.0], [0.0, -1.0, 2.0]],
        ]
    )
    critic.latent_dim = 3
    logits = critic.pairwise_logits(phi, psi)
    expected = torch.stack([phi[index] @ psi[index].T for index in range(2)]) / np.sqrt(3)
    torch.testing.assert_close(logits, expected)

    labels = torch.eye(2).expand_as(logits)
    torch.testing.assert_close(
        F.binary_cross_entropy_with_logits(logits, labels),
        F.binary_cross_entropy_with_logits(expected, labels),
    )


@pytest.mark.parametrize("discount", [0.9, 0.99])
@pytest.mark.parametrize("batch_size", [1, 5, 100])
def test_step_distances_match_trained_logit_formula(discount, batch_size):
    torch.manual_seed(23)
    model = make_state_agent(discount=discount)._model
    assert model.cfg.distance_discount == discount
    states, goals = torch.randn(4, 5), torch.randn(3, 5)

    def logit(states, goals):
        with torch.no_grad():
            actions = model.actor(states, goals, model.cfg.actor_std).mean.clamp(-1, 1)
            phi, psi = model._critic.representations(
                model._critic_state_encoder(model._normalize(states)),
                actions,
                model._critic_goal_encoder(model._normalize(goals)),
            )
            return ((phi * psi).sum(-1) / math.sqrt(model._critic.latent_dim)).min(0).values

    self_scores = logit(goals, goals)
    expected = torch.stack([
        (self_scores - logit(state.expand_as(goals), goals)) / -math.log(discount)
        for state in states
    ])
    actual = model.pairwise_state_distances(states, goals, batch_size)
    # Float32 logit roundoff across batch sizes is amplified by 1 / -log(discount).
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(model.state_distance(states[:3], goals), expected[:3].diagonal(), atol=2e-4, rtol=2e-5)
    torch.testing.assert_close(model.state_distance(goals, goals), torch.zeros(3), atol=0, rtol=0)
    assert (expected < 0).any(), "Exercise signed estimates that must not be clipped"


@pytest.mark.parametrize("discount", [0.9, 0.99])
@pytest.mark.parametrize("latent_dim", [3, 8, 512])
def test_geometric_chain_distances_do_not_depend_on_latent_width(discount, latent_dim):
    """An ideal log-density-ratio critic must recover a chain's known step counts."""
    model = make_state_agent(discount=discount, latent_dim=latent_dim)._model

    class ChainPhi(torch.nn.Module):
        def forward(self, inputs):
            features = inputs.new_zeros((*inputs.shape[:-1], latent_dim))
            features[..., 0] = -math.log(discount) * inputs[..., 0]
            features[..., 1] = 1
            features[..., 2] = inputs.new_tensor([-0.4, 0.2])[:, None]
            return features * math.sqrt(latent_dim)

    class ChainPsi(torch.nn.Module):
        def forward(self, goals):
            features = goals.new_zeros((*goals.shape[:-1], latent_dim))
            features[..., 0] = 1
            # A goal-dependent density term and head offsets cancel in F(g,g)-F(s,g).
            features[..., 1] = math.log(discount) * goals[..., 0] - 0.03 * goals[..., 0] - 2
            features[..., 2] = 1
            return features

    model._critic.phi = ChainPhi()
    model._critic.psi = ChainPsi()
    states, goals = torch.zeros(2, 5), torch.zeros(2, 5)
    states[:, 0], goals[:, 0] = torch.tensor([0, 2]), torch.tensor([3, 5])
    expected = torch.tensor([[3.0, 5.0], [1.0, 3.0]])
    torch.testing.assert_close(model.state_distance(states, goals), expected.diagonal(), atol=5e-5, rtol=5e-5)
    encoded_states, encoded_goals = model.encode_states(states), model.encode_states(goals)
    torch.testing.assert_close(model.step_distance(encoded_states, encoded_goals).float(), expected.diagonal(), atol=5e-5, rtol=5e-5)
    for batch_size in (1, 7):
        actual = model.pairwise_step_distances(encoded_states, encoded_goals, batch_size).float()
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)


def test_step_distances_require_discount():
    agent = make_state_agent()
    model = agent.cfg.model.build(agent.obs_space, agent.action_dim)
    states = torch.randn(2, 5)
    with pytest.raises(ValueError, match="distance_discount"):
        model.state_distance(states, states)
    with pytest.raises(ValueError, match="distance_discount"):
        model.pairwise_state_distances(states, states, 2)


def test_actor_objective_matches_ddpgbc_equations_and_does_not_update_critic():
    torch.manual_seed(11)
    agent = make_state_agent()
    batch = make_batch()
    obs = batch["observation"]
    actions = batch["action"]
    goals = batch["uniform_future_observation"]

    critic_before = [parameter.detach().clone() for module in agent.critic_modules for parameter in module.parameters()]
    actor_before = [parameter.detach().clone() for parameter in agent._model._actor.parameters()]
    for module in agent.critic_modules:
        module.requires_grad_(False)

    with torch.no_grad():
        actor_inputs = agent._model.encode_actor(obs, goals)
        dist = agent._model._actor(actor_inputs, agent._model.cfg.actor_std)
        proposed_actions = dist.mean.clamp(-1.0, 1.0)
        critic_obs = agent._model._critic_state_encoder(obs)
        critic_goals = agent._model._critic_goal_encoder(goals)
        q = agent._model._critic(critic_obs, proposed_actions, critic_goals).min(dim=0).values
        expected_q_loss = -q.mean() / (q.abs().mean() + 1e-6)
        expected_log_prob = dist.log_prob(actions).sum(dim=-1).mean()
        expected_bc_loss = -agent.cfg.train.alpha * expected_log_prob

    metrics = agent.update_actor(obs, actions, goals)
    for module in agent.critic_modules:
        module.requires_grad_(True)

    torch.testing.assert_close(metrics["q_loss"], expected_q_loss)
    torch.testing.assert_close(metrics["bc_loss"], expected_bc_loss)
    assert any(not torch.equal(before, after) for before, after in zip(actor_before, agent._model._actor.parameters()))
    assert all(
        torch.equal(before, after)
        for before, after in zip(critic_before, (parameter for module in agent.critic_modules for parameter in module.parameters()))
    )


def test_state_update_metrics_and_checkpoint_round_trip(tmp_path):
    torch.manual_seed(13)
    agent = make_state_agent(discount=0.93)
    batch = make_batch()
    metrics = agent.update({"train": StaticReplayBuffer(batch)}, step=0)
    assert {
        "contrastive_loss",
        "binary_accuracy",
        "categorical_accuracy",
        "actor_loss",
        "q_loss",
        "bc_loss",
    } <= metrics.keys()
    assert all(torch.isfinite(value).all() for value in metrics.values())

    obs = batch["observation"][:1]
    goal = batch["uniform_future_observation"][:1]
    expected_action = agent.act(obs, goal)
    agent.save(tmp_path)
    loaded = type(agent).load(tmp_path, device="cpu")
    torch.testing.assert_close(loaded.act(obs, goal), expected_action)
    assert loaded._model.cfg.distance_discount == agent.cfg.train.discount == 0.93
    torch.testing.assert_close(loaded._model.state_distance(obs, goal), agent._model.state_distance(obs, goal))


def test_actor_random_goal_probability_endpoints():
    obs = torch.arange(20, dtype=torch.float32).reshape(4, 5)
    future = torch.full_like(obs, -1)
    future_agent = make_state_agent(actor_random_goal_prob=0.0)
    torch.testing.assert_close(future_agent.mix_actor_goals(obs, future), future)

    random_agent = make_state_agent(actor_random_goal_prob=1.0)
    random_goals = random_agent.mix_actor_goals(obs, future)
    assert {tuple(row.tolist()) for row in random_goals} == {tuple(row.tolist()) for row in obs}


def test_geometric_actor_uses_independently_sampled_actor_future():
    agent = make_state_agent(actor_goal_sampling="geometric_future")
    batch = make_batch()
    batch.pop("uniform_future_observation")
    recorded = {}

    def record_actor(obs, action, goals):
        del obs, action
        recorded["goals"] = goals.clone()
        return {}

    agent.update_actor = record_actor
    agent.update_critic = lambda obs, action, goals: {}
    agent.update({"train": StaticReplayBuffer(batch)}, step=0)
    torch.testing.assert_close(recorded["goals"], batch["actor_future_observation"])


def test_pixel_agent_update_smoke():
    batch_size = 2
    obs_space = gymnasium.spaces.Box(low=0, high=255, shape=(9, 64, 64), dtype=np.uint8)
    config = CRLAgentConfig(
        compile=False,
        model=CRLModelConfig(
            device="cpu",
            obs_normalizer=RGBNormalizerConfig(),
            archi=CRLModelArchiConfig(
                critic=CRLCriticArchiConfig(hidden_dim=16, hidden_layers=1, latent_dim=8, num_parallel=2),
                actor=CRLActorArchiConfig(hidden_dim=16, hidden_layers=1),
                rgb_encoder=DrQEncoderArchiConfig(feature_dim=16),
                augmentator=AugmentatorArchiConfig(pad=2),
            ),
        ),
        train=CRLAgentTrainConfig(batch_size=batch_size),
    )
    agent = config.build(obs_space, action_dim=2)
    generator = torch.Generator().manual_seed(17)
    observations = torch.randint(0, 256, (batch_size, 9, 64, 64), generator=generator, dtype=torch.float32)
    batch = {
        "observation": observations,
        "action": torch.rand(batch_size, 2, generator=generator) * 2 - 1,
        "future_observation": torch.randint(0, 256, (batch_size, 9, 64, 64), generator=generator, dtype=torch.float32),
        "uniform_future_observation": torch.randint(0, 256, (batch_size, 9, 64, 64), generator=generator, dtype=torch.float32),
    }
    metrics = agent.update({"train": StaticReplayBuffer(batch)}, step=0)
    assert all(torch.isfinite(value).all() for value in metrics.values())
    action = agent.act(batch["observation"][:1], batch["uniform_future_observation"][:1])
    assert action.shape == (1, 2)
    assert torch.all(action.abs() <= 1)
