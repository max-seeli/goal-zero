import math

import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.mqe.agent import MQEAgentConfig, MQEAgentTrainConfig
from metamotivo.agents.mqe.model import MQEModelArchiConfig, MQEModelConfig
from metamotivo.agents.mqe.nn_models import MQEActorArchiConfig, MQECriticArchiConfig
from metamotivo.buffers.parallel import ParallelBuffer
from metamotivo.data_loading.base import load_trajectories
from metamotivo.nn_models import (
    ImpalaSmallEncoderArchiConfig,
    RandomCropAugmentatorArchiConfig,
    TFSameMaxPool2d,
)


class StaticReplayBuffer:
    def __init__(self, *batches):
        self.batches = batches
        self.sample_calls = 0
        self.random_sample_calls = 0

    def sample(self, batch_size):
        batch = self.batches[min(self.sample_calls, len(self.batches) - 1)]
        self.sample_calls += 1
        assert batch_size == batch["observation"].shape[0]
        return _clone_tree(batch)

    def sample_random_observations(self, batch_size):
        self.random_sample_calls += 1
        observations = self.batches[-1]["observation"]
        assert batch_size == len(observations)
        return observations.clone()


def _clone_tree(tree):
    return {key: _clone_tree(value) if isinstance(value, dict) else value.clone() for key, value in tree.items()}


def make_state_agent(batch_size=4, next_state_sample=0.2, actor_random_goal_prob=0.0, augmentation_probability=0.0):
    obs_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32)
    config = MQEAgentConfig(
        compile=False,
        model=MQEModelConfig(
            device="cpu",
            archi=MQEModelArchiConfig(
                critic=MQECriticArchiConfig(
                    hidden_dim=16,
                    hidden_layers=2,
                    latent_dim=8,
                    num_parallel=2,
                    components=2,
                ),
                actor=MQEActorArchiConfig(hidden_dim=16, hidden_layers=2),
            ),
        ),
        train=MQEAgentTrainConfig(
            batch_size=batch_size,
            next_state_sample=next_state_sample,
            actor_random_goal_prob=actor_random_goal_prob,
            augmentation_probability=augmentation_probability,
        ),
    )
    return config.build(obs_space, action_dim=2)


def make_batch(batch_size=4, shape=(5,), dtype=torch.float32):
    generator = torch.Generator().manual_seed(7)

    def observation():
        if dtype == torch.uint8:
            return torch.randint(0, 256, (batch_size, *shape), generator=generator, dtype=dtype)
        return torch.randn(batch_size, *shape, generator=generator, dtype=dtype)

    return {
        "observation": observation(),
        "action": torch.rand(batch_size, 2, generator=generator) * 2 - 1,
        "next": {"observation": observation()},
        "future_observation": observation(),
        "intermediate_future_observation": observation(),
        "intermediate_future_offset": torch.arange(1, batch_size + 1),
        "actor_future_observation": observation(),
        "uniform_future_observation": observation(),
    }


def reference_mrn(x, y, components):
    x, y = torch.broadcast_tensors(x, y)
    latent_dim = x.shape[-1]
    component_dim = latent_dim // components
    difference = x.reshape(*x.shape[:-1], components, component_dim) - y.reshape(*y.shape[:-1], components, component_dim)
    mask = torch.arange(component_dim) < component_dim // 2
    asymmetric = torch.relu((difference * mask).amax(dim=-1))
    symmetric = torch.linalg.vector_norm(difference * (~mask) + 1e-8, dim=-1)
    return (asymmetric + symmetric).mean(dim=-1) / math.sqrt(latent_dim)


def test_mrn_distance_matches_release_formula_and_pairwise_shape():
    critic = make_state_agent()._model._critic
    x = torch.tensor([[1.0, -1.0, 2.0, 0.0, 0.0, 3.0, -2.0, 1.0]])
    y = torch.tensor([[0.0, 2.0, 1.0, -1.0, 1.0, 1.0, -1.0, 2.0]])
    torch.testing.assert_close(critic.mrn_distance(x, y), reference_mrn(x, y, 2))
    phi = torch.stack([x.expand(3, -1), x.expand(3, -1) + 0.5])
    psi = torch.stack([y.expand(3, -1), y.expand(3, -1) - 0.25])
    distances = critic.pairwise_distances(phi, psi)
    assert distances.shape == (2, 3, 3)
    torch.testing.assert_close(distances, reference_mrn(phi[:, :, None], psi[:, None, :], 2))


def test_multistep_backup_invariance_and_stop_gradient_match_release():
    torch.manual_seed(11)
    agent = make_state_agent()
    shape = (2, 4, 8)
    phi = torch.randn(shape, requires_grad=True)
    psi_states = torch.randn(shape, requires_grad=True)
    psi_waypoints = torch.randn(shape, requires_grad=True)
    psi_goals = torch.randn(shape, requires_grad=True)
    offsets = torch.tensor([1, 2, 3, 4])
    backup, invariance, intermediates = agent.critic_terms_from_representations(phi, psi_states, psi_waypoints, psi_goals, offsets)

    distances = reference_mrn(phi[:, :, None], psi_goals[:, None, :], 2)
    waypoint_distances = reference_mrn(psi_waypoints[:, :, None], psi_goals[:, None, :], 2)
    delta = distances - waypoint_distances
    mask = delta > agent.cfg.train.backup_threshold
    divergence = torch.where(
        mask,
        delta,
        agent.cfg.train.discount ** offsets[None, :, None] * torch.exp(delta) - distances,
    )
    diagonal = torch.diagonal(divergence, dim1=1, dim2=2).unsqueeze(-1)
    expected_backup = (divergence * (1 - agent.cfg.train.diag_backup) + diagonal * agent.cfg.train.diag_backup).mean()
    expected_invariance = (torch.exp(-reference_mrn(psi_states, phi, 2)) - 1).square().mean()
    torch.testing.assert_close(backup, expected_backup)
    torch.testing.assert_close(invariance, expected_invariance)
    torch.testing.assert_close(intermediates["distances"], distances)
    optim_value = 1 - waypoint_distances + math.log(agent.cfg.train.discount) * offsets[None, :, None]
    optim_diagonal = torch.diagonal(optim_value, dim1=1, dim2=2).unsqueeze(-1)
    expected_optim = (optim_value * 0.5 + optim_diagonal * 0.5).mean()
    torch.testing.assert_close(intermediates["optim_backup"], expected_optim)
    assert torch.autograd.grad(backup, psi_waypoints, retain_graph=True, allow_unused=True)[0] is None
    assert torch.autograd.grad(backup, psi_goals, retain_graph=True, allow_unused=True)[0] is not None
    assert torch.autograd.grad(invariance, phi, allow_unused=True)[0] is not None


def test_linex_threshold_uses_unclipped_delta_above_threshold():
    agent = make_state_agent()
    agent.cfg = agent.cfg.model_copy(update={"train": agent.cfg.train.model_copy(update={"backup_threshold": 0.01})})
    phi = torch.full((2, 2, 8), 20.0)
    zeros = torch.zeros_like(phi)
    backup, _, intermediates = agent.critic_terms_from_representations(phi, zeros, zeros, zeros, torch.ones(2, dtype=torch.int64))
    delta = intermediates["delta"]
    assert (delta > agent.cfg.train.backup_threshold).all()
    diagonal = torch.diagonal(delta, dim1=1, dim2=2).unsqueeze(-1)
    expected = (delta * 0.5 + diagonal * 0.5).mean()
    torch.testing.assert_close(backup, expected)


@pytest.mark.parametrize("probability, expected_next", [(0.0, False), (1.0, True)])
def test_next_state_waypoint_probability_endpoints(probability, expected_next):
    agent = make_state_agent(next_state_sample=probability)
    next_obs = torch.full((4, 5), 1.0)
    waypoints = torch.full((4, 5), 2.0)
    selected, offsets, mask = agent.select_waypoints(next_obs, waypoints, torch.full((4,), 7))
    assert mask.eq(expected_next).all()
    torch.testing.assert_close(selected, next_obs if expected_next else waypoints)
    assert offsets.eq(1 if expected_next else 7).all()


def test_actor_objective_updates_only_actor_and_state_update_roundtrip(tmp_path):
    torch.manual_seed(23)
    agent = make_state_agent()
    batch = make_batch()
    critic_before = [parameter.detach().clone() for module in agent.critic_modules for parameter in module.parameters()]
    metrics = agent.update({"train": StaticReplayBuffer(batch)}, step=0)
    assert all(torch.isfinite(value).all() for value in metrics.values())
    assert any(
        not torch.equal(before, after)
        for before, after in zip(critic_before, (p for module in agent.critic_modules for p in module.parameters()))
    )
    agent.save(tmp_path)
    loaded = type(agent).load(tmp_path, device="cpu")
    torch.testing.assert_close(
        agent.act(batch["observation"], batch["future_observation"]), loaded.act(batch["observation"], batch["future_observation"])
    )


@pytest.mark.parametrize("stage", ["actor", "critic"])
@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_update_rejects_nonfinite_training_metrics(monkeypatch, stage, value):
    agent = make_state_agent()
    monkeypatch.setattr(agent, f"update_{stage}", lambda *args: {f"{stage}_loss": torch.tensor(value)})
    with pytest.raises(FloatingPointError, match="non-finite training metrics at update 43"):
        agent.update({"train": StaticReplayBuffer(make_batch())}, step=42)


def test_random_actor_goals_do_not_advance_training_replay():
    agent = make_state_agent(actor_random_goal_prob=1.0)
    batch = make_batch()
    random_batch = make_batch()
    random_batch["observation"] = torch.full_like(random_batch["observation"], 17.0)
    replay = StaticReplayBuffer(batch, random_batch)
    captured = {}

    def capture_actor(obs, action, goals):
        del obs, action
        captured["goals"] = goals.clone()
        return {"actor": torch.zeros(())}

    def skip_critic(obs, action, waypoints, goals, waypoint_offsets):
        del obs, action, waypoints, goals, waypoint_offsets
        return {"critic": torch.zeros(())}

    agent.update_actor = capture_actor
    agent.update_critic = skip_critic
    agent.update({"train": replay}, step=0)

    assert replay.sample_calls == 1
    assert replay.random_sample_calls == 1
    torch.testing.assert_close(captured["goals"], random_batch["observation"])


def test_random_actor_goals_preserve_critic_training():
    critics = []
    for probability in [0.0, 0.25]:
        torch.manual_seed(23)
        agent = make_state_agent(actor_random_goal_prob=probability)
        replay = StaticReplayBuffer(make_batch())
        for step in range(8):
            agent.update({"train": replay}, step)
        assert replay.sample_calls == 8
        critics.append({key: value.clone() for key, value in agent._model._critic.state_dict().items()})
    for key in critics[0]:
        torch.testing.assert_close(critics[0][key], critics[1][key], rtol=0, atol=0)


def test_random_observations_preserve_worker_coverage_and_rng(tmp_path):
    paths = []
    for worker in range(8):
        path = tmp_path / f"episode_{worker}.npz"
        np.savez(
            path,
            observation=np.full((9, 5), worker, dtype=np.float32),
            action=np.zeros((9, 2), dtype=np.float32),
            physics=np.zeros((9, 1), dtype=np.float32),
            discount=np.ones((9, 1), dtype=np.float32),
        )
        paths.append(path)
    replay = ParallelBuffer(paths, load_trajectories, batch_size=16, frame_stack=1, obs_type="state", num_workers=8)
    workers, random_goals = [], []
    for _ in range(8):
        batch = replay.sample(16)
        workers.append(int(batch["observation"][0, 0]))
        rng_before = torch.get_rng_state()
        random_goals.append(replay.sample_random_observations(16))
        assert torch.equal(rng_before, torch.get_rng_state())
    assert workers == list(range(8))
    assert set(torch.cat(random_goals)[:, 0].tolist()) == set(range(8))


def test_model_goal_zero_apis():
    model = make_state_agent()._model.eval()
    states = torch.randn(3, 5)
    goals = torch.randn(3, 5)
    assert model.state_representations(states).shape == (2, 3, 8)
    assert model.critic(states, torch.randn(3, 2), goals).shape == (2, 3)
    raw_scores = model.reachability(states, goals)
    assert raw_scores.shape == (3,)
    expected_distances = reference_mrn(model.state_representations(states), model.state_representations(goals), 2).max(dim=0).values
    torch.testing.assert_close(model.state_distance(states, goals), expected_distances)
    torch.testing.assert_close(raw_scores, model.critic(states, model.act(states, goals), goals).min(dim=0).values)
    assert model.act(states, goals).shape == (3, 2)
    with pytest.raises(ValueError, match="equally sized"):
        model.reachability(states, goals[:2])


@pytest.mark.parametrize("batch_size", [1, 4, 64])
def test_state_distances_are_actor_independent_and_pairwise_consistent(monkeypatch, batch_size):
    torch.manual_seed(17)
    model = make_state_agent()._model.eval()
    states = torch.randn(5, 5)
    goals = torch.randn(3, 5)
    expected = reference_mrn(model.state_representations(states)[:, :, None], model.state_representations(goals)[:, None, :], 2)
    expected = expected.max(dim=0).values

    def unexpected_action_path(*args, **kwargs):
        raise AssertionError("State distances must not use the actor or state-action encoder")

    for module in (model._actor, model._actor_encoder, model._phi_encoder, model._critic.phi):
        monkeypatch.setattr(module, "forward", unexpected_action_path)

    distances = model.pairwise_state_distances(states, goals, batch_size)
    assert distances.shape == (5, 3)
    assert distances.device.type == "cpu" and distances.dtype == torch.float32
    torch.testing.assert_close(distances, expected)
    torch.testing.assert_close(model.state_distance(states[:3], goals), distances[:3].diagonal())

    square = model.pairwise_state_distances(states, states, batch_size)
    assert (square >= 0).all()
    torch.testing.assert_close(square.diagonal(), torch.zeros(5), atol=1e-7, rtol=0)
    assert not torch.allclose(square, square.T)
    # For every intermediate j, d(i, k) <= d(i, j) + d(j, k).
    assert (square[:, None, :] <= square[:, :, None] + square[None, :, :] + 1e-6).all()


def test_impala_small_same_pool_normalization_and_independent_towers():
    increasing = torch.arange(1, 17, dtype=torch.float32).reshape(1, 1, 4, 4)
    torch.testing.assert_close(
        TFSameMaxPool2d()(increasing),
        torch.tensor([[[[11.0, 12.0], [15.0, 16.0]]]]),
    )
    space = gymnasium.spaces.Box(0, 255, shape=(3, 64, 64), dtype=np.uint8)
    encoder = ImpalaSmallEncoderArchiConfig().build(space)
    captured = []
    handle = encoder.stacks[0].input_conv.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0]))
    assert encoder(torch.full((2, 3, 64, 64), 255, dtype=torch.uint8)).shape == (2, 512)
    handle.remove()
    torch.testing.assert_close(captured[0], torch.ones_like(captured[0]))
    assert all(module.bias is None or torch.count_nonzero(module.bias) == 0 for module in encoder.modules() if hasattr(module, "bias"))

    model = MQEModelConfig(
        device="cpu",
        archi=MQEModelArchiConfig(rgb_encoder=ImpalaSmallEncoderArchiConfig()),
    ).build(space, action_dim=2)
    phi_weight = model._phi_encoder.stacks[0].input_conv.weight
    psi_weight = model._psi_encoder.stacks[0].input_conv.weight
    actor_weight = model._actor_encoder.stacks[0].input_conv.weight
    assert len({phi_weight.data_ptr(), psi_weight.data_ptr(), actor_weight.data_ptr()}) == 3
    assert actor_weight.shape[1] == 6


def test_mqe_mlp_uses_jax_gelu_approximation():
    agent = make_state_agent()
    critic_gelus = [module for module in agent._model._critic.modules() if isinstance(module, torch.nn.GELU)]
    actor_gelus = [module for module in agent._model._actor.modules() if isinstance(module, torch.nn.GELU)]
    assert critic_gelus and actor_gelus
    assert all(module.approximate == "tanh" for module in critic_gelus + actor_gelus)


def test_pixel_shared_integer_crop_and_update():
    shape = (3, 16, 16)
    space = gymnasium.spaces.Box(0, 255, shape=shape, dtype=np.uint8)
    config = MQEAgentConfig(
        compile=False,
        model=MQEModelConfig(
            device="cpu",
            archi=MQEModelArchiConfig(
                critic=MQECriticArchiConfig(hidden_dim=8, hidden_layers=1, latent_dim=8, components=2),
                actor=MQEActorArchiConfig(hidden_dim=8, hidden_layers=1),
                rgb_encoder=ImpalaSmallEncoderArchiConfig(),
                augmentator=RandomCropAugmentatorArchiConfig(pad=3),
            ),
        ),
        train=MQEAgentTrainConfig(batch_size=2, augmentation_probability=1.0),
    )
    agent = config.build(space, action_dim=2)
    base = torch.arange(16 * 16, dtype=torch.float32).reshape(1, 1, 16, 16).repeat(2, 3, 1, 1)
    augmented = agent.augment(base, base + 10, base + 30, base + 40)
    for difference, tensor in zip((0, 10, 30, 40), augmented):
        torch.testing.assert_close(tensor - augmented[0], torch.full_like(tensor, difference))
    metrics = agent.update({"train": StaticReplayBuffer(make_batch(2, shape, torch.uint8))}, step=0)
    assert all(torch.isfinite(value).all() for value in metrics.values())


def test_config_validation():
    with pytest.raises(ValueError, match="exactly two"):
        MQECriticArchiConfig(num_parallel=3)
    with pytest.raises(ValueError, match="batch_size"):
        MQEAgentTrainConfig(batch_size=1)
    with pytest.raises(ValueError, match="next_state_sample"):
        MQEAgentTrainConfig(next_state_sample=1.1)


def test_removed_mqe_goal_features_are_rejected():
    with pytest.raises(ValueError, match="extra_forbidden"):
        MQEModelConfig(goal_features={"mode": "full_state"})
