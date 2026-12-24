import gymnasium
import numpy as np
import pytest
import torch

from metamotivo.agents.crl.agent import CRLAgentConfig
from metamotivo.agents.fb.agent import FBAgentConfig
from metamotivo.agents.gas.agent import GASAgentConfig
from metamotivo.agents.gas.dataset import GASDataset
from metamotivo.agents.mqe.agent import MQEAgentConfig
from metamotivo.nn_models import BackwardArchiConfig

GRAPH_AGENTS = [MQEAgentConfig, CRLAgentConfig, FBAgentConfig]
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def small_config(config_class, device, **kwargs):
    if config_class is FBAgentConfig:
        archi = {
            "z_dim": 8,
            "f": {"name": "ForwardArchi", "hidden_dim": 16, "hidden_layers": 1, "embedding_layers": 2},
            "b": {"name": "BackwardArchi", "hidden_dim": 16, "hidden_layers": 1},
            "actor": {"name": "simple", "hidden_dim": 16, "hidden_layers": 1, "embedding_layers": 2},
        }
    else:
        archi = {"actor": {"hidden_dim": 16, "hidden_layers": 1}, "critic": {"hidden_dim": 16, "hidden_layers": 1}}
        archi["critic"]["latent_dim"] = 8
        if config_class is MQEAgentConfig:
            archi["critic"]["components"] = 2
    return config_class(model={"device": device, "archi": archi}, train={"batch_size": 8}, **kwargs)


@pytest.mark.parametrize("config_class", GRAPH_AGENTS)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
def test_default_graph_training_updates_once_per_call(config_class, device):
    torch.set_num_threads(8)
    config = small_config(config_class, device, **({"compile": False} if device == "cpu" else {}))
    assert config.cudagraphs
    space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32)
    agent = config.build(space, 2)
    batch = {
        "observation": torch.randn(8, 5),
        "action": torch.rand(8, 2) * 2 - 1,
        "reward": torch.randn(8, 1),
        "next": {"observation": torch.randn(8, 5), "terminated": torch.zeros(8, 1, dtype=torch.bool)},
        "future_observation": torch.randn(8, 5),
        "intermediate_future_observation": torch.randn(8, 5),
        "intermediate_future_offset": torch.arange(1, 9),
        "uniform_future_observation": torch.randn(8, 5),
    }

    class Replay:
        def sample(self, batch_size):
            assert batch_size == 8
            return batch

    initial = [parameter.detach().clone() for parameter in agent._model.parameters()]
    # Cross the five-update warmup and capture boundary, then replay several times.
    for step in range(12):
        metrics = agent.update({"train": Replay()}, step)
        assert all(torch.isfinite(value).all() for value in metrics.values())
        for optimizer in agent.optimizer_dict.values():
            assert all(float(state["step"]) == step + 1 for state in optimizer["state"].values())
    assert any(not torch.equal(before, after) for before, after in zip(initial, agent._model.parameters()))


@CUDA
def test_fb_learned_encoder_keeps_compilation_without_explicit_capture():
    from tensordict.nn import CudaGraphModule

    config = small_config(FBAgentConfig, "cuda")
    archi = config.model.archi.model_copy(update={"left_encoder": BackwardArchiConfig(hidden_dim=16, hidden_layers=1)})
    config = config.model_copy(update={"model": config.model.model_copy(update={"archi": archi})})
    space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32)
    agent = config.build(space, 2)
    assert not isinstance(agent.update_fb, CudaGraphModule)
    assert hasattr(agent.update_fb, "_torchdynamo_orig_callable")


@CUDA
@pytest.mark.parametrize("stage,objective", [("tdr", "directional"), ("policy", "directional"), ("policy", "goal_iql")])
def test_gas_compiled_cuda_training(stage, objective):
    torch.set_num_threads(8)
    config = GASAgentConfig(
        model={
            "device": "cuda",
            "archi": {"hidden_dim": 16, "hidden_layers": 1, "latent_dim": 3},
            "goal_conditioning": "direction_distance" if objective == "goal_iql" else "direction",
        },
        train={"stage": stage, "batch_size": 8, "horizon": 2, "policy_objective": objective},
    )
    space = gymnasium.spaces.Box(-np.inf, np.inf, shape=(5,), dtype=np.float32)
    agent = config.build(space, 2)
    dataset = GASDataset(
        {
            "observations": torch.randn(16, 5),
            "next_observations": torch.randn(16, 5),
            "actions": torch.rand(16, 2) * 2 - 1,
            "ends": torch.tensor([7] * 8 + [15] * 8),
        },
        [],
    )
    if stage == "policy":
        dataset.prepare(agent._model, 2)
    agent.dataset = dataset
    reference = config.model_copy(update={"compile": False}).build(space, 2)
    reference._model.load_state_dict(agent._model.state_dict())
    reference.dataset = dataset
    for step in range(12):
        np.random.seed(step)
        metrics = agent.update({}, step)
        assert all(torch.isfinite(value).all() for value in metrics.values())
        assert all(float(state["step"]) == step + 1 for state in agent.optimizer.state.values())
        # Directional policy training samples skills inside the compiled loss;
        # its RNG stream differs from eager PyTorch's stream.
        if stage == "tdr" or objective == "goal_iql":
            np.random.seed(step)
            expected = reference.update({}, step)
            for key in metrics:
                torch.testing.assert_close(metrics[key], expected[key], rtol=1e-4, atol=1e-5)
            for actual, expected in zip(agent._model.parameters(), reference._model.parameters()):
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert agent.completed_updates == 12
