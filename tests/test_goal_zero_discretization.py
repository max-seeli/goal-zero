import torch
from test_step_goal_zero import Replay, backbone

from metamotivo.buffers.parallel import ParallelBuffer
from metamotivo.buffers.transition import DictBuffer
from metamotivo.goal_zero import UniformTrustGraphConfig, build_graph


def test_replay_buffers_expose_all_available_next_observations():
    observations = torch.tensor([[1.0], [2.0], [3.0]])
    buffer = DictBuffer({"action": torch.zeros(3, 1), "next": {"observation": observations}})
    torch.testing.assert_close(buffer.get_full_observations(), observations)

    storage = {
        "observation": torch.tensor([[0.0], [1.0], [2.0], [10.0], [11.0]]).numpy(),
        "action": torch.zeros(5, 1).numpy(),
        "truncated": torch.tensor([False, False, True, False, True]).numpy(),
    }
    parallel = ParallelBuffer(
        episode_fns=("episode",),
        load_fn=lambda episode_fns, obs_type: storage,
        batch_size=2,
        frame_stack=1,
        obs_type="state",
        num_workers=0,
    )
    torch.testing.assert_close(parallel.get_full_observations(), torch.tensor([[1.0], [2.0], [11.0]]))


def test_uniform_nodes_use_explicit_seed_independent_of_global_rng():
    model = backbone("gas")
    cfg = UniformTrustGraphConfig(num_states=20, seed=7)
    first = build_graph(model, {"train": Replay()}, cfg)
    torch.manual_seed(431)
    second = build_graph(model, {"train": Replay()}, cfg)
    torch.testing.assert_close(first.nodes, second.nodes)
    assert len(first.nodes.unique(dim=0)) < len(first.nodes)
