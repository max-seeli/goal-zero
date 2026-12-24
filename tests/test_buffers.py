import numpy as np
import pytest
import torch

from metamotivo.buffers.parallel import Buffer, ParallelBuffer
from metamotivo.buffers.transition import DictBuffer
from metamotivo.data_loading.ogbench import OGBenchDataConfig


def test_fixed_replay_copies_data_and_samples_aligned_nested_fields():
    observations = np.arange(6, dtype=np.float32)[:, None]
    replay = DictBuffer({
        "observation": observations,
        "action": observations + 10,
        "next": {"observation": observations + 1, "terminated": np.zeros((6, 1), dtype=bool)},
    })
    observations[:] = -100
    batch = replay.sample(32)
    assert len(replay) == 6
    assert torch.all(batch["observation"] >= 0)
    torch.testing.assert_close(batch["action"], batch["observation"] + 10)
    torch.testing.assert_close(batch["next"]["observation"], batch["observation"] + 1)
    assert batch["next"]["terminated"].dtype == torch.bool


def test_frame_stacks_repeat_episode_starts_without_crossing_boundaries(monkeypatch):
    observations = np.array([0, 1, 2, 100, 101], dtype=np.float32)[:, None]
    storage = {
        "observation": observations,
        "physics": observations,
        "action": observations + 1,
        "terminated": np.zeros((5, 1), dtype=bool),
        "truncated": np.array([False, False, True, False, True]),
    }
    replay = Buffer(episode_fns=[], load_fn=lambda files, obs_type: storage, batch_size=3, frame_stack=3, future=1.0)
    monkeypatch.setattr(np.random, "choice", lambda values, size: np.array([0, 1, 3]))
    batch = replay._sample()
    np.testing.assert_array_equal(batch["observation"], [[0, 0, 0], [0, 0, 1], [100, 100, 100]])
    np.testing.assert_array_equal(batch["next"]["observation"], [[0, 0, 1], [0, 1, 2], [100, 100, 101]])


@pytest.mark.parametrize("batch_size,consumed", [(2, 1), (8, 2), (10, 3)])
def test_parallel_sampling_consumes_only_required_batches(batch_size, consumed):
    replay = ParallelBuffer([], lambda files, obs_type: {}, batch_size=4, num_workers=0)
    replay._replay_iter = iter([
        {"action": torch.full((4, 1), float(i)), "next": {"observation": torch.full((4, 1), float(i + 10))}}
        for i in range(4)
    ])
    batch = replay.sample(batch_size)
    assert batch["action"].shape == (batch_size, 1)
    torch.testing.assert_close(batch["next"]["observation"], batch["action"] + 10)
    assert next(replay._replay_iter)["action"][0, 0] == consumed


@pytest.mark.parametrize("frame_stack", [1, 3])
def test_ordered_access_and_both_samplers_use_identical_transitions(tmp_path, monkeypatch, frame_stack):
    domain = "antmaze-medium-navigate-v0"
    folder = tmp_path / domain / "buffer"
    folder.mkdir(parents=True)
    for index, length in enumerate([3, 4]):
        states = (np.arange(length) + 100 * index).astype(np.float32)[:, None]
        discount = np.ones((length, 1), dtype=np.float32)
        discount[-1] = 0
        np.savez(folder / f"episode_{index}.npz", observation=states, action=states + 10, physics=states * 2, discount=discount)
    config = OGBenchDataConfig(domain=domain, dataset_root=str(tmp_path), sort_episodes=True, num_workers=0, future=1.0)
    fixed = config.build("cpu", 8, frame_stack)["train"]
    parallel = config.model_copy(update={"buffer_type": "parallel"}).build("cpu", 8, frame_stack)["train"]

    np.random.seed(17)
    torch_state = torch.get_rng_state().clone()
    ordered = parallel.get_ordered_transitions()
    assert np.random.random() == np.random.RandomState(17).random_sample()
    assert torch.equal(torch.get_rng_state(), torch_state)
    torch.testing.assert_close(ordered["ends"], torch.tensor([1, 1, 4, 4, 4]))
    torch.testing.assert_close(fixed.get_full_observations(), ordered["next_observations"])

    torch.manual_seed(23)
    positions = torch.randint(5, (8,)).numpy()
    torch.manual_seed(23)
    fixed_batch = fixed.sample(8)
    monkeypatch.setattr(np.random, "choice", lambda values, size: values[positions])
    parallel_batch = parallel.sample(8)
    for batch in [fixed_batch, parallel_batch]:
        torch.testing.assert_close(batch["observation"], ordered["observations"][positions])
        torch.testing.assert_close(batch["action"], ordered["actions"][positions])
        torch.testing.assert_close(batch["physics"], ordered["physics"][positions])
        torch.testing.assert_close(batch["next"]["observation"], ordered["next_observations"][positions])
        torch.testing.assert_close(batch["next"]["physics"], ordered["next_physics"][positions])
        expected_terminated = torch.tensor([False, True, False, False, True])[positions, None]
        torch.testing.assert_close(batch["next"]["terminated"], expected_terminated)
