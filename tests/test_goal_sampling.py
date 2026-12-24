import numpy as np
import pytest
import torch

from metamotivo.buffers.parallel import Buffer
from metamotivo.data_loading.ogbench import OGBenchDataConfig


def make_storage():
    observations = np.concatenate([np.arange(5), 100 + np.arange(5)]).astype(np.float32)[:, None]
    truncated = np.zeros((10, 1), dtype=bool)
    truncated[[4, 9]] = True
    return {
        "observation": observations,
        "action": np.zeros((10, 1), dtype=np.float32),
        "physics": observations.copy(),
        "terminated": np.zeros((10, 1), dtype=bool),
        "truncated": truncated,
    }


def test_geometric_and_uniform_goals_do_not_cross_episodes():
    np.random.seed(23)
    storage = make_storage()
    buffer = Buffer(
        episode_fns=("synthetic",),
        load_fn=lambda files, obs_type: copy_storage(storage),
        batch_size=256,
        frame_stack=1,
        obs_type="state",
        future=0.5,
        sample_uniform_future=True,
    )
    batch = buffer._sample()
    current = batch["observation"][:, 0]
    geometric = batch["future_observation"][:, 0]
    uniform = batch["uniform_future_observation"][:, 0]

    assert np.all((current // 100) == (geometric // 100))
    assert np.all((current // 100) == (uniform // 100))
    assert np.all(geometric > current)
    assert np.all(uniform > current)
    assert np.all((geometric % 100) <= 4)
    assert np.all((uniform % 100) <= 4)


def test_independent_geometric_actor_goals_do_not_cross_episodes():
    np.random.seed(27)
    storage = make_storage()
    buffer = Buffer(
        episode_fns=("synthetic",),
        load_fn=lambda files, obs_type: copy_storage(storage),
        batch_size=256,
        frame_stack=1,
        obs_type="state",
        future=0.9,
        actor_future=0.9,
    )
    batch = buffer._sample()
    current = batch["observation"][:, 0]
    critic_goals = batch["future_observation"][:, 0]
    actor_goals = batch["actor_future_observation"][:, 0]

    assert np.all((current // 100) == (actor_goals // 100))
    assert np.all(actor_goals > current)
    assert np.any(actor_goals != critic_goals)


def test_uniform_future_preserves_frame_stack_layout():
    np.random.seed(29)
    storage = make_storage()
    buffer = Buffer(
        episode_fns=("synthetic",),
        load_fn=lambda files, obs_type: copy_storage(storage),
        batch_size=64,
        frame_stack=3,
        obs_type="state",
        future=0.5,
        sample_uniform_future=True,
    )
    batch = buffer._sample()
    assert batch["observation"].shape == (64, 3)
    assert batch["future_observation"].shape == (64, 3)
    assert batch["uniform_future_observation"].shape == (64, 3)
    assert np.all(batch["uniform_future_observation"][:, -1] > batch["observation"][:, -1])
    assert np.all((batch["uniform_future_observation"][:, -1] // 100) == (batch["observation"][:, -1] // 100))


def test_uniform_future_matches_ogbench_interpolate_then_round(monkeypatch):
    storage = make_storage()
    buffer = Buffer(
        episode_fns=("synthetic",),
        load_fn=lambda files, obs_type: copy_storage(storage),
        batch_size=5,
        frame_stack=1,
        obs_type="state",
        future=0.5,
        sample_uniform_future=True,
    )
    monkeypatch.setattr(np.random, "choice", lambda values, size: np.zeros(size, dtype=np.int64))
    monkeypatch.setattr(np.random, "geometric", lambda p, size: np.ones(size, dtype=np.int64))
    distances = np.array([0.0, 0.24, 0.5, 0.76, 0.999])
    monkeypatch.setattr(np.random, "random", lambda size: distances.copy())

    batch = buffer._sample()

    expected_offsets = np.round(1 * distances + 4 * (1 - distances)).astype(np.int64)
    np.testing.assert_array_equal(batch["uniform_future_observation"][:, 0], expected_offsets)


def test_intermediate_future_is_capped_at_value_goal_and_preserves_stack():
    np.random.seed(31)
    storage = make_storage()
    buffer = Buffer(
        episode_fns=("synthetic",),
        load_fn=lambda files, obs_type: copy_storage(storage),
        batch_size=256,
        frame_stack=3,
        obs_type="state",
        future=0.5,
        intermediate_future=0.9,
    )
    batch = buffer._sample()
    current = batch["observation"][:, -1]
    waypoint = batch["intermediate_future_observation"][:, -1]
    goal = batch["future_observation"][:, -1]
    offsets = batch["intermediate_future_offset"]

    assert batch["intermediate_future_observation"].shape == (256, 3)
    assert offsets.dtype == np.int64
    assert np.all(waypoint == current + offsets)
    assert np.all(current < waypoint)
    assert np.all(waypoint <= goal)
    assert np.all((current // 100) == (waypoint // 100))


def test_intermediate_future_validates_discounts_and_rejects_dict_buffer(tmp_path):
    with pytest.raises(ValueError, match="future to be in"):
        OGBenchDataConfig(
            domain="antmaze-medium-navigate-v0",
            dataset_root=str(tmp_path),
            future=1.0,
            intermediate_future=0.95,
        )
    config = OGBenchDataConfig(
        domain="antmaze-medium-navigate-v0",
        dataset_root=str(tmp_path),
        buffer_type="dict",
        intermediate_future=0.95,
    )
    with pytest.raises(ValueError, match="buffer_type='parallel'"):
        config.build("cpu", batch_size=2, frame_stack=1)


def copy_storage(storage):
    return {key: value.copy() for key, value in storage.items()}


def test_uniform_future_rejects_dict_buffer(tmp_path):
    config = OGBenchDataConfig(
        domain="antmaze-medium-navigate-v0",
        dataset_root=str(tmp_path),
        buffer_type="dict",
        sample_uniform_future=True,
    )
    with pytest.raises(ValueError, match="buffer_type='parallel'"):
        config.build("cpu", batch_size=2, frame_stack=1)


def test_ogbench_data_root_accepts_parent_directory(tmp_path):
    domain = "antmaze-medium-navigate-v0"
    replay_path = tmp_path / "ogbench" / domain / "buffer"
    replay_path.mkdir(parents=True)
    episode_path = replay_path / "episode_000000_2.npz"
    episode_path.touch()

    config = OGBenchDataConfig(
        domain=domain,
        dataset_root=str(tmp_path),
        buffer_type="parallel",
        num_workers=0,
    )
    replay = config.build("cpu", batch_size=2, frame_stack=1)

    assert replay["train"].loader.dataset.episode_fns == [episode_path]


def test_ogbench_defaults_to_the_complete_extracted_dataset():
    config = OGBenchDataConfig(
        domain="antmaze-medium-navigate-v0",
        dataset_root="/unused",
    )
    assert config.load_n_episodes is None


@pytest.mark.parametrize("buffer_type", ["dict", "parallel"])
def test_replay_preserves_transition_alignment_across_unequal_episodes(tmp_path, buffer_type):
    from metamotivo.evaluations.reward_examples import sample_reward_examples

    domain = "antmaze-medium-navigate-v0"
    folder = tmp_path / domain / "buffer"
    folder.mkdir(parents=True)
    for index, (start, length) in enumerate([(0, 3), (100, 5)]):
        states = np.arange(start, start + length, dtype=np.float32)[:, None]
        np.savez(
            folder / f"episode_{index}.npz",
            observation=states,
            physics=states * 10,
            action=states + 1000,
            discount=np.ones((length, 1), dtype=np.float32),
        )
    config = OGBenchDataConfig(
        domain=domain, dataset_root=str(tmp_path), buffer_type=buffer_type, sort_episodes=True, num_workers=0,
    )
    replay = config.build("cpu", batch_size=4, frame_stack=1)
    transitions = replay["train"].get_ordered_transitions()
    expected = np.array([1, 2, 101, 102, 103, 104], dtype=np.float32)
    np.testing.assert_array_equal(transitions["next_observations"][:, 0], expected)
    np.testing.assert_array_equal(transitions["next_physics"][:, 0], expected * 10)
    np.testing.assert_array_equal(transitions["actions"][:, 0], expected + 1000)
    examples = sample_reward_examples(replay, 20, seed=7)
    np.testing.assert_array_equal(examples.physics, examples.observations * 10)


def test_pixel_replay_uses_visual_dataset_and_stacks_frames(tmp_path):
    domain = "antmaze-medium-navigate-v0"
    folder = tmp_path / "ogbench" / f"visual-{domain}" / "buffer"
    folder.mkdir(parents=True)
    values = np.arange(4, dtype=np.float32)[:, None]
    pixels = np.broadcast_to(values.astype(np.uint8)[:, :, None, None], (4, 3, 2, 2))
    np.savez(
        folder / "episode.npz", observation=values, pixels=pixels, physics=values,
        action=values, discount=np.ones((4, 1), dtype=np.float32),
    )
    config = OGBenchDataConfig(domain=domain, dataset_root=str(tmp_path), obs_type="pixels", num_workers=0)
    batch = config.build("cpu", batch_size=8, frame_stack=2)["train"].sample(8)
    assert batch["observation"].shape == (8, 6, 2, 2)
    assert batch["observation"].dtype == torch.uint8
    np.testing.assert_array_equal(batch["next"]["observation"][:, -1, 0, 0], batch["action"][:, 0])
    np.testing.assert_array_equal(batch["observation"][:, -1, 0, 0] + 1, batch["action"][:, 0])


def test_ogbench_data_root_rejects_missing_replay(tmp_path):
    config = OGBenchDataConfig(
        domain="antmaze-medium-navigate-v0",
        dataset_root=str(tmp_path),
        buffer_type="parallel",
        num_workers=0,
    )

    with pytest.raises(FileNotFoundError, match="No .npz replay episodes"):
        config.build("cpu", batch_size=2, frame_stack=1)


def test_episode_selection_preserves_order_and_optional_limit():
    from metamotivo.data_loading.base import select_episode_files

    files = ["episode_02.npz", "episode_00.npz", "episode_01.npz"]
    config = OGBenchDataConfig(domain="cube-single-play-v0", dataset_root="/tmp/data", load_n_episodes=2)
    assert select_episode_files(files, config) == files[:2]
    ordered = config.model_copy(update={"sort_episodes": True})
    assert select_episode_files(files, ordered) == sorted(files)[:2]
    assert select_episode_files(files, ordered.model_copy(update={"load_n_episodes": None})) == sorted(files)
    with pytest.raises(ValueError, match="extra_forbidden"):
        OGBenchDataConfig(**config.model_dump(), episode_selection="balanced_deciles")
