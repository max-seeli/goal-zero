import numpy as np
import pytest

from metamotivo.goal_zero.graph import (
    solve_deterministic_mdp,
    temporal_interpolated_reward_weights,
)


def solve_explicit_temporal_mdp(
    adjacency, rewards, discounts, tolerance, iterations, reward_accumulation_discount, interpolate_rewards=False
):
    rewards, discounts = np.asarray(rewards), np.asarray(discounts)
    if interpolate_rewards:
        with np.errstate(divide="ignore"):
            durations = np.log(discounts) / np.log(reward_accumulation_discount)
        a, b = temporal_interpolated_reward_weights(np.maximum(durations, 1), reward_accumulation_discount)
        edge_rewards = a * rewards[:, None] + b * rewards[None, :]
    else:
        edge_rewards = rewards[:, None] * (1 - discounts) / (1 - reward_accumulation_discount)
    return solve_deterministic_mdp(adjacency, edge_rewards, discounts, tolerance, iterations)


@pytest.mark.parametrize("gamma", [0.1, 0.8, 0.995, 0.999, 1 - 1e-10])
@pytest.mark.parametrize("duration", [1, 2, 8, 100])
def test_weights_match_explicit_primitive_rewards(gamma, duration):
    source, destination = temporal_interpolated_reward_weights(duration, gamma)
    t = np.arange(duration)
    np.testing.assert_allclose(source, np.sum(gamma**t * (1 - t / duration)), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(destination, np.sum(gamma**t * t / duration), rtol=1e-8, atol=1e-9)
    if duration == 1:
        assert source == 1
        assert destination == 0


@pytest.mark.parametrize("gamma", [0.5, 0.995, 1 - 1e-10])
def test_fractional_weights_constant_preservation_and_zero_discount(gamma):
    durations = np.array([1.0, 1.001, 2.5, 8.9, 10000.5, np.inf])
    source, destination = temporal_interpolated_reward_weights(durations, gamma)
    # Higher precision keeps the reference subtraction accurate near gamma=1.
    beta = np.longdouble(gamma)
    total = (1 - beta ** durations.astype(np.longdouble)) / (1 - beta)
    np.testing.assert_allclose(source + destination, total, rtol=1e-8, atol=1e-9)
    assert np.isfinite(source).all() and np.isfinite(destination).all()
    assert (source >= 0).all() and (destination >= 0).all()
    assert source[-1] == 1 / (1 - gamma)
    assert destination[-1] == 0


def test_fractional_interpolation_is_consistent_when_splitting_an_affine_edge():
    gamma = 0.995
    first_duration, second_duration = 2.5, 3.75
    start, end = -3.0, 7.0
    middle = start + (end - start) * first_duration / (first_duration + second_duration)
    source, destination = temporal_interpolated_reward_weights(
        np.array([first_duration, second_duration, first_duration + second_duration]), gamma
    )
    split = source[0] * start + destination[0] * middle + gamma**first_duration * (source[1] * middle + destination[1] * end)
    whole = source[2] * start + destination[2] * end
    assert split == pytest.approx(whole, abs=1e-10)


@pytest.mark.parametrize("size", [2, 7])  # Dense and sparse implementations.
@pytest.mark.parametrize("reward_offset", [-10.0, 0.0, 10.0])
def test_interpolated_cycle_matches_analytic_solution(size, reward_offset):
    gamma = 0.8
    destinations = (np.arange(size) + 1) % size
    adjacency = np.zeros((size, size), dtype=bool)
    adjacency[np.arange(size), destinations] = True
    durations = np.resize([1, 2, 8, 200], size)
    discounts = np.zeros((size, size))
    discounts[adjacency] = gamma**durations
    rewards = np.linspace(-2, 3, size) + reward_offset
    edge_rewards = np.array(
        [
            sum(gamma**t * ((1 - t / n) * rewards[i] + t / n * rewards[j]) for t in range(n))
            for i, (j, n) in enumerate(zip(destinations, durations, strict=True))
        ]
    )
    expected = np.linalg.solve(np.eye(size) - discounts, edge_rewards)
    solution = solve_explicit_temporal_mdp(
        adjacency,
        rewards,
        discounts,
        1e-10,
        1000,
        reward_accumulation_discount=gamma,
        interpolate_rewards=True,
    )
    np.testing.assert_allclose(solution.values, expected, atol=1e-8)
    np.testing.assert_array_equal(solution.policy, destinations)


@pytest.mark.parametrize("size", [2, 7])
def test_uniform_reward_and_zero_discounts_preserve_values_and_ties(size):
    gamma = 0.8
    adjacency = np.ones((size, size), bool)
    discounts = np.zeros((size, size))
    discounts[0, 1] = gamma**2.5
    result = solve_explicit_temporal_mdp(
        adjacency,
        np.full(size, -3.0),
        discounts,
        1e-10,
        1000,
        reward_accumulation_discount=gamma,
        interpolate_rewards=True,
    )
    np.testing.assert_allclose(result.values, -3 / (1 - gamma))
    np.testing.assert_array_equal(result.policy, np.zeros(size, dtype=int))


def test_interpolation_validation():
    for duration in [-0.1, 0.99, np.nan, -np.inf]:
        with pytest.raises(ValueError, match="duration >= 1"):
            temporal_interpolated_reward_weights([duration], 0.9)
    for gamma in [0, 1, np.nan]:
        with pytest.raises(ValueError, match="primitive_discount"):
            temporal_interpolated_reward_weights([0.5], gamma)
