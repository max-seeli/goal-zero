import numpy as np
import pytest

from metamotivo.goal_zero.graph import MDPPlannerConfig, solve_deterministic_mdp, temporal_interpolated_reward_weights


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


@pytest.mark.parametrize("size", [2, 7])  # Exercise dense and sparse Bellman branches.
@pytest.mark.parametrize("reward", [-2.0, 0.0, 1.0])
def test_constant_reward_rate_is_independent_of_duration(size, reward):
    gamma = 0.8
    adjacency = np.zeros((size, size), dtype=bool)
    adjacency[np.arange(size), (np.arange(size) + 1) % size] = True
    discounts = np.zeros((size, size))
    discounts[adjacency] = gamma ** np.linspace(1, 8, size)
    solution = solve_explicit_temporal_mdp(
        adjacency,
        np.full(size, reward),
        discounts,
        1e-10,
        1000,
        reward_accumulation_discount=gamma,
    )
    np.testing.assert_allclose(solution.values, reward / (1 - gamma), atol=1e-8)
    np.testing.assert_array_equal(solution.policy, (np.arange(size) + 1) % size)


@pytest.mark.parametrize("size", [2, 7])
def test_accumulated_rewards_match_analytic_cycle(size):
    gamma = 0.5
    durations = np.resize([0.0, 2.5, 8.0, 1500.0], size)
    durations = np.maximum(durations, 1)
    adjacency = np.zeros((size, size), dtype=bool)
    adjacency[np.arange(size), (np.arange(size) + 1) % size] = True
    discounts = np.zeros((size, size))
    discounts[adjacency] = gamma**durations
    rewards = np.linspace(-1, 3, size)
    accumulated = rewards * (1 - gamma**durations) / (1 - gamma)
    expected = np.linalg.solve(np.eye(size) - discounts, accumulated)
    solution = solve_explicit_temporal_mdp(
        adjacency,
        rewards,
        discounts,
        1e-10,
        1000,
        reward_accumulation_discount=gamma,
    )
    np.testing.assert_allclose(solution.values, expected, atol=1e-8)


def test_sparse_accumulation_handles_zero_continuations_and_ties():
    adjacency = np.ones((6, 6), dtype=bool)
    discounts = np.zeros((6, 6))
    discounts[0, 1] = 0.5
    rewards = np.array([-1, 2, 0, -3, 1, 0])
    result = solve_explicit_temporal_mdp(
        adjacency,
        rewards,
        discounts,
        1e-10,
        1000,
        reward_accumulation_discount=0.5,
    )
    np.testing.assert_allclose(result.values, [1, 4, 0, -6, 2, 0])
    np.testing.assert_array_equal(result.policy, [1, 0, 0, 0, 0, 0])


def test_solver_modes_and_discount_validation():
    for mode in ("one_step", "temporal_constant", "temporal_interpolated"):
        MDPPlannerConfig(mode=mode)
    for gamma in (0, 1, float("nan")):
        with pytest.raises(ValueError):
            MDPPlannerConfig(primitive_discount=gamma)
