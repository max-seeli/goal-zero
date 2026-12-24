import numpy as np
import pytest
import torch

from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.evaluations.goal_conditioned import GoalConditionedEvalConfig
from metamotivo.evaluations.reward_inference import RewardInferenceEvalConfig


class OneStepEnv:
    def reset(self, *, seed):
        return np.array([0.0, 0.0], dtype=np.float32), {"goal": np.array([2.0, 3.0], dtype=np.float32)}

    def step(self, action):
        np.testing.assert_array_equal(action, [0.0])
        return np.zeros(2, dtype=np.float32), 1.0, False, False, {"success": True}

    def close(self):
        pass


class RewardModel(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.labels = None

    def reward_inference(self, next_obs, reward):
        self.labels = reward.clone()
        return reward.mean().reshape(1, 1)

    def act(self, obs, z, mean=True):
        assert z.item() == 3.0
        return torch.zeros(1, 1)


class Replay:
    def get_ordered_transitions(self):
        return {
            "actions": torch.zeros(2, 1),
            "next_observations": torch.zeros(2, 2),
            "next_physics": torch.tensor([[1.0], [2.0]]),
        }


def test_reward_inference_labels_examples_once_and_rolls_out(monkeypatch):
    env = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="task", seed=1)
    monkeypatch.setattr(OGBenchEnvConfig, "evaluation_task", lambda self, task: OneStepEnv())
    monkeypatch.setattr(OGBenchEnvConfig, "reward_labels", lambda self, task, examples: examples.physics[:, 0])
    model = RewardModel()
    config = RewardInferenceEvalConfig(
        env=env,
        tasks=["task"],
        num_episodes=2,
        num_reward_examples=2,
        reward_scale=2.0,
        reward_shift=0.0,
    )
    metrics, scalars = config.build().run(
        timestep=0, agent_or_model=type("Agent", (), {"_model": model})(), replay_buffer={"train": Replay()}, logger=None
    )
    torch.testing.assert_close(model.labels, torch.tensor([[2.0], [4.0]]))
    assert metrics["task"]["success"] == [1.0, 1.0]
    assert scalars["eval/reward"] == 1.0


@pytest.mark.parametrize("goal", [None, torch.tensor([9.0, 10.0])])
def test_goal_search_uses_final_goal_to_select_latent_goals(goal):
    env = OGBenchEnvConfig(domain="antmaze-medium-navigate-v0", task="task")
    evaluator = GoalConditionedEvalConfig(env=env, tasks=["task"]).build()

    class Model:
        device = "cpu"

        def state_representations(self, observation):
            return observation[:, None, :]

        def act_latent_goal(self, observation, goal, mean=True):
            torch.testing.assert_close(goal, torch.tensor([[4.0, 5.0]]))
            return torch.zeros(1, 1)

    class Controller:
        def reset(self, source, target):
            np.testing.assert_array_equal(source, [0.0, 0.0])
            np.testing.assert_array_equal(target, [2.0, 3.0] if goal is None else [9.0, 10.0])

        def plan(self, source):
            np.testing.assert_array_equal(source, [0.0, 0.0])
            return np.array([4.0, 5.0])

    result = evaluator._run_episode(OneStepEnv(), Model(), Controller(), 7, goal=goal)
    assert result == {"reward": 1.0, "length": 1.0, "success": 1.0, "evaluation_seed": 7.0}
