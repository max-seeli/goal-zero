import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_step_goal_zero import Replay, backbone

from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.goal_zero import MDPPlannerConfig, UniformDenseGraphConfig, UniformLocalGraphConfig, build_edge_terms, build_graph
from metamotivo.goal_zero.graph import local_adjacency
from scripts.experiments.gas_graph_ablation import (
    DATASET,
    VARIANTS,
    build_manifest,
    paired_problems,
    report,
    result_path,
    submit,
)
from scripts.experiments.profiles import make_train_config
from scripts.utils.launcher_utils import write_json


@pytest.mark.parametrize("mode", ["temporal_constant", "temporal_interpolated"])
def test_uniform_topologies_share_nodes_and_use_unpenalized_temporal_discounts(mode):
    model = backbone("gas")
    local_config = UniformLocalGraphConfig(num_states=12, seed=7, horizon=1)
    dense_config = UniformDenseGraphConfig(**{**local_config.model_dump(), "name": "uniform_dense"})
    local = build_graph(model, {"train": Replay()}, local_config)
    dense = build_graph(model, {"train": Replay()}, dense_config)
    torch.testing.assert_close(local.nodes, dense.nodes)
    np.testing.assert_array_equal(local.adjacency, local_adjacency(local.edge_distances, local_config.horizon)[0])
    np.testing.assert_array_equal(dense.adjacency, ~np.eye(12, dtype=bool))
    assert local.adjacency.sum() < dense.adjacency.sum()
    assert len(local.diagnostics["bridge_edges"]) > 0
    assert len(dense.diagnostics["bridge_edges"]) == 0
    planner = MDPPlannerConfig(mode=mode, primitive_discount=0.8)
    for config in (local_config, dense_config):
        edges = build_edge_terms(local.edge_distances, np.arange(12), np.arange(12), config, planner)
        np.testing.assert_array_equal(edges.weights, edges.durations)
        np.testing.assert_allclose(edges.discounts, 0.8 ** np.maximum(local.edge_distances, 1))


class RewardReplay(Replay):
    def get_ordered_transitions(self):
        return {
            **super().get_ordered_transitions(),
            "next_observations": self.observations,
            "next_physics": self.observations,
            "actions": torch.zeros(len(self.observations), 1),
        }


def test_paired_problems_match_counts_rewards_nodes_and_execution_radius():
    config = GoalZeroEvalConfig(
        env={"name": "ogbench", "domain": DATASET, "task": "task", "seed": 35000},
        graph={"name": "temporal_local", "horizon": 1, "te_threshold": 0.9},
        num_reward_examples=10,
    )
    model, replay = backbone("gas"), {"train": RewardReplay()}
    candidates = paired_problems(model, replay, config)
    assert tuple(c.graph.name for c, _ in candidates) == VARIANTS
    assert len({len(p.offline_nodes) for _, p in candidates}) == 1
    assert len({c.execution_config.local_radius for c, _ in candidates}) == 1
    for candidate, problem in candidates:
        candidate.build()._validate_problem(problem)
        assert problem.reward_examples is candidates[0][1].reward_examples
        assert problem.reward_states is candidates[0][1].reward_states
        restored = GoalZeroEvalConfig.model_validate_json(candidate.model_dump_json())
        assert restored == candidate
    assert candidates[1][0].graph.seed == config.env.seed + 1
    for local_index, dense_index in ((0, 3), (1, 2)):
        local, dense = candidates[local_index][1], candidates[dense_index][1]
        assert local.offline_graph.states is dense.offline_graph.states
        assert local.reward_distances is dense.reward_distances
        assert local.offline_graph.edge_distances is dense.offline_graph.edge_distances
        np.testing.assert_array_equal(dense.offline_graph.adjacency, ~np.eye(len(dense.offline_nodes), dtype=bool))
        assert dense.offline_graph.diagnostics["bridge_edges"].shape == (0, 2)
    assert "retained_indices" not in candidates[1][1].offline_graph.diagnostics
    rebuilt = build_graph(model, replay, candidates[3][0].graph)
    torch.testing.assert_close(rebuilt.nodes, candidates[0][1].offline_nodes)
    np.testing.assert_array_equal(rebuilt.adjacency, candidates[3][1].offline_graph.adjacency)


def saved_runs(tmp_path):
    directories = []
    for seed in (3, 4):
        directory = tmp_path / f"seed_{seed}"
        config = make_train_config("gas", DATASET, {"agent.train.horizon": 16}, seed, str(directory))
        write_json(directory / "config.json", config.model_dump())
        for step in (800_000, 1_000_000):
            (directory / "checkpoints" / "policy" / f"step_{step}" / "model").mkdir(parents=True)
        directories.append(directory)
    return directories


def test_manifest_uses_frozen_gas_full_dataset_custom_rewards_and_paired_reporting(tmp_path):
    manifest = json.loads(json.dumps(build_manifest(saved_runs(tmp_path), tmp_path / "ablation", steps=(800_000, 1_000_000), episodes=2)))
    assert len(manifest["jobs"]) == 4
    assert manifest["variants"] == list(VARIANTS)
    for run in manifest["runs"]:
        config = GoalZeroEvalConfig.model_validate_json(json.dumps(run["evaluation"]))
        assert config.graph.te_threshold == 0.9
        assert config.graph.horizon == 16
        assert config.env.seed == run["seed"] * 10_000 + 5000
        assert len(config.tasks) == 4
        assert all(task.maze_size == "giant" for task in config.tasks)
        assert config.planner.mode == "temporal_constant"
        assert config.planner.primitive_discount == 0.995
        assert run["data"]["load_n_episodes"] is None
    for item in manifest["jobs"]:
        seed = manifest["runs"][item["run"]]["seed"]
        variants = {}
        for index, name in enumerate(VARIANTS):
            score = seed + item["step"] / 1_000_000 + index * 10
            tasks = {task["task_id"]: score for task in manifest["runs"][item["run"]]["evaluation"]["tasks"]}
            variants[name] = {"task_scores": tasks}
        write_json(result_path(manifest, item), {**item, "seed": seed, "variants": variants})
    result = report(manifest)
    assert result["variants"]["temporal_local"]["mean"] == pytest.approx(4.4)
    assert result["variants"]["temporal_local"]["seed_means"] == {"3": 3.9, "4": 4.9}
    assert result["paired_differences"]["uniform_local_minus_temporal_local"]["mean"] == pytest.approx(10)
    assert result["paired_differences"]["uniform_dense_minus_uniform_local"]["mean"] == pytest.approx(10)
    assert result["paired_differences"]["temporal_dense_minus_temporal_local"]["mean"] == pytest.approx(30)
    assert result["paired_differences"]["uniform_dense_minus_temporal_dense"]["mean"] == pytest.approx(-10)
    result_path(manifest, manifest["jobs"][0]).unlink()
    with pytest.raises(FileNotFoundError):
        report(manifest)


def test_submission_only_evaluates_existing_checkpoints_and_reports(monkeypatch, tmp_path):
    manifest = build_manifest(saved_runs(tmp_path), tmp_path / "ablation", steps=(1_000_000,))
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=f"{100 + len(commands)}\n")

    monkeypatch.setattr("scripts.utils.launcher_utils.subprocess.run", fake_run)
    assert submit(manifest) == {"evaluate": ["101"], "report": ["102"]}
    assert "--array=0-1" in commands[0]
    assert "scripts.experiments.gas_graph_ablation worker" in commands[0][-1]
    assert "--stage evaluate" in commands[0][-1]
    assert "--dependency=afterok:101" in commands[1]
    assert "scripts.experiments.gas_graph_ablation report" in commands[1][-1]
    for command in commands:
        assert "--time=24:00:00" in command and "--gpus=1" in command
        assert "--cpus-per-task=8" in command and "--mem-per-cpu=4G" in command
    assert json.loads((tmp_path / "ablation/manifest.json").read_text())["dataset"] == DATASET
