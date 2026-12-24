import json

import pytest
import torch
from test_gas_graph_ablation import RewardReplay
from test_step_goal_zero import backbone

from metamotivo.envs.maze_custom import ANTMAZE_REWARD_TASKS
from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig
from metamotivo.evaluations.reward_examples import label_reward_examples
from scripts.experiments.exact_node_rewards import build_manifest, submit
from scripts.experiments.workflow import evaluation_config, train_config_for
from scripts.utils.launcher_utils import write_json


class PhysicsReplay(RewardReplay):
    def get_ordered_transitions(self):
        data = super().get_ordered_transitions()
        return {**data, "physics": self.observations + 100, "next_physics": self.observations + 200}


@pytest.mark.parametrize("graph_name", ["temporal_local", "uniform_local"])
@pytest.mark.parametrize("custom", [False, True])
def test_exact_node_rewards_use_representative_physics_and_task_transform(graph_name, custom, monkeypatch):
    task = ANTMAZE_REWARD_TASKS["large"][0] if custom else "antmaze-large-stitch-singletask-task1-v0"
    config = GoalZeroEvalConfig(
        env={"domain": "antmaze-large-stitch-v0", "task": "task"},
        tasks=[task],
        graph={"name": graph_name, "horizon": 1, **({"num_states": 8} if graph_name == "uniform_local" else {})},
        num_reward_examples=12,
        reward_scale=2,
        reward_shift=1,
        node_reward_source="exact",
        planner={"primitive_discount": 0.8},
    )
    if not custom:
        # Native labels must use physics, not observation coordinates or next physics.
        monkeypatch.setattr(type(config.env), "get_relabel_fn", lambda self, task: lambda physics: physics[:, 0])
    model, replay = backbone("gas"), {"train": PhysicsReplay()}
    evaluation = config.build()
    problem = evaluation.prepare_problem(model, replay)
    resident = problem.to("cpu")
    assert resident.node_examples is problem.node_examples
    evaluation._validate_problem(problem)
    indices = problem.offline_graph.diagnostics["representative_indices"]
    offset = 100 if graph_name == "temporal_local" else 200
    torch.testing.assert_close(problem.node_examples.physics, replay["train"].observations[indices] + offset)
    controller = evaluation.prepare_task(model, resident, task)
    expected = label_reward_examples(config.env, task, problem.node_examples, 2, 1)
    torch.testing.assert_close(controller.offline_rewards, expected)
    kernel = controller.reward_model.predict_distances(problem.reward_distances)
    assert not torch.allclose(kernel, expected)
    assert config.model_validate_json(config.model_dump_json()) == config


def test_manifest_preserves_confirmation_protocol_and_submits_evaluation_only(tmp_path, monkeypatch):
    source_root = tmp_path / "goal_zero_custom"
    source = {
        "root": str(source_root), "method": "gas", "dataset": "antmaze-large-stitch-v0",
        "mode": "goal_zero_custom", "trials": [{}], "planning": [{"reward_model.bandwidth": 4.0}],
        "checkpoints": [800_000, 900_000, 1_000_000], "reward_shift": 1.0,
        "confirmation": [{"seed": seed} for seed in range(3, 8)], "final_seeds": list(range(3, 8)), "screening": [],
    }
    selected = {"train": 0, "planning": 0}
    write_json(source_root / "manifest.json", source)
    write_json(source_root / "selected.json", selected)
    for seed in source["final_seeds"]:
        for step in source["checkpoints"]:
            (source_root / f"confirmation/seed_{seed}/checkpoints/policy/step_{step}/model").mkdir(parents=True)
    manifest = build_manifest(source_root)
    assert manifest["confirmation"] == source["confirmation"]
    assert manifest["checkpoints"] == source["checkpoints"]
    config = train_config_for(source, 0, 3, "confirmation")
    original = evaluation_config(source, config, source["planning"][0], 3, 50, True)
    exact = evaluation_config(manifest, config, manifest["planning"][0], 3, 50, True)
    assert exact.model_dump(exclude={"node_reward_source"}) == original.model_dump(exclude={"node_reward_source"})
    assert exact.node_reward_source == "exact"
    commands = []

    def fake_sbatch(options, worker):
        commands.append((options, worker))
        return str(len(commands))

    monkeypatch.setattr("scripts.utils.launcher_utils._sbatch", fake_sbatch)
    assert submit(manifest) == {"evaluate": ["1"], "report": ["2"]}
    assert "--array=0-4" in commands[0][0]
    assert "exact_node_rewards worker" in commands[0][1]
    assert "--dependency=afterok:1" in commands[1][0]
    assert "exact_node_rewards report" in commands[1][1]
    assert json.loads((tmp_path / "goal_zero_custom_exact/selected.json").read_text()) == selected
    (source_root / "confirmation/seed_3/checkpoints/policy/step_800000/model").rmdir()
    with pytest.raises(FileNotFoundError):
        build_manifest(source_root)
