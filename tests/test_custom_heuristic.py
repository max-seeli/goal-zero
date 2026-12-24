import json
from copy import deepcopy

import pytest

from scripts.experiments import custom_heuristic
from scripts.experiments.workflow import GRID_DIR, build_manifest, checkpoint_path, evaluation_config, train_config_for
from scripts.utils.launcher_utils import write_json


@pytest.mark.parametrize("dataset", custom_heuristic.DATASETS)
def test_heuristic_reuses_selected_checkpoints_and_changes_only_node_count(tmp_path, monkeypatch, dataset):
    grid_name = "manipulation" if dataset == "scene-play-v0" else "humanoidmaze" if dataset.startswith("humanoid") else "antmaze"
    grid = json.loads((GRID_DIR / f"ogbench_{grid_name}.json").read_text())
    source = build_manifest("gas", dataset, grid, tmp_path / dataset)["evaluation"]["goal_zero_custom"]
    source_root = tmp_path / dataset / "evaluation" / "goal_zero_custom"
    winner = {"train": 1, "planning": 2, "score": -1.0}
    write_json(source_root / "manifest.json", source)
    write_json(source_root / "selected.json", winner)
    for item in source["confirmation"]:
        config = train_config_for(source, winner["train"], item["seed"], "confirmation")
        for step in source["checkpoints"]:
            checkpoint_path(config, step).mkdir(parents=True)

    manifest = custom_heuristic.build_manifest(source_root)
    config = train_config_for(source, winner["train"], 3, "confirmation")
    original = evaluation_config(source, config, source["planning"][winner["planning"]], 3, 50, True).model_dump()
    modified = evaluation_config(manifest, config, manifest["planning"][winner["planning"]], 3, 50, True).model_dump()
    expected = deepcopy(original)
    expected["num_high_reward_nodes"] = 50
    assert modified == expected
    assert manifest["selected"] == winner
    assert manifest["final_seeds"] == source["final_seeds"]
    assert manifest["root"] == str(source_root.with_name(custom_heuristic.MODE))
    assert "screening" not in manifest

    evaluated = []

    def evaluate(manifest, config, planning, seed, step, episodes, final, replay):
        evaluated.append((checkpoint_path(config, step), seed, episodes, final, planning["num_high_reward_nodes"]))
        return {"step": step}

    monkeypatch.setattr(custom_heuristic, "evaluate_checkpoint", evaluate)
    monkeypatch.setattr(type(config.data), "build", lambda *args: object())
    custom_heuristic.run_worker(manifest, 0)
    assert evaluated == [(checkpoint_path(config, step), 3, 50, True, 50) for step in source["checkpoints"]]
    result = json.loads((source_root.with_name(custom_heuristic.MODE) / "confirmation" / "results" / "s3.json").read_text())
    assert result["selected"] == winner
