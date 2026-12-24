import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from metamotivo.agents.fb.agent import FBAgentConfig, FBAgentTrainConfig
from metamotivo.agents.gas.agent import GASAgentConfig
from metamotivo.data_loading.ogbench import OGBenchDataConfig
from metamotivo.envs.manipulation_custom import MANIPULATION_REWARD_TASKS
from metamotivo.envs.ogbench import OGBenchEnvConfig
from metamotivo.train import TrainConfig, Trainer
from scripts.experiments.profiles import CHECKPOINTS, FINAL_SEEDS, SCREEN_SEEDS, make_train_config
from scripts.experiments.workflow import (
    GRID_DIR,
    _run_job,
    build_manifest,
    checkpoint_path,
    combinations,
    evaluate_checkpoint,
    evaluation_config,
    main,
    report,
    result_path,
    select_winners,
    submit_campaign,
    train_config_for,
)
from scripts.utils import experiment_paths
from scripts.utils.launcher_utils import write_json


def small_grid():
    return {
        "reward_shift": 0.0,
        "training": {"mqe": {"grid": {"agent.train.alpha": [0.1, 1.0]}}},
        "planning": {"mqe": {"planner.mode": ["one_step", "temporal_constant"]}},
    }


def test_launcher_uses_dotenv_root_and_records_dataset_path(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(experiment_paths, "REPO_ROOT", tmp_path)
    monkeypatch.delenv("GOAL_ZERO_ROOT", raising=False)
    dataset = "antmaze-large-stitch-v0"
    args = ["launch", "gas", "--dataset", dataset, "--dry-run"]

    main(args)
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["root"] == str(tmp_path / "results" / "goal-zero-launches" / "gas" / dataset)

    (tmp_path / ".env").write_text('GOAL_ZERO_ROOT="shared storage"\n')
    main(args)
    manifest = json.loads(capsys.readouterr().out)
    configured_root = tmp_path / "shared storage"
    assert manifest["root"] == str(configured_root / "results" / "goal-zero-launches" / "gas" / dataset)
    assert manifest["training"]["trials"][0]["data.dataset_root"] == str(configured_root / "data")

    monkeypatch.setenv("GOAL_ZERO_ROOT", str(tmp_path / "override"))
    main([*args, "--output-root", str(tmp_path / "explicit")])
    overridden = json.loads(capsys.readouterr().out)
    assert overridden["root"] == str(tmp_path / "explicit" / "gas" / dataset)
    assert overridden["training"]["trials"][0]["data.dataset_root"] == str(tmp_path / "override" / "data")
    assert train_config_for(manifest["training"], 0, 0, "training").data.dataset_root == str(configured_root / "data")


def test_grid_expansion_modes_and_gas_horizon(tmp_path):
    grid = small_grid()
    manifest = build_manifest("mqe", "cube-single-play-v0", grid, tmp_path / "mqe")
    assert len(manifest["training"]["train"]) == 2 * len(SCREEN_SEEDS)
    assert list(manifest["evaluation"]) == ["goal_conditioned", "goal_zero_native"]
    assert [len(mode["screening"]) for mode in manifest["evaluation"].values()] == [2 * len(SCREEN_SEEDS), 4 * len(SCREEN_SEEDS)]
    assert all(len(mode["confirmation"]) == len(FINAL_SEEDS) for mode in manifest["evaluation"].values())
    manifest = manifest["evaluation"]["goal_zero_native"]
    mqe_config = make_train_config("mqe", "cube-single-play-v0", manifest["trials"][0], 0, str(tmp_path))
    mqe_eval = evaluation_config(manifest, mqe_config, manifest["planning"][0], 0, 30)
    assert mqe_eval.graph.te_threshold == 0.9
    assert mqe_eval.execution_config.planning_strategy == "local_graph_value"
    assert mqe_eval.execution_config.local_radius == 1.5 * mqe_eval.graph.horizon
    assert mqe_eval.execution_config.goal_lookahead == 5

    grid = {
        "reward_shift": 1.0,
        "training": {"gas": {"grid": {"agent.train.horizon": [24]}}},
        "planning": {"gas": {"reward_model.bandwidth": [0.5, 1.0]}},
    }
    gas = build_manifest("gas", "antmaze-medium-navigate-v0", grid, tmp_path / "gas")
    assert list(gas["evaluation"]) == ["goal_conditioned", "goal_zero_native", "goal_zero_custom", "goal_conditioned_custom"]
    native_manifest = gas["evaluation"]["goal_conditioned"]
    config = train_config_for(native_manifest, 0, 0, "training")
    assert config.evaluation is None
    native = evaluation_config(native_manifest, config, {}, 0, 30)
    assert native.search
    assert type(native.discretizer)().te_threshold == 0.99
    assert native.discretizer.horizon == native.graph.horizon == config.agent.train.horizon == 24
    assert native.discretizer.te_threshold == config.agent.train.te_threshold == 0.99
    assert native.discretizer.cache_dir == str(Path(native_manifest["root"]) / "screening" / "train_0" / "seed_0" / "gas_graph_cache")
    assert native.graph.adjacency_mode == "radius"
    goal_zero_manifest = gas["evaluation"]["goal_zero_custom"]
    goal_zero = evaluation_config(goal_zero_manifest, config, goal_zero_manifest["planning"][0], 0, 30)
    assert goal_zero.graph.te_threshold == 0.9
    assert goal_zero.graph.horizon == config.agent.train.horizon == 24
    assert goal_zero.execution_config.planning_strategy == "local_graph_value"
    assert goal_zero.execution_config.local_radius == 36.0
    assert goal_zero.execution_config.goal_lookahead == 5
    assert len(goal_zero.tasks) == 4
    assert all(len(mode["confirmation"]) == len(FINAL_SEEDS) for mode in gas["evaluation"].values())
    hilp_grid = {
        "reward_shift": 1.0,
        "training": {"hilp": {"grid": {}}},
    }
    hilp = build_manifest("hilp", "antmaze-medium-navigate-v0", hilp_grid, tmp_path / "hilp")
    assert list(hilp["evaluation"]) == ["reward_inference", "reward_inference_custom"]
    assert all(len(mode["confirmation"]) == len(FINAL_SEEDS) for mode in hilp["evaluation"].values())


@pytest.mark.parametrize("method", ["mqe", "gas", "crl"])
def test_custom_goal_conditioning_has_its_own_screening_and_final_mode(method, tmp_path):
    grid = {
        "reward_shift": 1.0,
        "training": {method: {"grid": {}}},
        "planning": {method: {"planner.mode": ["one_step", "temporal_constant"]}},
    }
    manifest = build_manifest(method, "antmaze-medium-stitch-v0", grid, tmp_path)
    manifest = manifest["evaluation"]["goal_conditioned_custom"]
    custom = manifest["screening"]
    assert len(custom) == len(SCREEN_SEEDS)
    assert all(item["planning"] == 0 for item in custom)
    assert len(manifest["confirmation"]) == len(FINAL_SEEDS)
    config = train_config_for(manifest, 0, 2, "confirmation")
    evaluation = evaluation_config(manifest, config, {}, 2, 50, final=True)
    assert evaluation.goal_source == "max_reward_example"
    assert evaluation.num_reward_examples == 10_000
    assert len(evaluation.tasks) == 4
    assert evaluation.env.seed == 25_000
    assert evaluation.search == (method == "gas")
    assert evaluation.name_in_logs == "goal_conditioned_custom"


@pytest.mark.parametrize("method", ["hilp", "fb", "td_jepa", "mqe", "gas", "crl"])
def test_manifest_can_select_only_ordered_scene_tasks(method, tmp_path):
    grid = {"reward_shift": 1.0, "training": {method: {"grid": {}}}}
    manifest = build_manifest(method, "scene-play-v0", grid, tmp_path)
    tasks = list(MANIPULATION_REWARD_TASKS[2:])
    for mode, evaluation_manifest in manifest["evaluation"].items():
        evaluation_manifest["custom_tasks"] = [task.model_dump() for task in tasks]
        config = train_config_for(evaluation_manifest, 0, 0, "training")
        evaluation = evaluation_config(evaluation_manifest, config, {}, 0, 30)
        if mode.endswith("_custom"):
            assert evaluation.tasks == tasks
        else:
            assert all(isinstance(task, str) for task in evaluation.tasks)


@pytest.mark.parametrize("method", ["hilp", "fb", "td_jepa", "mqe", "gas", "crl"])
def test_checkpoint_scores_use_success_for_native_tasks_and_return_for_custom_tasks(method, monkeypatch, tmp_path):
    from scripts.experiments import workflow

    grid = {"reward_shift": 1.0, "training": {method: {"grid": {}}}}
    manifest = build_manifest(method, "antmaze-medium-stitch-v0", grid, tmp_path)
    config = train_config_for(manifest["training"], 0, 0, "training")
    checkpoint_path(config, CHECKPOINTS[0]).mkdir(parents=True)
    monkeypatch.setitem(workflow.MODEL_TYPES, config.agent.model.name, SimpleNamespace(load=lambda *args, **kwargs: object()))

    for mode, evaluation_manifest in manifest["evaluation"].items():
        evaluation = evaluation_config(evaluation_manifest, config, {}, 0, 2)
        metrics = {config.env.task_id(task): {"success": [1.0, 0.0], "reward": [-100.0, -200.0]} for task in evaluation.tasks}
        evaluator = SimpleNamespace(run=lambda **kwargs: (metrics, {}))
        monkeypatch.setattr(type(evaluation), "build", lambda self: evaluator)
        result = evaluate_checkpoint(evaluation_manifest, config, {}, 0, CHECKPOINTS[0], 2, replay_buffer={})
        custom = mode.endswith("_custom")
        assert result["metric"] == ("reward" if custom else "success")
        assert result["task_scores"] == dict.fromkeys(metrics, -150.0 if custom else 0.5)
        assert result["score"] == (-150.0 if custom else 0.5)
        assert result["tasks"] == metrics


@pytest.mark.parametrize("method", ["mqe", "gas", "crl"])
def test_antmaze_selects_and_reports_four_independent_winners(method, tmp_path):
    grid = {
        "reward_shift": 1.0,
        "training": {method: {"grid": {"agent.train.alpha": [0.1, 1.0]}}},
        "planning": {method: {"planner.mode": ["one_step", "temporal_constant"]}},
    }
    manifest = build_manifest(method, "antmaze-medium-stitch-v0", grid, tmp_path)
    expected = {
        "goal_conditioned": (0, 0),
        "goal_conditioned_custom": (1, 0),
        "goal_zero_native": (0, 1),
        "goal_zero_custom": (1, 1),
    }
    assert set(manifest["evaluation"]) == set(expected)
    for mode, evaluation_manifest in manifest["evaluation"].items():
        for item in evaluation_manifest["screening"]:
            winner = (item["train"], item["planning"]) == expected[mode]
            base = (-10.0 if winner else -100.0) if mode.endswith("_custom") else (0.9 if winner else 0.1)
            checkpoints = [
                {"step": step, "task_scores": {"task": base + 0.001 * (item["seed"] + index)}} for index, step in enumerate(CHECKPOINTS)
            ]
            write_json(result_path(evaluation_manifest, "screening", item), {**item, "checkpoints": checkpoints})
        winner = select_winners(evaluation_manifest)
        assert (winner["train"], winner["planning"]) == expected[mode]

        for item in evaluation_manifest["confirmation"]:
            config = train_config_for(evaluation_manifest, winner["train"], item["seed"], "confirmation")
            planning = evaluation_manifest["planning"][winner["planning"]]
            evaluation = evaluation_config(evaluation_manifest, config, planning, item["seed"], 50, final=True)
            task_ids = [config.env.task_id(task) for task in evaluation.tasks]
            tasks = {task_id: {"success": [0.0, 1.0], "reward": [-300.0, -100.0], "length": [100.0, 200.0]} for task_id in task_ids}
            checkpoints = [{"step": step, "tasks": tasks} for step in CHECKPOINTS]
            write_json(result_path(evaluation_manifest, "confirmation", item), {**item, "selected": winner, "checkpoints": checkpoints})
        mean = 80.0 if mode.endswith("_custom") else 0.5
        assert report(evaluation_manifest) == {
            "selected": winner,
            "metric": "normalized_return" if mode.endswith("_custom") else "success",
            "tasks": {task_id: {"mean": mean, "ci95": [mean, mean]} for task_id in task_ids},
        }


@pytest.mark.parametrize("grid_path", sorted(GRID_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_training_grid_dimensions(grid_path):
    grid = json.loads(grid_path.read_text())
    for method, training in grid["training"].items():
        fixed_mqe_mixture = method == "mqe" and grid_path.stem != "ogbench_manipulation"
        assert len(training["grid"]) == (1 if fixed_mqe_mixture else 2)
        assert all(len(values) == 2 for values in training["grid"].values())


@pytest.mark.parametrize("grid_path", sorted(GRID_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_mqe_grid_actor_goal_mixtures(grid_path, tmp_path):
    grid = json.loads(grid_path.read_text())
    expected_probs = {0.0, 0.25} if grid_path.stem == "ogbench_manipulation" else {0.5}
    for dataset in grid["datasets"]:
        manifest = build_manifest("mqe", dataset, grid, tmp_path / dataset)
        assert len(manifest["training"]["trials"]) == 2 * len(expected_probs)
        configs = [make_train_config("mqe", dataset, overrides, 0, str(tmp_path)) for overrides in manifest["training"]["trials"]]
        assert {config.agent.train.actor_random_goal_prob for config in configs} == expected_probs
        for config in configs:
            assert config.agent.train.actor_goal_sampling == "uniform_future"


@pytest.mark.parametrize("grid_path", sorted(GRID_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_crl_grids_validate_and_include_published_values(grid_path, tmp_path):
    method = "crl"
    grid = json.loads(grid_path.read_text())
    training = grid["training"][method]
    assert grid["planning"][method]
    assert set(training["grid"]["agent.model.archi.critic.num_parallel"]) == {2, 5}
    for dataset in grid["datasets"]:
        manifest = build_manifest(method, dataset, grid, tmp_path / dataset)
        assert len(manifest["training"]["trials"]) == 4
        assert len(manifest["training"]["train"]) == len(manifest["training"]["trials"]) * len(SCREEN_SEEDS)
        for overrides in manifest["training"]["trials"]:
            config = make_train_config(method, dataset, overrides, 0, str(tmp_path))
            assert config.data.buffer_type == "parallel"
            assert config.data.sample_uniform_future
            assert config.agent.train.lr == 3e-4
            assert config.agent.train.batch_size == 1024
            assert config.agent.train.discount == config.data.future
            assert config.agent.model.archi.critic.latent_dim == 512
        assert len(manifest["evaluation"]["goal_zero_native"]["planning"]) == len(combinations(grid["planning"][method]))


@pytest.mark.parametrize(
    ("grid_name", "prefix", "expectile", "alphas", "horizons"),
    [
        ("ogbench_antmaze", "antmaze-", 0.999, {0.1, 1.0}, {8, 16}),
        ("ogbench_humanoidmaze", "humanoidmaze-", 0.95, {0.1, 0.3}, {32, 48}),
    ],
)
def test_maze_dataset_selection_keeps_training_settings(grid_name, prefix, expectile, alphas, horizons, tmp_path, capsys):
    grid = json.loads((GRID_DIR / f"{grid_name}.json").read_text())
    main(["launch", "gas", "--dataset", *grid["datasets"], "--dry-run", "--output-root", str(tmp_path)])
    manifests = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {manifest["dataset"] for manifest in manifests} == set(grid["datasets"])
    for manifest in manifests:
        assert manifest["dataset"].startswith(prefix)
        assert "family" not in manifest
        assert {trial["agent.train.alpha"] for trial in manifest["training"]["trials"]} == alphas
        assert {trial["agent.train.horizon"] for trial in manifest["training"]["trials"]} == horizons
        for trial in manifest["training"]["trials"]:
            config = make_train_config("gas", manifest["dataset"], trial, 0, str(tmp_path))
            assert config.agent.train.tdr_expectile == expectile
        hilp = make_train_config("hilp", manifest["dataset"], grid["training"]["hilp"]["fixed"], 0, str(tmp_path))
        assert hilp.agent.train.bc_coeff == 0.3
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("grid_path", sorted(GRID_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_dataset_selects_its_grid_and_preserves_bc_coefficients(grid_path, tmp_path, capsys):
    grid = json.loads(grid_path.read_text())
    dataset = grid["datasets"][0]
    main(["launch", "gas", "--dataset", dataset, "--dry-run", "--output-root", str(tmp_path)])
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["dataset"] == dataset
    assert manifest["training"]["trials"] == [
        {"data.dataset_root": str(experiment_paths.data_root()), **grid["training"]["gas"].get("fixed", {}), **trial}
        for trial in combinations(grid["training"]["gas"]["grid"])
    ]
    for method in ["hilp", "fb", "td_jepa"]:
        main(["launch", method, "--dataset", dataset, "--dry-run", "--output-root", str(tmp_path)])
        manifest = json.loads(capsys.readouterr().out)
        for trial in manifest["training"]["trials"]:
            config = make_train_config(method, dataset, trial, 0, str(tmp_path))
            assert config.agent.train.bc_coeff == (3.0 if dataset == "scene-play-v0" else 0.3)
    assert not list(tmp_path.iterdir())


def test_duplicate_dataset_is_rejected_before_submission(tmp_path, monkeypatch, capsys):
    from scripts.experiments import workflow

    for name in ["first", "second"]:
        (tmp_path / f"{name}.json").write_text(json.dumps({"datasets": ["humanoidmaze-large-stitch-v0"]}))
    monkeypatch.setattr(workflow, "GRID_DIR", tmp_path)
    with pytest.raises(ValueError, match="appears more than once.*first.*second"):
        main(["launch", "gas", "--dataset", "humanoidmaze-large-stitch-v0", "--output-root", str(tmp_path / "output")])
    assert not (tmp_path / "output").exists()
    assert not capsys.readouterr().out


def test_dataset_selection_can_cross_grids_and_defaults_to_all(tmp_path, capsys):
    datasets = ["antmaze-medium-stitch-v0", "humanoidmaze-large-stitch-v0"]
    main(["launch", "gas", "--dataset", *datasets, "--dry-run", "--output-root", str(tmp_path)])
    selected = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {manifest["dataset"] for manifest in selected} == set(datasets)
    main(["launch", "gas", "--dry-run", "--output-root", str(tmp_path)])
    all_manifests = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    configured = {dataset for path in GRID_DIR.glob("*.json") for dataset in json.loads(path.read_text())["datasets"]}
    assert {manifest["dataset"] for manifest in all_manifests} == configured
    assert not list(tmp_path.iterdir())


def test_unknown_dataset_in_selection_fails_before_any_submission(tmp_path, capsys):
    with pytest.raises(ValueError, match="Unknown datasets: unknown-dataset"):
        main(["launch", "gas", "--dataset", "humanoidmaze-large-stitch-v0", "unknown-dataset", "--output-root", str(tmp_path)])
    assert not list(tmp_path.iterdir())
    assert not capsys.readouterr().out


def test_launch_filters_evaluation_modes_for_both_stages(tmp_path, capsys):
    dataset = "antmaze-large-stitch-v0"
    args = ["launch", "gas", "--dataset", dataset, "--output-root", str(tmp_path), "--dry-run"]
    selected = {"goal_zero_native", "goal_zero_custom", "goal_conditioned"}

    main([*args, "--modes", *sorted(selected)])

    manifest = json.loads(capsys.readouterr().out)
    assert set(manifest["evaluation"]) == selected
    training = manifest["training"]
    assert len(training["train"]) == len(training["trials"]) * len(SCREEN_SEEDS)
    for mode, evaluation in manifest["evaluation"].items():
        assert evaluation["mode"] == mode
        assert Path(evaluation["root"]) == Path(manifest["root"]) / "evaluation" / mode
        assert evaluation["confirmation"] == [{"seed": seed} for seed in FINAL_SEEDS]

    with pytest.raises(ValueError, match="Unsupported evaluation modes.*reward_inference"):
        main([*args, "--modes", "reward_inference"])


def test_selection_averages_checkpoints_then_seeds_and_report_uses_five_new_seeds(tmp_path):
    manifest = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    manifest = manifest["evaluation"]["goal_zero_native"]
    root = Path(manifest["root"])
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    for item in manifest["screening"]:
        checkpoints = []
        for step in CHECKPOINTS:
            score = (100.0 if step == CHECKPOINTS[0] else 0.0) if item["train"] == 0 else 40.0
            score += item["planning"] + item["seed"]
            checkpoints.append({"step": step, "task_scores": {"task1": score, "task2": score + 2}})
        write_json(result_path(manifest, "screening", item), {**item, "checkpoints": checkpoints})
    _run_job(str(manifest_path), "select")
    selected = json.loads((root / "selected.json").read_text())
    assert selected["train"] == 1
    assert selected["planning"] == 1
    assert selected["score"] == 43.0

    for item in manifest["confirmation"]:
        config = train_config_for(manifest, 1, item["seed"], "confirmation")
        evaluation = evaluation_config(manifest, config, manifest["planning"][selected["planning"]], item["seed"], 50, final=True)
        checkpoints = [
            {
                "step": step,
                "tasks": {
                    task: {"success": [(item["seed"] + index + task_index) / 20]} for task_index, task in enumerate(evaluation.tasks)
                },
            }
            for index, step in enumerate(CHECKPOINTS)
        ]
        write_json(result_path(manifest, "confirmation", item), {**item, "selected": selected, "checkpoints": checkpoints})
    _run_job(str(manifest_path), "report")
    result = json.loads((root / "report.json").read_text())
    half_width = 2.7764451052 * (2.5 / 5) ** 0.5 / 20
    for task_index, task in enumerate(evaluation.tasks):
        mean = (6 + task_index) / 20
        assert result["tasks"][task]["mean"] == pytest.approx(mean)
        assert result["tasks"][task]["ci95"] == pytest.approx([mean - half_width, mean + half_width])
    result_path(manifest, "confirmation", manifest["confirmation"][0]).unlink()
    with pytest.raises(FileNotFoundError):
        report(manifest)


def test_launcher_resolves_relative_campaign_root_before_submission(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=f"{100 + len(commands)}\n")

    monkeypatch.setattr("scripts.utils.launcher_utils.subprocess.run", fake_run)
    dataset = "antmaze-medium-stitch-v0"
    main(["launch", "gas", "--dataset", dataset, "--output-root", "campaign results", "--modes", "goal_zero_custom"])

    root = tmp_path.resolve() / "campaign results" / "gas" / dataset
    assert len(commands) == 5
    for index, command in enumerate(commands):
        job_root = root / "training" if index == 0 else root / "evaluation" / "goal_zero_custom"
        manifest_path = job_root / "manifest.json"
        assert json.loads(manifest_path.read_text())["root"] == str(job_root)
        assert str(manifest_path) in shlex.split(command[-1])
        assert f"--output={job_root / 'logs' / '%x_%A_%a.out'}" in command
        assert f"--error={job_root / 'logs' / '%x_%A_%a.err'}" in command


def test_slurm_pipeline_dependencies_and_resources(monkeypatch, tmp_path):
    monkeypatch.setenv("GOAL_ZERO_SLURM_EXCLUDE", "node001,node002")
    manifest = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=f"{100 + len(commands)};cluster\n")

    monkeypatch.setattr("scripts.utils.launcher_utils.subprocess.run", fake_run)
    jobs = submit_campaign(manifest)
    assert len(commands) == 9
    assert jobs == {
        "training": {"train": ["101"]},
        "evaluation": {
            "goal_conditioned": {"screen": ["102"], "select": ["103"], "confirm": ["104"], "report": ["105"]},
            "goal_zero_native": {"screen": ["106"], "select": ["107"], "confirm": ["108"], "report": ["109"]},
        },
    }
    assert "--dependency=afterok:101" in commands[1]
    assert "--dependency=afterok:102" in commands[2]
    assert "--dependency=afterok:103" in commands[3]
    assert "--dependency=afterok:104" in commands[4]
    assert "--dependency=afterok:101" in commands[5]
    assert "--dependency=afterok:106" in commands[6]
    assert "--dependency=afterok:107" in commands[7]
    assert "--dependency=afterok:108" in commands[8]
    for command in (commands[2], commands[4], commands[6], commands[8]):
        assert not any(arg.startswith("--array=") for arg in command)
        assert "SLURM_ARRAY_TASK_ID" not in command[-1]
    for command in commands:
        assert "--time=24:00:00" in command
        assert "--cpus-per-task=8" in command
        assert "--mem-per-cpu=4G" in command
        assert "--gpus=1" in command
        assert "--exclude=node001,node002" in command
    for part, submitted in [(manifest["training"], jobs["training"])] + [
        (part, jobs["evaluation"][mode]) for mode, part in manifest["evaluation"].items()
    ]:
        root = Path(part["root"])
        assert json.loads((root / "manifest.json").read_text()) == part
        assert json.loads((root / "jobs.json").read_text()) == submitted


def test_launch_adds_modes_without_resubmitting_training(monkeypatch, tmp_path):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=f"{len(commands)}\n")

    def fake_train(self):
        Path(self.cfg.work_dir).mkdir(parents=True)

    monkeypatch.setattr("scripts.utils.launcher_utils.subprocess.run", fake_run)
    monkeypatch.setattr(Trainer, "train", fake_train)
    dataset = "antmaze-large-stitch-v0"
    args = ["launch", "mqe", "--dataset", dataset, "--output-root", str(tmp_path)]
    root = tmp_path / "mqe" / dataset
    training_manifest = root / "training" / "manifest.json"

    main([*args, "--train-only"])
    assert len(commands) == 1
    assert not (root / "evaluation").exists()

    main([*args, "--modes", "goal_conditioned"])
    assert len(commands) == 5
    assert "--dependency=afterok:1" in commands[1]

    original_training = training_manifest.read_text()
    training = json.loads(original_training)
    for index in range(len(training["train"])):
        _run_job(str(training_manifest), "train", str(index))

    main([*args, "--modes", "goal_conditioned", "goal_conditioned_custom"])
    assert len(commands) == 9
    assert not any(arg.startswith("--dependency=") for arg in commands[5])
    assert training_manifest.read_text() == original_training
    evaluation_path = root / "evaluation" / "goal_conditioned_custom" / "manifest.json"
    evaluation = json.loads(evaluation_path.read_text())
    assert evaluation["training_root"] == str(training_manifest.parent)
    assert train_config_for(evaluation, 0, 0, "training").work_dir == str(training_manifest.parent / "train_0" / "seed_0")

    main([*args, "--modes", "goal_conditioned", "goal_conditioned_custom"])
    assert len(commands) == 9


@pytest.mark.parametrize("method", ["hilp", "fb", "td_jepa", "mqe", "gas", "crl"])
def test_workflow_training_runs_evaluation_only_in_mode_workers(method, tmp_path):
    grid = {"reward_shift": 1.0, "training": {method: {"grid": {}}}}
    campaign = build_manifest(method, "antmaze-large-stitch-v0", grid, tmp_path)
    assert train_config_for(campaign["training"], 0, 0, "training").evaluation is None
    for mode in campaign["evaluation"].values():
        assert train_config_for(mode, 0, 0, "training").evaluation is None
        assert train_config_for(mode, 0, FINAL_SEEDS[0], "confirmation").evaluation is None


def test_failed_training_does_not_mark_completion(monkeypatch, tmp_path):
    campaign = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    manifest = campaign["training"]
    path = Path(manifest["root"]) / "manifest.json"
    write_json(path, manifest)

    def fail_train(self):
        Path(self.cfg.work_dir).mkdir(parents=True)
        raise RuntimeError("Training failed")

    monkeypatch.setattr(Trainer, "train", fail_train)
    with pytest.raises(RuntimeError, match="Training failed"):
        _run_job(str(path), "train", "0")
    run_dir = Path(train_config_for(manifest, 0, 0, "training").work_dir)
    assert not (run_dir / "completed").exists()


def test_existing_submission_conflicts_fail_before_submitting(monkeypatch, tmp_path):
    from scripts.experiments import workflow

    campaign = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    training = campaign["training"]
    root = Path(training["root"])
    write_json(root / "manifest.json", training)

    def unexpected_submission(*args, **kwargs):
        pytest.fail("Existing submission should be validated before submitting jobs")

    monkeypatch.setattr(workflow, "submit_slurm_pipeline", unexpected_submission)
    with pytest.raises(FileExistsError, match="Submission incomplete"):
        submit_campaign(campaign)
    write_json(root / "jobs.json", {"train": ["101"]})
    changed = {**training, "trials": [{"agent.train.alpha": 99.0}]}
    write_json(root / "manifest.json", changed)
    with pytest.raises(ValueError, match="Existing configuration differs"):
        submit_campaign(campaign)


def test_large_screening_array_uses_offsets_without_array_task_limits(monkeypatch, tmp_path):
    manifest = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    evaluation = manifest["evaluation"]["goal_conditioned"]
    evaluation["screening"] = [evaluation["screening"][0]] * 1001
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(stdout=f"{200 + len(commands)}\n")

    monkeypatch.setattr("scripts.utils.launcher_utils.subprocess.run", fake_run)
    jobs = submit_campaign(manifest)
    assert jobs["evaluation"]["goal_conditioned"]["screen"] == ["202", "203"]
    assert "--array=0-999" in commands[1]
    assert "--array=0-0" in commands[2]
    assert "SLURM_ARRAY_TASK_ID+0" in commands[1][-1]
    assert "SLURM_ARRAY_TASK_ID+1000" in commands[2][-1]
    assert "--dependency=afterok:201" in commands[1]
    assert "--dependency=afterok:201" in commands[2]
    assert "--dependency=afterok:202:203" in commands[3]
    assert all("%" not in argument for command in commands for argument in command if argument.startswith("--array="))


def test_final_worker_trains_each_winner_and_evaluates_all_checkpoints(monkeypatch, tmp_path):
    manifest = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    manifest = manifest["evaluation"]["goal_zero_native"]
    root = Path(manifest["root"])
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    selected = {"train": 1, "planning": 0, "score": 1.0, "seed_scores": [1.0] * 3}
    write_json(root / "selected.json", selected)
    calls = []

    def fake_train(self):
        calls.append(("train", self.cfg.work_dir))

    def fake_evaluate(manifest, config, planning, seed, step, episodes, final=False, replay_buffer=None):
        assert replay_buffer is replay
        calls.append(("evaluate", manifest["mode"], seed, step, episodes, final))
        return {"step": step, "score": 1.0, "task_scores": {"task1": 1.0}}

    replay = object()
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda self, *args: replay)
    monkeypatch.setattr(Trainer, "train", fake_train)
    monkeypatch.setattr("scripts.experiments.workflow.evaluate_checkpoint", fake_evaluate)
    index = 0
    _run_job(str(manifest_path), "confirmation", str(index))
    assert calls[0] == ("train", str(root / "confirmation/seed_3"))
    assert calls[1:] == [("evaluate", "goal_zero_native", 3, step, 50, True) for step in CHECKPOINTS]
    assert len(json.loads(result_path(manifest, "confirmation", manifest["confirmation"][index]).read_text())["checkpoints"]) == 3


def test_screening_worker_reuses_replay_for_three_checkpoints(monkeypatch, tmp_path):
    manifest = build_manifest("mqe", "cube-single-play-v0", small_grid(), tmp_path)
    manifest = manifest["evaluation"]["goal_zero_native"]
    root = Path(manifest["root"])
    manifest_path = root / "manifest.json"
    write_json(manifest_path, manifest)
    replay = object()
    calls = []
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda self, *args: replay)

    def fake_evaluate(manifest, config, planning, seed, step, episodes, final=False, replay_buffer=None):
        assert replay_buffer is replay
        calls.append((step, episodes))
        return {"step": step, "task_scores": {"task1": 1.0}}

    monkeypatch.setattr("scripts.experiments.workflow.evaluate_checkpoint", fake_evaluate)
    index = 0
    _run_job(str(manifest_path), "screening", str(index))
    assert calls == [(step, 30) for step in CHECKPOINTS]
    assert len(json.loads(result_path(manifest, "screening", manifest["screening"][index]).read_text())["checkpoints"]) == 3


def test_trainer_retains_only_requested_checkpoints(monkeypatch, tmp_path):
    class FakeEnv:
        observation_space = SimpleNamespace(shape=(2,))
        action_space = SimpleNamespace(shape=(1,))

        def close(self):
            pass

    class FakeAgent:
        def update(self, replay, step):
            return {"loss": torch.tensor(float(step))}

        def save(self, path):
            (Path(path) / "model").mkdir(parents=True)

    monkeypatch.setattr(OGBenchEnvConfig, "build", lambda self: (FakeEnv(), {}))
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda self, *args: {"train": object()})
    monkeypatch.setattr(FBAgentConfig, "build", lambda self, *args: FakeAgent())
    config = TrainConfig(
        work_dir=str(tmp_path / "run"),
        seed=0,
        num_updates=4,
        save_every=1,
        save_steps=[2, 3, 4],
        agent=FBAgentConfig(model={"device": "cpu"}, train=FBAgentTrainConfig()),
        data=OGBenchDataConfig(domain="cube-single-play-v0", dataset_root="unused"),
        env=OGBenchEnvConfig(domain="cube-single-play-v0", task="cube-single-play-singletask-task1-v0"),
    )
    config.build().train()
    checkpoints = sorted(path.name for path in (tmp_path / "run/checkpoints/train").iterdir())
    assert checkpoints == ["step_2", "step_3", "step_4"]


def test_gas_retains_requested_policy_checkpoints_and_final_backbone(monkeypatch, tmp_path):
    class FakeEnv:
        observation_space = SimpleNamespace(shape=(2,))
        action_space = SimpleNamespace(shape=(1,))

        def close(self):
            pass

    class FakeAgent:
        def update(self, replay, step):
            return {"loss": torch.tensor(float(step))}

        def save(self, path):
            (Path(path) / "model").mkdir(parents=True)

    monkeypatch.setattr(OGBenchEnvConfig, "build", lambda self: (FakeEnv(), {}))
    monkeypatch.setattr(OGBenchDataConfig, "build", lambda self, *args: {"train": object()})
    monkeypatch.setattr(GASAgentConfig, "build", lambda self, *args: FakeAgent())
    config = TrainConfig(
        work_dir=str(tmp_path / "gas"),
        seed=0,
        num_updates=4,
        save_every=1,
        save_steps=[2, 3, 4],
        agent=GASAgentConfig(model={"device": "cpu"}, train={"pretrain_steps": 3}),
        data=OGBenchDataConfig(domain="cube-single-play-v0", dataset_root="unused", buffer_type="parallel"),
        env=OGBenchEnvConfig(domain="cube-single-play-v0", task="cube-single-play-singletask-task1-v0"),
    )
    config.build().train()
    assert sorted(path.name for path in (tmp_path / "gas/checkpoints/tdr").iterdir()) == ["step_3"]
    assert sorted(path.name for path in (tmp_path / "gas/checkpoints/policy").iterdir()) == ["step_2", "step_3", "step_4"]


@pytest.mark.parametrize("grid_path", sorted(GRID_DIR.glob("*.json")), ids=lambda path: path.stem)
def test_te_threshold_is_not_a_grid_axis(grid_path):
    grid = json.loads(grid_path.read_text())
    for training in grid["training"].values():
        assert not any(key.endswith("te_threshold") for key in training.get("grid", {}))
    for planning in grid["planning"].values():
        assert not any(key.endswith("te_threshold") for key in planning)
