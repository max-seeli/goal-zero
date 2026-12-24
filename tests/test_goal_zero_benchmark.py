"""Timing boundaries and checkpoint reuse for the Goal Zero benchmark."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.experiments import benchmark_goal_zero as benchmark
from scripts.experiments.workflow import GRID_DIR, build_manifest, checkpoint_path, evaluation_config, train_config_for
from scripts.utils.launcher_utils import write_json


def test_action_timing_excludes_simulator_and_warmup_and_preserves_replanning(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(benchmark, "perf_counter", lambda: clock[0])
    calls = []

    class Controller:
        execution = SimpleNamespace(low_level_steps=3)

        def plan(self, observation):
            clock[0] += 2
            calls.append(float(observation[0]))
            return SimpleNamespace(goal=None)

    class Model:
        device = "cpu"

        def act_goal(self, obs, goal, mean):
            assert not torch.is_grad_enabled()
            clock[0] += 1
            return torch.zeros(1, 1)

    class Env:
        def reset(self, seed):
            clock[0] += 1000
            self.steps = 0
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            clock[0] += 1000
            self.steps += 1
            return np.array([self.steps], dtype=np.float32), 0, self.steps == 4, False, {}

    result = benchmark.benchmark_actions(Model(), Controller(), Env(), seed=0, warmup=2, samples=6)
    assert calls == [0, 3, 0, 3]
    assert result["all_actions"]["samples_ms"] == [1000, 3000, 3000, 1000, 1000, 3000]
    assert result["all_actions"]["mean_ms"] == 2000
    assert result["actions_with_planning"]["count"] == 3
    assert result["actions_without_planning"]["count"] == 3


def test_cuda_timing_synchronizes_before_and_after_work(monkeypatch):
    events = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: events.append("sync"))
    result, elapsed = benchmark.timed("cuda", lambda: events.append("work") or 42)
    assert events == ["sync", "work", "sync"]
    assert result == 42
    assert elapsed >= 0


@pytest.mark.parametrize("method", benchmark.METHODS)
def test_manifest_reuses_selected_configuration_and_existing_checkpoints(tmp_path, method):
    dataset = "antmaze-large-stitch-v0"
    grid = json.loads((GRID_DIR / "ogbench_antmaze.json").read_text())
    mode = benchmark.evaluation_mode(method)
    source = build_manifest(method, dataset, grid, tmp_path / method)["evaluation"][mode]
    source_root = tmp_path / method / "evaluation" / mode
    selected = {"train": 0, "planning": 0, "score": 0}
    write_json(source_root / "manifest.json", source)
    write_json(source_root / "selected.json", selected)
    config = train_config_for(source, 0, 3, "confirmation")
    step = source["checkpoints"][-1]
    checkpoint = checkpoint_path(config, step)
    with pytest.raises(FileNotFoundError):
        benchmark.build_manifest(source_root, tmp_path / "benchmark")
    for seed in benchmark.FINAL_SEEDS:
        checkpoint_path(train_config_for(source, 0, seed, "confirmation"), step).mkdir(parents=True)
    manifest = benchmark.build_manifest(source_root, tmp_path / "benchmark")
    assert len(manifest["jobs"]) == 5
    job = manifest["jobs"][0]
    assert job["checkpoint"] == str(checkpoint)
    assert job["evaluation"] == evaluation_config(source, config, source["planning"][0], 3, 1, True).model_dump()
    assert job["data"] == config.data.model_dump()


def test_worker_reads_tuple_task_fields_from_json_manifest(monkeypatch):
    from metamotivo.envs.maze_custom import ANTMAZE_REWARD_TASKS
    from metamotivo.evaluations.goal_zero import GoalZeroEvalConfig

    evaluation = GoalZeroEvalConfig(
        env={"name": "ogbench", "domain": "antmaze-large-stitch-v0", "task": "task"},
        tasks=list(ANTMAZE_REWARD_TASKS["large"]),
    )
    manifest = json.loads(
        json.dumps(
            {
                "threads": torch.get_num_threads(),
                "jobs": [{"seed": 3, "evaluation": evaluation.model_dump(), "checkpoint": "unused"}],
            }
        )
    )

    def checkpoint_loaded(*args, **kwargs):
        raise FileNotFoundError("Reached checkpoint loading after parsing task coordinates")

    monkeypatch.setattr(benchmark, "load_goal_zero_backend", checkpoint_loaded)
    with pytest.raises(FileNotFoundError, match="Reached checkpoint loading"):
        benchmark.run_worker(manifest, 0, device="cpu")


def test_one_method_job_contains_sequential_datasets_and_five_seeds(tmp_path, monkeypatch):
    from scripts.experiments.profiles import training_checkpoints
    from scripts.experiments.workflow import build_manifest as campaign_manifest

    sources = tmp_path / "sources"
    outputs = tmp_path / "benchmarks"
    for method in benchmark.METHODS:
        for dataset in benchmark.DATASETS:
            grid_name = "manipulation" if dataset == "scene-play-v0" else "humanoidmaze" if dataset.startswith("humanoid") else "antmaze"
            grid = json.loads((GRID_DIR / f"ogbench_{grid_name}.json").read_text())
            mode = benchmark.evaluation_mode(method)
            source = campaign_manifest(method, dataset, grid, sources / method / dataset)["evaluation"][mode]
            folder = sources / method / dataset / "evaluation" / mode
            write_json(folder / "manifest.json", source)
            write_json(folder / "selected.json", {"train": 0, "planning": 0})
            for seed in benchmark.FINAL_SEEDS:
                config = train_config_for(source, 0, seed, "confirmation")
                checkpoint_path(config, training_checkpoints(method)[-1]).mkdir(parents=True)
    manifests = benchmark.method_manifests(sources, outputs)
    assert len(manifests) == 5
    submissions = []
    monkeypatch.setattr(benchmark, "_sbatch", lambda options, command: submissions.append((options, command)) or "123")
    monkeypatch.setattr(benchmark, "local_setting", lambda name: "bad-node")
    for manifest in manifests:
        method = manifest["method"]
        assert manifest["root"] == str(outputs / method)
        assert [m["jobs"][0]["data"]["domain"] for m in manifest["datasets"]] == list(benchmark.DATASETS)
        for dataset in manifest["datasets"]:
            assert [j["seed"] for j in dataset["jobs"]] == list(benchmark.FINAL_SEEDS)
            assert {j["step"] for j in dataset["jobs"]} == {500000 if method == "fb_pi_switch" else 1000000}
            assert dataset["setup_repeats"] == 5
            assert dataset["warmup_actions"] == 20
            assert dataset["action_samples"] == 200
        assert benchmark.submit(manifest) == "123"
    assert len(submissions) == 5
    for options, command in submissions:
        assert "--gpus=rtx_4090:1" in options
        assert "--time=24:00:00" in options
        assert "--cpus-per-task=8" in options
        assert "--mem-per-cpu=4G" in options
        assert "--exclude=bad-node" in options
        assert not any(option.startswith("--array") for option in options)
        assert "worker --manifest" in command
    calls = []
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA GeForce RTX 4090")
    monkeypatch.setattr(benchmark.subprocess, "run", lambda command, check: calls.append(command))
    benchmark.run_method(outputs / "gas" / "manifest.json")
    assert [(int(c[-3]), int(c[-1])) for c in calls] == [(d, s) for d in range(3) for s in range(5)]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Quadro RTX 6000")
    with pytest.raises(RuntimeError, match="RTX 4090"):
        benchmark.run_method(outputs / "gas" / "manifest.json")


@pytest.mark.parametrize("samples", [3, 200])
def test_reward_inference_action_timing_uses_fixed_context_without_planning(monkeypatch, samples):
    clock = [0.0]
    monkeypatch.setattr(benchmark, "perf_counter", lambda: clock[0])
    context = torch.tensor([[3.0]])

    class Model:
        device = "cpu"

        def act(self, obs, z, mean):
            assert z is context and mean
            assert not torch.is_grad_enabled()
            clock[0] += 0.002
            return torch.zeros(1, 1)

    class Env:
        def reset(self, seed):
            clock[0] += 1000
            return np.zeros(1, dtype=np.float32), {}

        def step(self, action):
            clock[0] += 1000
            return np.zeros(1, dtype=np.float32), 0, False, False, {"success": True}

    result = benchmark.benchmark_actions(Model(), None, Env(), 0, warmup=2, samples=samples, context=context)
    assert result["all_actions"]["count"] == samples
    assert result["all_actions"]["mean_ms"] == pytest.approx(2)
    assert result["actions_with_planning"] is None
    assert result["actions_without_planning"]["count"] == samples
