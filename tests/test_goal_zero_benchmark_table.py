"""Task/environment weighting and Student's t intervals across five seeds."""

import pytest

from scripts.analysis.goal_zero_benchmark_table import ENVIRONMENTS, FINAL_SEEDS, METHODS, create_table, summarize_result
from scripts.utils.launcher_utils import write_json


def task(nodes, setup, actions):
    return {"graph_num_nodes": nodes, "setup": {"samples_ms": setup}, "latency": {"all_actions": {"samples_ms": actions}}}


def write_result(root, method, dataset, seed, tasks):
    step = 500000 if method == "fb_pi_switch" else 1000000
    mode = "goal_zero_custom" if method == "gas" else "reward_inference_custom"
    path = root / method / dataset / mode / f"seed_{seed}_step_{step}.json"
    write_json(path, {"seed": seed, "step": step, "tasks": tasks})
    return path


def test_summary_weights_tasks_equally_and_pools_action_percentile():
    result = {"tasks": {"one": task(42, [1, 3], [1, 3]), "two": task(42, [6], [10])}}
    summary = summarize_result(result)
    assert summary["nodes"] == 42
    assert summary["setup_ms"] == 4
    assert summary["action_ms"] == 6
    assert summary["action_p95_ms"] == pytest.approx(9.3)


def test_graph_and_timing_intervals_use_five_seed_values_and_four_degrees_of_freedom(tmp_path):
    for _, dataset in ENVIRONMENTS:
        for offset, seed in enumerate(FINAL_SEEDS):
            path = write_result(tmp_path, "gas", dataset, seed, {"task": task(100 + offset, [2 + offset] * 5, [1 + offset] * 200)})
        write_json(path.with_name("seed_4_step_800000.json"), {})
    table = create_table(tmp_path, methods=["gas"])
    # t(4, .975) * std([0,1,2,3,4], ddof=1) / sqrt(5) = 1.963243...
    assert r"AntMaze Large & $102.0 \pm 2.0$ & $4.0 \pm 2.0$ & $3.00 \pm 1.96$ & $3.00 \pm 1.96$ \\" in table
    path.unlink()
    with pytest.raises(FileNotFoundError, match="seed_7_step_1000000"):
        create_table(tmp_path, methods=["gas"])


def test_two_tables_include_all_methods_and_method_specific_checkpoints(tmp_path):
    for _, dataset in ENVIRONMENTS:
        for method in METHODS:
            for seed in FINAL_SEEDS:
                write_result(tmp_path, method, dataset, seed, {"task": task(42 if method == "gas" else None, [2] * 5, [1] * 200)})
    table = create_table(tmp_path)
    assert table.count(r"\begin{tabular}") == 2
    assert r"\begin{tabular}{lrrrr}" in table
    assert r"\begin{tabular}{lrrr}" in table
    assert sum(" & " in line for line in table.splitlines()) == 10
    environment_table, method_table = table.split("% Method comparison")
    assert r"AntMaze Large & $42.0 \pm 0.0$" in environment_table
    assert "Graph nodes" not in method_table
    assert "AntMaze" not in method_table
    assert "HILP" not in environment_table
    for label in METHODS.values():
        assert rf"{label} & $2.0 \pm 0.0$ & $1.00 \pm 0.00$ & $1.00 \pm 0.00$ \\" in method_table


def test_method_averages_environments_within_seed_before_computing_uncertainty(tmp_path):
    for index, (_, dataset) in enumerate(ENVIRONMENTS):
        for method in ("gas", "fb"):
            for offset, seed in enumerate(FINAL_SEEDS):
                delta = (1, -1, 0)[index] * offset
                write_result(
                    tmp_path,
                    method,
                    dataset,
                    seed,
                    {
                        str(i): task(
                            100 if method == "gas" else None, [10 * (index + 1) + delta], [1 + 4 * index + delta, 3 + 4 * index + delta]
                        )
                        for i in range(index + 1)
                    },
                )
    table = create_table(tmp_path, methods=["fb"])
    environments, methods = table.split("% Method comparison")
    assert r"AntMaze Large & $100.0 \pm 0.0$" in environments
    assert "Graph nodes" not in methods
    # Opposite seed effects cancel before estimating uncertainty; unequal task counts do not change environment weights.
    assert r"FB & $20.0 \pm 0.0$ & $6.00 \pm 0.00$ & $6.97 \pm 0.00$ \\" in methods
    assert "GoalZero &" not in methods
