# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

"""Submit manifest-based experiment pipelines to Slurm."""

import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from scripts.utils.experiment_paths import REPO_ROOT, local_setting

SLURM_RESOURCES = ("--time=24:00:00", "--cpus-per-task=8", "--mem-per-cpu=4G", "--gpus=1")
SLURM_ARRAY_SIZE = 1000


@dataclass(frozen=True)
class SlurmStage:
    name: str
    python_args: list[str]
    array_size: int | None = None


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def _sbatch(options: list[str], worker: str) -> str:
    result = subprocess.run(
        ["sbatch", "--parsable", *options, "--wrap", worker],
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip().split(";", 1)[0]


def _submit_stage(root: Path, stage: SlurmStage, dependencies: list[str], job_name_prefix: str) -> list[str]:
    log_dir = root / "logs"
    options = [
        f"--job-name={job_name_prefix}-{stage.name}",
        *SLURM_RESOURCES,
        f"--chdir={REPO_ROOT}",
        f"--output={log_dir / '%x_%A_%a.out'}",
        f"--error={log_dir / '%x_%A_%a.err'}",
    ]
    excluded_nodes = local_setting("GOAL_ZERO_SLURM_EXCLUDE")
    if excluded_nodes:
        options.append(f"--exclude={excluded_nodes}")
    if dependencies:
        options.append("--dependency=afterok:" + ":".join(dependencies))

    worker = shlex.join(["uv", "run", "python", *stage.python_args])
    if stage.array_size is None:
        return [_sbatch(options, worker)]

    job_ids = []
    for offset in range(0, stage.array_size, SLURM_ARRAY_SIZE):
        size = min(stage.array_size - offset, SLURM_ARRAY_SIZE)
        indexed_worker = f"{worker} $((SLURM_ARRAY_TASK_ID+{offset}))"
        job_ids.append(_sbatch([*options, f"--array=0-{size - 1}"], indexed_worker))
    return job_ids


def submit_slurm_pipeline(
    manifest: dict, stages: dict[str, SlurmStage], *, dependencies: list[str] | None = None, job_name_prefix: str | None = None
) -> dict[str, list[str]]:
    """Submit stages in order, each depending on all jobs in the preceding stage."""
    root = Path(manifest["root"])
    path = root / "manifest.json"
    root.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(json.dumps(manifest, indent=2) + "\n")
    (root / "logs").mkdir(exist_ok=True)

    jobs = {}
    dependencies = dependencies or []
    job_name_prefix = job_name_prefix or f"{root.parent.name}-{root.name}"
    for key, stage in stages.items():
        dependencies = _submit_stage(root, stage, dependencies, job_name_prefix)
        jobs[key] = dependencies
    submitted = root / "jobs.json.tmp"
    write_json(submitted, jobs)
    submitted.replace(root / "jobs.json")
    return jobs
