"""Reevaluate selected GAS custom-task checkpoints with high-reward graph nodes."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from scripts.experiments.workflow import checkpoint_path, evaluate_checkpoint, report, result_path, train_config_for
from scripts.utils.experiment_paths import results_root
from scripts.utils.launcher_utils import SlurmStage, submit_slurm_pipeline, write_json

DATASETS = ("antmaze-large-stitch-v0", "humanoidmaze-large-stitch-v0", "scene-play-v0")
MODE = "goal_zero_custom_heuristic"
MODULE = "scripts.experiments.custom_heuristic"


def build_manifest(source_root: Path) -> dict:
    source = json.loads((source_root / "manifest.json").read_text())
    if source["method"] != "gas" or source["dataset"] not in DATASETS or source["mode"] != "goal_zero_custom":
        raise ValueError(f"Expected selected GAS custom evaluations on one of {DATASETS}")
    winner = json.loads((source_root / "selected.json").read_text())
    manifest = deepcopy(source)
    manifest.update(root=str(source_root.with_name(MODE)), source_root=str(source_root), mode=MODE, selected=winner)
    manifest.pop("screening")
    manifest["planning"][winner["planning"]]["num_high_reward_nodes"] = 50
    for item in source["confirmation"]:
        config = train_config_for(source, winner["train"], item["seed"], "confirmation")
        for step in source["checkpoints"]:
            checkpoint = checkpoint_path(config, step)
            if not checkpoint.is_dir():
                raise FileNotFoundError(checkpoint)
    return manifest


def run_worker(manifest: dict, index: int):
    item = manifest["confirmation"][index]
    seed = item["seed"]
    winner = manifest["selected"]
    source = json.loads((Path(manifest["source_root"]) / "manifest.json").read_text())
    config = train_config_for(source, winner["train"], seed, "confirmation")
    planning = manifest["planning"][winner["planning"]]
    replay = config.data.build("cpu", config.agent.train.batch_size, config.env.frame_stack)
    results = [evaluate_checkpoint(manifest, config, planning, seed, step, 50, True, replay) for step in manifest["checkpoints"]]
    write_json(result_path(manifest, "confirmation", item), {**item, "selected": winner, "checkpoints": results})


def submit(manifest: dict):
    root = Path(manifest["root"])
    path = str(root / "manifest.json")
    jobs = submit_slurm_pipeline(
        manifest,
        {
            "evaluate": SlurmStage("evaluate", ["-m", MODULE, "worker", "--manifest", path, "--index"], len(manifest["confirmation"])),
            "report": SlurmStage("report", ["-m", MODULE, "report", "--manifest", path]),
        },
        job_name_prefix=f"gas-{manifest['dataset']}-{MODE}",
    )
    write_json(root / "selected.json", manifest["selected"])
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--output-root", type=Path, default=results_root() / "goal-zero-launches")
    launch.add_argument("--dry-run", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("--manifest", type=Path, required=True)
    worker.add_argument("--index", type=int, required=True)
    summary = sub.add_parser("report")
    summary.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch":
        manifests = [build_manifest(args.output_root.resolve() / "gas" / dataset / "evaluation" / "goal_zero_custom") for dataset in DATASETS]
        if not args.dry_run:
            for manifest in manifests:
                if Path(manifest["root"]).exists():
                    raise FileExistsError(manifest["root"])
        print(json.dumps(manifests if args.dry_run else {m["dataset"]: submit(m) for m in manifests}, indent=2))
    else:
        manifest = json.loads(args.manifest.read_text())
        if args.command == "worker":
            run_worker(manifest, args.index)
        else:
            print(json.dumps(report(manifest), indent=2))


if __name__ == "__main__":
    main()
