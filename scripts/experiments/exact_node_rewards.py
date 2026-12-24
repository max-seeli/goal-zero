"""Reevaluate selected GAS confirmation checkpoints with exact graph-node rewards."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from scripts.experiments.workflow import checkpoint_path, evaluate_checkpoint, report, result_path, train_config_for
from scripts.utils.experiment_paths import results_root
from scripts.utils.launcher_utils import SlurmStage, submit_slurm_pipeline, write_json

MODULE = "scripts.experiments.exact_node_rewards"
MODES = ("goal_zero_native", "goal_zero_custom")


def build_manifest(source_root: Path) -> dict:
    source = json.loads((source_root / "manifest.json").read_text())
    if source["method"] != "gas" or source["mode"] not in MODES:
        raise ValueError("Expected selected GAS native or custom Goal Zero evaluations")
    selected = json.loads((source_root / "selected.json").read_text())
    manifest = deepcopy(source)
    manifest.update(root=str(source_root.with_name(source["mode"] + "_exact")), source_root=str(source_root), selected=selected)
    manifest.pop("screening")
    manifest["planning"][selected["planning"]]["node_reward_source"] = "exact"
    for item in manifest["confirmation"]:
        config = train_config_for(source, selected["train"], item["seed"], "confirmation")
        for step in manifest["checkpoints"]:
            checkpoint = checkpoint_path(config, step)
            if not checkpoint.is_dir():
                raise FileNotFoundError(checkpoint)
    return manifest


def run_worker(manifest: dict, index: int):
    torch.set_num_threads(8)
    item = manifest["confirmation"][index]
    seed = item["seed"]
    selected = manifest["selected"]
    source = json.loads((Path(manifest["source_root"]) / "manifest.json").read_text())
    config = train_config_for(source, selected["train"], seed, "confirmation")
    planning = manifest["planning"][selected["planning"]]
    replay = config.data.build("cpu", config.agent.train.batch_size, config.env.frame_stack)
    checkpoints = []
    for step in manifest["checkpoints"]:
        print(f"Exact node rewards: {manifest['dataset']} {manifest['mode']} seed={seed} step={step}", flush=True)
        checkpoints.append(evaluate_checkpoint(manifest, config, planning, seed, step, 50, True, replay))
    write_json(result_path(manifest, "confirmation", item), {**item, "selected": selected, "checkpoints": checkpoints})


def submit(manifest: dict):
    root = Path(manifest["root"])
    path = str(root / "manifest.json")
    jobs = submit_slurm_pipeline(
        manifest,
        {
            "evaluate": SlurmStage("evaluate", ["-m", MODULE, "worker", "--manifest", path, "--index"], len(manifest["confirmation"])),
            "report": SlurmStage("report", ["-m", MODULE, "report", "--manifest", path]),
        },
        job_name_prefix=f"gas-{manifest['dataset']}-{manifest['mode']}-exact",
    )
    write_json(root / "selected.json", manifest["selected"])
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--source-root", type=Path, default=results_root() / "goal-zero-launches" / "gas")
    launch.add_argument("--dry-run", action="store_true")
    worker = sub.add_parser("worker")
    worker.add_argument("--manifest", type=Path, required=True)
    worker.add_argument("--index", type=int, required=True)
    summary = sub.add_parser("report")
    summary.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "launch":
        sources = sorted(p.parent for p in args.source_root.resolve().glob("*/evaluation/goal_zero_*/selected.json") if p.parent.name in MODES)
        if not sources:
            raise FileNotFoundError(f"No selected GAS Goal Zero evaluations in {args.source_root}")
        manifests = [build_manifest(source) for source in sources]
        if args.dry_run:
            print(json.dumps(manifests, indent=2))
        else:
            for manifest in manifests:
                if Path(manifest["root"]).exists():
                    raise FileExistsError(manifest["root"])
            print(json.dumps({m["root"]: submit(m) for m in manifests}, indent=2))
    else:
        manifest = json.loads(args.manifest.read_text())
        if args.command == "worker":
            run_worker(manifest, args.index)
        else:
            print(json.dumps(report(manifest), indent=2))


if __name__ == "__main__":
    main()
