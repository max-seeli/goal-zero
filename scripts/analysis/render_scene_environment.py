"""Render a representative OGBench scene reset at publication resolution.

MUJOCO_GL=egl uv run python -m scripts.analysis.render_scene_environment
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import ogbench  # noqa: F401 -- registers environments
from PIL import Image

from scripts.utils.experiment_paths import plots_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--task", type=int, choices=range(1, 6), default=3)
    parser.add_argument("--output", type=Path, default=plots_root() / "scene_initial.png")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    env_id = f"scene-singletask-task{args.task}-v0"
    env = gym.make(env_id, width=4800, height=3600, visualize_info=False)
    env.action_space.seed(args.seed)
    env.reset(seed=args.seed)
    scene = env.unwrapped
    model = scene._model
    model.vis.quality.offsamples = 8
    model.vis.quality.shadowsize = 4096

    # Supersample the native scene; object poses and materials stay as reset.
    frame = scene.render()
    Image.fromarray(frame).resize((3200, 2400), Image.Resampling.LANCZOS).save(args.output, dpi=(300, 300))
    metadata = {
        "environment": env_id,
        "task": scene.cur_task_info["task_name"],
        "seed": args.seed,
        "resolution": [3200, 2400],
        "render_resolution": [4800, 3600],
        "camera": "front",
        "qpos": scene._data.qpos.tolist(),
        "qvel": scene._data.qvel.tolist(),
        "button_states": scene._cur_button_states.tolist(),
        "mujoco_version": mujoco.__version__,
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Explicitly release EGL before interpreter shutdown.
    scene._renderer.close()
    env.close()
    print(args.output)


if __name__ == "__main__":
    main()
