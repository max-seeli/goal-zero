"""Plot and compare saved AntMaze exploration runs."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.utils.experiment_paths import plots_root

LABELS = {"frank_wolfe": "Frank-Wolfe", "random_goal": "One random goal / episode", "random_actions": "Random actions / step"}


@dataclass(frozen=True)
class MazeBins:
    x_edges: np.ndarray
    y_edges: np.ndarray
    walkable: np.ndarray

    @classmethod
    def from_env(cls, env, bin_size):
        maze = env.unwrapped
        unit = maze._maze_unit
        if bin_size <= 0 or not np.isclose(unit / bin_size, round(unit / bin_size)):
            raise ValueError("Bin size must divide the maze cell size")
        lower = np.asarray(maze.ij_to_xy((0, 0))) - unit / 2
        upper = np.asarray(maze.ij_to_xy(np.subtract(maze.maze_map.shape, 1))) + unit / 2
        edges = [np.linspace(lo, hi, round((hi - lo) / bin_size) + 1) for lo, hi in zip(lower, upper)]
        centers = [(edge[:-1] + edge[1:]) / 2 for edge in edges]
        walkable = np.array([[maze.maze_map[maze.xy_to_ij((x, y))] == 0 for y in centers[1]] for x in centers[0]])
        return cls(*edges, walkable)

    def measure(self, positions):
        xy = np.asarray(positions).reshape(-1, 2)
        if not len(xy) or not np.isfinite(xy).all():
            raise ValueError("Expected finite pre-action XY positions")
        counts = np.histogram2d(xy[:, 0], xy[:, 1], bins=(self.x_edges, self.y_edges))[0]
        if counts.sum() != len(xy) or counts[~self.walkable].any():
            raise ValueError("Recorded positions lie outside walkable maze bins")
        probabilities = counts[counts > 0] / counts.sum()
        return counts, {
            "coverage_percent": float(100 * np.count_nonzero(counts) / self.walkable.sum()),
            "normalized_entropy": float(-np.sum(probabilities * np.log(probabilities)) / np.log(self.walkable.sum())),
        }


def create_figure(bins, probabilities):
    """Draw axis-free maze panels with one shared logarithmic visitation scale."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, LogNorm
    from matplotlib.patches import Rectangle

    from scripts.analysis.utils.plotting import WALL_COLOR

    positive = np.concatenate([values[values > 0] for values in probabilities.values()])
    norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))
    fig, axes = plt.subplots(1, len(probabilities), squeeze=False)
    left, right = bins.x_edges[[0, -1]]
    top, bottom = bins.y_edges[[0, -1]]
    for ax, (name, values) in zip(axes[0], probabilities.items()):
        ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
        ax.set_axis_off()
        ax.text(0.5, 1.01, LABELS[name], transform=ax.transAxes, ha="center", va="bottom")
        ax.add_patch(Rectangle((left, top), right - left, bottom - top, facecolor=WALL_COLOR, edgecolor="none"))
        # White floor distinguishes unvisited space from walls and visited bins.
        ax.pcolormesh(
            bins.x_edges, bins.y_edges,
            np.ma.masked_where(~bins.walkable.T, np.ones_like(values.T)),
            cmap=ListedColormap(["white"]), rasterized=True,
        )
        heatmap = ax.pcolormesh(bins.x_edges, bins.y_edges, np.ma.masked_equal(values.T, 0), cmap="magma", norm=norm, rasterized=True)
    colorbar = fig.colorbar(
        heatmap, ax=list(axes[0]), location="top", label="State Occupancy", ticks=[], aspect=80, shrink=0.8,
    )
    for x, label, offset, align in ((0, "Low", -4, "right"), (1, "High", 4, "left")):
        colorbar.ax.annotate(
            label, (x, 0.5), xycoords="axes fraction", xytext=(offset, 0), textcoords="offset points",
            ha=align, va="center", fontsize=plt.rcParams["xtick.labelsize"],
        )
    colorbar.ax.minorticks_off()
    return fig


def report(output_dir, bins, trajectories, *, prefix=""):
    """Pool episodes before computing both non-discounted metrics."""
    import matplotlib.pyplot as plt

    from scripts.analysis.utils.plotting import icml_rc, save_figure

    output_dir = Path(output_dir)
    metrics, histograms = {}, {}
    for name, positions in trajectories.items():
        histograms[name], metrics[name] = bins.measure(positions)
    probabilities = {name: counts / counts.sum() for name, counts in histograms.items()}
    # Reserve space for the shared horizontal colorbar above the maze panels.
    with plt.rc_context(icml_rc(column="full", nrows=2, ncols=len(trajectories))):
        fig = create_figure(bins, probabilities)
        save_figure(fig, output_dir / f"{prefix}visitation")
    np.savez_compressed(output_dir / f"{prefix}bins.npz", x_edges=bins.x_edges, y_edges=bins.y_edges, walkable=bins.walkable, **histograms)
    (output_dir / f"{prefix}metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    return metrics


def analyze(run_dirs, output_dir, bin_size=0.5, *, prefix=""):
    """Compare independently executed methods with matched rollout conditions."""
    from ogbench.utils import make_env_and_datasets

    trajectories, sources = {}, {}
    reference = None
    for directory in map(Path, run_dirs):
        metadata = json.loads((directory / "config.json").read_text())
        config = metadata["experiment"]
        method = config["method"]
        if method in trajectories:
            raise ValueError(f"Duplicate exploration method: {method}")
        episodes = json.loads((directory / "episodes.json").read_text())
        with np.load(directory / "start_state.npz") as saved:
            start = {key: saved[key].copy() for key in ("qpos", "qvel", "observation")}
        with np.load(directory / "trajectories.npz") as saved:
            positions = saved["positions_xy"].copy()
        expected = (config["num_episodes"], config["episode_steps"], 2)
        if positions.shape != expected or len(episodes) != expected[0] or any(e["length"] != expected[1] for e in episodes):
            raise ValueError(f"Incomplete exploration trajectories: {directory}")
        conditions = (config["env"]["domain"], expected, [e["seed"] for e in episodes])
        if reference is None:
            reference = conditions, start
        elif conditions != reference[0] or any(not np.array_equal(start[k], reference[1][k]) for k in start):
            raise ValueError("Comparison requires matching domains, episode lengths, reset states, and seeds")
        trajectories[method] = positions
        sources[method] = str(directory.resolve())
    domain, _, _ = reference[0]
    env = make_env_and_datasets(domain, env_only=True)
    try:
        bins = MazeBins.from_env(env, bin_size)
    finally:
        env.close()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = report(output_dir, bins, trajectories, prefix=prefix)
    (output_dir / f"{prefix}sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return metrics


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bin-size", type=float, default=0.5)
    args = parser.parse_args()
    output_dir = args.output_dir or plots_root()
    prefix = "exploration_" if args.output_dir is None else ""
    print(json.dumps(analyze(args.run_dirs, output_dir, args.bin_size, prefix=prefix), indent=2))


if __name__ == "__main__":
    main()
