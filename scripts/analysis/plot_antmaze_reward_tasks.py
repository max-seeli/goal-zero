"""Draw the current AntMaze reward suite as a compact, vector publication figure.

Run from the repository root with:
    uv run --no-sync python -m scripts.analysis.plot_antmaze_reward_tasks
Add --maze-size large to export only the large row with a horizontal colorbar above it.

All panels share a diverging normalization centered on the ordinary traversal
reward (-1), with endpoints -11 and 0. Geometry uses the task's exact radii and
cell boundaries; the eastward gradient is sampled into 512 vector strips.
The darkest 12% at each end of the palette are excluded.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path as MplPath

from metamotivo.envs.maze_custom import (
    ANTMAZE_REWARD_TASKS,
    MAZE_MAPS,
    MAZE_UNIT,
    GoEastTaskConfig,
    MultigoalTaskConfig,
    NoGoZonesTaskConfig,
    PathTaskConfig,
    cell_bounds,
    free_cells,
    ij_to_xy,
    raw_task_rewards,
)
from scripts.analysis.utils.plotting import WALL_COLOR, icml_rc, save_figure
from scripts.utils.experiment_paths import plots_root

SIZES = ("medium", "large", "giant")
NORM = TwoSlopeNorm(vmin=-11.0, vcenter=-1.0, vmax=0.0)
CMAP = LinearSegmentedColormap.from_list("RdBu_r_trimmed", matplotlib.colormaps["RdBu_r"](np.linspace(0.12, 0.88, 256)))


def reward_at(task, xy):
    return float(raw_task_rewards(task, np.asarray([xy], dtype=np.float64))[0])


def draw_maze(ax, task):
    rows, cols = len(MAZE_MAPS[task.maze_size]), len(MAZE_MAPS[task.maze_size][0])
    left = top = -1.5 * MAZE_UNIT
    right, bottom = left + cols * MAZE_UNIT, top + rows * MAZE_UNIT
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")
    ax.set_axis_off()
    ax.add_patch(Rectangle((left, top), right - left, bottom - top, facecolor=WALL_COLOR, edgecolor="none"))

    start_reward = reward_at(task, ij_to_xy(task.start_ij))
    floor_reward = start_reward + task.off_route_penalty if isinstance(task, PathTaskConfig) else start_reward
    paths = []
    for cell in free_cells(task.maze_size):
        x0, y0, x1, y1 = cell_bounds(cell)
        paths.append(MplPath([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)], closed=True))
    floor = PathPatch(MplPath.make_compound_path(*paths), facecolor=CMAP(NORM(floor_reward)), edgecolor="none")
    ax.add_patch(floor)

    if isinstance(task, GoEastTaskConfig):
        edges = np.linspace(left, right, 513)
        centers = (edges[:-1] + edges[1:]) / 2
        rewards = raw_task_rewards(task, np.column_stack((centers, np.zeros_like(centers)))).numpy()
        gradient = ax.pcolormesh(edges, [top, bottom], rewards[None, :], cmap=CMAP, norm=NORM, shading="flat")
        gradient.set_clip_path(floor)
    elif isinstance(task, NoGoZonesTaskConfig):
        for cell in task.zone_ijs:
            x0, y0, x1, y1 = cell_bounds(cell)
            color = CMAP(NORM(reward_at(task, ij_to_xy(cell))))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=color, edgecolor="none"))
    elif isinstance(task, PathTaskConfig):
        # A capsule per axis-aligned segment is the exact route_membership union.
        points = np.asarray([ij_to_xy(cell) for cell in task.route_ijs])
        radius = task.corridor_radius
        color = CMAP(NORM(start_reward))
        for a, b in zip(points[:-1], points[1:]):
            x, y = np.minimum(a, b)
            dx, dy = np.abs(b - a)
            bounds = (x, y - radius, dx, 2 * radius) if dx else (x - radius, y, 2 * radius, dy)
            ax.add_patch(Rectangle(bounds[:2], *bounds[2:], facecolor=color, edgecolor="none"))
        for point in points:
            ax.add_patch(Circle(point, radius, facecolor=color, edgecolor="none"))

    if not isinstance(task, GoEastTaskConfig):
        goals = task.goal_ijs if isinstance(task, MultigoalTaskConfig) else (task.goal_ij,)
        for cell in goals:
            xy = ij_to_xy(cell)
            ax.add_patch(Circle(xy, task.goal_radius, facecolor=CMAP(NORM(reward_at(task, xy))), edgecolor="none"))


def draw_start_agent(ax, task):
    """A small vector silhouette of the four-legged Ant, centered on its start."""
    x, y = ij_to_xy(task.start_ij)
    points_per_unit = ax.get_position().width * ax.figure.get_figwidth() * 72 / np.diff(ax.get_xlim())[0]
    linewidth = 0.16 * points_per_unit
    color = "#252a32"
    for sx, sy in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        ax.plot(
            x + sx * np.asarray([0.2, 0.8, 1.28]),
            y + sy * np.asarray([0.2, 0.4, 1.1]),
            color=color,
            linewidth=linewidth,
            solid_capstyle="round",
            solid_joinstyle="round",
            path_effects=[path_effects.Stroke(linewidth=linewidth * 2, foreground="white"), path_effects.Normal()],
            zorder=5,
        )
    ax.add_patch(Circle((x, y), 0.42, facecolor=color, edgecolor="white", linewidth=linewidth * 0.4, zorder=6))


def create_figure(sizes=SIZES):
    row_aspects = [len(MAZE_MAPS[size]) / len(MAZE_MAPS[size][0]) for size in sizes]
    fig, axes = plt.subplots(len(sizes), 4, squeeze=False, gridspec_kw={"height_ratios": row_aspects})
    # Compress unused space around equal-aspect panels; use equal physical gaps.
    pad = plt.rcParams["figure.constrained_layout.w_pad"]
    fig.set_layout_engine("compressed", w_pad=pad, h_pad=pad, wspace=0, hspace=0)
    for row, size in zip(axes, sizes):
        for ax, task in zip(row, ANTMAZE_REWARD_TASKS[size]):
            draw_maze(ax, task)

    single_row = len(sizes) == 1
    colorbar = fig.colorbar(
        ScalarMappable(norm=NORM, cmap=CMAP), ax=list(axes.flat),
        location="top" if single_row else "right", ticks=[] if single_row else [-11, 0], label="Reward",
        aspect=80 if single_row else 20, shrink=0.8 if single_row else 1.0,
    )
    if single_row:
        for x, label, offset, align in ((0, "Low", -4, "right"), (1, "High", 4, "left")):
            colorbar.ax.annotate(
                label, (x, 0.5), xycoords="axes fraction", xytext=(offset, 0), textcoords="offset points",
                ha=align, va="center", fontsize=plt.rcParams["xtick.labelsize"],
            )
    else:
        colorbar.set_ticklabels(["Low", "High"])
    colorbar.ax.minorticks_off()
    colorbar.solids.set_rasterized(False)
    # Resolve layout before sizing the Ant strokes in physical points.
    fig.canvas.draw()
    for row, size in zip(axes, sizes):
        for ax, task in zip(row, ANTMAZE_REWARD_TASKS[size]):
            draw_start_agent(ax, task)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=plots_root())
    parser.add_argument("--maze-size", choices=SIZES, help="Export only this maze size as a single row.")
    args = parser.parse_args()
    sizes = (args.maze_size,) if args.maze_size else SIZES
    suffix = f"_{args.maze_size}" if args.maze_size else ""
    basename = f"antmaze_reward_suite{suffix}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # A single row also needs vertical space for its horizontal colorbar.
    with plt.rc_context(icml_rc(column="full", nrows=max(2, len(sizes)), ncols=4)):
        fig = create_figure(sizes)
        for path in save_figure(fig, args.output_dir / basename):
            print(path)
    metadata = {
        "rows": list(sizes),
        "columns": [task.name for task in ANTMAZE_REWARD_TASKS[sizes[0]]],
        "normalization": {"type": "TwoSlopeNorm", "vmin": NORM.vmin, "vcenter": NORM.vcenter, "vmax": NORM.vmax},
        "colormap": CMAP.name,
        "colormap_source": {"name": "RdBu_r", "retained_range": [0.12, 0.88]},
        "caption": "State-only AntMaze reward functions. Color denotes instantaneous reward on a shared diverging scale, "
        "centered at the ordinary traversal reward (-1), from low (-11, blue) to high (0, red). Gray regions are walls. "
        "Ant silhouettes mark the agent's starting positions. Maze and reward-region geometry are shown to scale within each panel.",
        "tasks": {size: [task.model_dump(mode="json") for task in ANTMAZE_REWARD_TASKS[size]] for size in sizes},
    }
    (args.output_dir / f"{basename}.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
