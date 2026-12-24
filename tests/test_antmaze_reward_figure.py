import matplotlib.pyplot as plt
import numpy as np
import pytest

from metamotivo.envs.maze_custom import (
    ANTMAZE_REWARD_TASKS,
    GoEastTaskConfig,
    free_cells,
    ij_to_xy,
    raw_task_rewards,
)
from scripts.analysis.plot_antmaze_reward_tasks import CMAP, NORM, create_figure, draw_maze
from scripts.analysis.utils.plotting import icml_rc


@pytest.mark.parametrize("size", ("medium", "large", "giant"))
def test_drawn_regions_match_the_actual_reward_function(size):
    # Probe both sides of goal and corridor boundaries throughout every free cell.
    offsets = np.asarray(np.meshgrid([-1.75, -1.25, -0.25, 0, 0.25, 1.25, 1.75], [-1.75, -1.25, -0.25, 0, 0.25, 1.25, 1.75]))
    offsets = offsets.reshape(2, -1).T
    centers = np.asarray([ij_to_xy(cell) for cell in free_cells(size)])
    points = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 2)
    for task in ANTMAZE_REWARD_TASKS[size]:
        fig, ax = plt.subplots()
        draw_maze(ax, task)
        if isinstance(task, GoEastTaskConfig):
            mesh = ax.collections[0]
            coordinates = mesh.get_coordinates()
            x = (coordinates[0, :-1, 0] + coordinates[0, 1:, 0]) / 2
            expected = raw_task_rewards(task, np.column_stack((x, np.zeros_like(x)))).numpy()
            np.testing.assert_allclose(np.asarray(mesh.get_array()).ravel(), expected)
            assert mesh.norm is NORM
            assert mesh.get_clip_path() is not None
        else:
            drawn_colors = np.zeros((len(points), 4))
            for patch in ax.patches:
                path = patch.get_path().transformed(patch.get_patch_transform())
                drawn_colors[path.contains_points(points)] = patch.get_facecolor()
            expected_colors = CMAP(NORM(raw_task_rewards(task, points).numpy()))
            np.testing.assert_allclose(drawn_colors, expected_colors)
        plt.close(fig)


def test_figure_has_twelve_unlabelled_panels_and_one_shared_colorbar():
    with plt.rc_context(icml_rc(column="full", nrows=3, ncols=4)):
        fig = create_figure()
    assert tuple(fig.get_size_inches()) == pytest.approx(icml_rc(column="full", nrows=3, ncols=4)["figure.figsize"])
    assert len(fig.axes) == 13
    for ax in fig.axes[:-1]:
        assert not ax.axison
        assert not ax.texts and not ax.get_title() and not ax.get_xlabel() and not ax.get_ylabel()
    assert [tick.get_text() for tick in fig.axes[-1].get_yticklabels()] == ["Low", "High"]
    assert fig.axes[-1].get_ylabel() == "Reward"
    assert fig.axes[-1].yaxis.label.get_fontsize() == icml_rc()["axes.labelsize"]
    plt.close(fig)


def test_panel_gaps_are_uniform_in_both_directions():
    with plt.rc_context(icml_rc(column="full", nrows=3, ncols=4)):
        fig = create_figure()
        fig.canvas.draw()
        boxes = [[ax.get_window_extent() for ax in fig.axes[start:start + 4]] for start in (0, 4, 8)]
        horizontal = [row[col + 1].x0 - row[col].x1 for row in boxes for col in range(3)]
        vertical = [boxes[row][col].y0 - boxes[row + 1][col].y1 for row in range(2) for col in range(4)]
        assert horizontal[0] > 0
        np.testing.assert_allclose(horizontal + vertical, horizontal[0], atol=0.01)
    plt.close(fig)
