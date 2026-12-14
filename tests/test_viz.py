"""Visualisation checks for editable Moonwalker maps."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from planbench.envs import Hill, MoonwalkerMap, MoonwalkerTask, make_moonwalker_task_from_map
from planbench.viz import plot_moonwalker_3d, plot_moonwalker_map


def _map() -> MoonwalkerMap:
    return MoonwalkerMap(
        name="viz-test",
        hills=(Hill(center=(3.0, 4.0), height=2.0, width_x=0.8, width_y=1.8, rotation=0.4),),
        obstacles=((6.0, 2.0, 0.5),),
    )


def test_moonwalker_heatmap_draws_optional_path() -> None:
    map_config = _map()
    path = np.array([[0.5, 0.5], [2.0, 2.0], [5.0, 5.0], [9.5, 9.5]])
    fig = plot_moonwalker_map(map_config, path=path, resolution=60)
    labels = [text.get_text() for text in fig.legends[0].get_texts()]
    assert "path" in labels
    plt.close(fig)


def test_moonwalker_3d_has_gray_obstacle_fills_and_optional_path() -> None:
    pytest.importorskip("plotly")
    map_config = _map()
    path = np.array([[0.5, 0.5], [2.0, 2.0], [5.0, 5.0], [9.5, 9.5]])
    fig = plot_moonwalker_3d(map_config, path=path, resolution=10)
    types = [trace.type for trace in fig.data]
    assert types.count("mesh3d") == len(map_config.obstacles)
    path_trace = next(
        trace for trace in fig.data if trace.type == "scatter3d" and trace.name == "path"
    )
    # The sparse four-vertex planner path is densified before projection onto
    # the surface, so the rendered 3-D polyline follows the hill rather than
    # cutting straight chords above it.
    assert len(path_trace.x) > len(path)
    space = map_config.make_space()
    expected_z = space.height(np.asarray(path_trace.x), np.asarray(path_trace.y)) + 0.04
    np.testing.assert_allclose(np.asarray(path_trace.z), expected_z)
    obstacle_traces = [trace for trace in fig.data if trace.type == "mesh3d"]
    assert all(trace.color == "gray" for trace in obstacle_traces)


def test_environment_owns_moonwalker_path_rendering() -> None:
    map_config = _map()
    task = make_moonwalker_task_from_map(map_config)
    assert isinstance(task, MoonwalkerTask)
    path = np.array([[0.5, 0.5], [2.0, 2.0], [5.0, 5.0], [9.5, 9.5]])

    fig = task.plot_path(path, title="task-rendered path")
    assert fig is not None
    plt.close(fig)

    pytest.importorskip("plotly")
    fig_3d = task.plot_path_3d(path, title="task-rendered 3-D path")
    assert fig_3d is not None
    assert any(trace.type == "scatter3d" and trace.name == "path" for trace in fig_3d.data)
