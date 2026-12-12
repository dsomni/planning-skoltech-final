"""Cross-check the post-hoc geometry routines against independent examples."""

import numpy as np
import pytest

from planbench.envs.relaxation_queries import make_query
from scripts.verify_relaxation_geometry import _piano_check, terrain_length


def test_panel_integration_is_insensitive_to_a_collinear_waypoint():
    """Splitting a straight line cannot change its length on the Gaussian surface."""
    task = make_query("moonwalker", "test", 0)
    direct = np.array([task.start, task.goal])
    split = np.array([task.start, [3.5, 0], task.goal])
    # This boundary case crosses the narrow peak and exposes single-panel bias.
    cost = terrain_length(task.space, direct, 0.125)
    assert cost > task.space.distance(task.start, task.goal)
    assert terrain_length(task.space, split, 0.25) == pytest.approx(cost, abs=1e-8)


@pytest.mark.parametrize("index", range(3))
def test_dense_piano_check_rejects_corner_cut_and_accepts_detour(index):
    """The rotating rectangle must clear the obstacle along the complete motion."""
    task = make_query("se2", "test", index)
    assert not _piano_check(task.space, np.array([task.start, task.goal]))
    assert _piano_check(task.space, np.array([task.start, [-2.5, 2.5, 0], task.goal]))
