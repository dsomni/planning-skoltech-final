"""Cross-check the post-hoc geometry routines against independent examples."""

import numpy as np
import pandas as pd
import pytest

from planbench.core.space import EuclideanSpace
from planbench.envs.relaxation_queries import make_query
from scripts.verify_relaxation_geometry import (
    _panda_check,
    _piano_check,
    _verify,
    recheck,
    terrain_length,
)


@pytest.mark.parametrize("index", range(3))
def test_panel_integration_is_insensitive_to_a_collinear_waypoint(index):
    """The length of a surface curve is independent of segment subdivision."""
    task = make_query("moonwalker", "test", index)
    direct = np.array([task.start, task.goal])
    split = np.array([task.start, 0.2 * task.start + 0.8 * task.goal, task.goal])
    # Test the integral across the hills independently of obstacle feasibility.
    cost = terrain_length(task.space, direct, 0.125)
    assert cost > task.space.distance(task.start, task.goal)
    assert terrain_length(task.space, split, 0.25) == pytest.approx(cost, abs=1e-8)


def test_dense_piano_check_rejects_corner_cut_and_accepts_detour():
    """The rotating rectangle must clear both walls of the slalom."""
    task = make_query("se2", "test", 0)
    assert not _piano_check(task.space, np.array([task.start, task.goal]))
    path = np.array([task.start, [1.0, 1.0, 0], [1.0, 9.0, 0], task.goal])
    assert _piano_check(task.space, path)
    result = _verify(("sample", "se2", 0, task.objective.path_cost(path), path))
    assert result["refined_valid"]
    assert result["refined_cost"] == pytest.approx(16.5)
    with pytest.raises(ValueError, match="could not be reproduced"):
        _verify(("sample", "se2", 0, 1.0, path))


def test_piano_corner_collision_between_coarse_samples():
    """The robot clips the lower-left wall corner between two valid poses."""
    space = make_query("se2", "test", 0).space
    # The wall starts at (2.5, 3.5). The upright rectangle touches it at
    # centre (1.9, 3.2). This 0.042 m edge has two free endpoints.
    path = np.array([[1.888, 3.218, 0.0], [1.918, 3.188, 0.0]])
    assert space.is_motion_valid(*path)
    assert not space.is_valid(space.interpolate(*path, 0.5))
    assert not _piano_check(space, path)


def test_piano_check_uses_short_arc_at_angle_seam():
    """A long rotation would clip the lower boundary on this edge."""
    space = make_query("se2", "test", 0).space
    path = np.array([[1.0, 0.42, 3.08], [1.0, 0.42, -3.08]])
    assert _piano_check(space, path)


def test_extra_panda_samples_include_quarter_points(monkeypatch):
    """A narrow obstacle at a quarter point escapes an endpoint/midpoint check."""
    space = EuclideanSpace(np.zeros(7), np.ones(7))
    space.motion_resolution = 0.06
    monkeypatch.setattr(space, "is_valid", lambda q: abs(q[0] - 0.01) > 1e-5)
    path = np.zeros((2, 7))
    path[1, 0] = 0.04
    assert space.is_motion_valid(*path)
    assert not _panda_check(space, path)


def test_missing_solved_trajectory_fails_audit(tmp_path):
    """Missing final paths are a broken export, never a new collision failure."""
    (tmp_path / "trajectories.json").write_text("[]")
    row = dict(run_id="missing", solved=True, environment="se2", query=0, final_cost=16.5)
    with pytest.raises(ValueError, match="do not match"):
        recheck(pd.DataFrame([row]), tmp_path)
