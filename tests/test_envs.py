"""Analytic and regression tests for the benchmark environments."""

from __future__ import annotations

import numpy as np
import pytest

from planbench.core.validate import validate_path
from planbench.envs import make_moonwalker_task, make_se2_task
from planbench.envs.mbm.primitives import Primitive
from planbench.envs.se2_piano import wrap_angle


def test_flat_terrain_cost_equals_planar_distance() -> None:
    task = make_moonwalker_task(flat=True)
    assert task.objective.edge_cost(task.start, task.goal) == pytest.approx(
        task.space.distance(task.start, task.goal), abs=1e-12
    )


def test_terrain_bound_is_admissible() -> None:
    task = make_moonwalker_task(flat=False)
    rng = np.random.default_rng(0)
    for _ in range(50):
        a = task.space.sample(rng)
        b = task.space.sample(rng)
        cost = task.objective.edge_cost(a, b)
        bound = task.objective.edge_cost_bound(a, b)
        assert bound <= cost + 1e-12
        assert cost >= task.space.distance(a, b) - 1e-12


def test_straight_segment_terrain_integral() -> None:
    """A planar straight line has surface length >= its horizontal length."""
    task = make_moonwalker_task(flat=False)
    a = np.array([-2.0, 0.0])
    b = np.array([2.0, 0.0])
    cost = task.objective.edge_cost(a, b)
    assert cost > 4.0
    # Comparing quadrature orders is a cheap consistency check.
    fine = make_moonwalker_task(flat=False, quadrature_nodes=256)
    assert fine.objective.edge_cost(a, b) == pytest.approx(cost, rel=1e-3)


def test_moonwalker_circle_obstacle() -> None:
    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    assert not task.space.is_motion_valid(np.array([-1.0, 0.0]), np.array([1.0, 0.0]))
    assert task.space.is_motion_valid(np.array([-1.0, 1.0]), np.array([1.0, 1.0]))
    assert task.space.clearance(np.array([-1.0, 0.0])) == pytest.approx(0.5)


def test_se2_wrap_and_distance_invariance() -> None:
    task = make_se2_task()
    a = np.array([0.0, 0.0, 3.0])
    b = np.array([0.0, 0.0, -3.0])
    # 3 rad and -3 rad are 0.283 rad apart on the circle.
    assert task.space.distance(a, b) == pytest.approx(task.space.radius * (2 * np.pi - 6.0))
    # Adding 2 pi to either endpoint must not change distance or interpolation.
    assert task.space.distance(
        task.space.wrap(np.concatenate([a, [0, 0, 2 * np.pi]])), b
    ) == pytest.approx(task.space.distance(a, b))
    middle = task.space.interpolate(a, b, 0.5)
    assert abs(float(wrap_angle(middle[2]))) == pytest.approx(np.pi, abs=1e-9)


def test_se2_start_goal_valid_and_shortest_arc() -> None:
    task = make_se2_task()
    assert task.space.is_valid(task.start)
    assert task.space.is_valid(task.goal)
    # 179 deg -> -179 deg is a 2 deg rotation.
    d = task.space.distance(
        np.array([0.0, 0.0, np.deg2rad(179)]), np.array([0.0, 0.0, np.deg2rad(-179)])
    )
    assert d == pytest.approx(task.space.radius * np.deg2rad(2.0), rel=1e-6)


@pytest.mark.gym
def test_point_maze_fixed_seed() -> None:
    from planbench.envs import make_point_maze_task

    task = make_point_maze_task(seed=13)
    assert task.space.dim == 2
    assert task.space.is_valid(task.start)
    assert task.space.is_valid(task.goal)
    assert len(task.space.walls) > 0
    # The 2-D planner should find a valid path on the S-shaped maze.
    from planbench.core.planner import Budget
    from planbench.planners import RRTConnect

    result = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_time=1.0))
    assert result.solved
    validation = validate_path(
        task.space, task.objective, result.best_path, start=task.start, goal=task.goal
    )
    assert validation.valid


def test_cylinder_dimensions_are_length_then_radius() -> None:
    # MotionBenchMaker stores [length, radius]: this one is 2 m long and 0.1 m thick.
    cylinder = Primitive("cylinder", (2.0, 0.1), np.eye(3), np.zeros(3))
    points = np.array([[0.0, 0.0, 0.9], [0.5, 0.0, 0.0], [0.0, 0.0, 1.5]])
    assert cylinder.signed_distance(points) == pytest.approx([-0.1, 0.4, 0.5])
