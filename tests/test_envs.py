"""Analytic and regression tests for the benchmark environments."""

from __future__ import annotations

import json

import numpy as np
import pytest

from planbench.envs import (
    Hill,
    MoonwalkerMap,
    MoonwalkerSpace,
    SE2PianoMap,
    load_moonwalker_map,
    load_se2_map,
    make_moonwalker_task,
    make_moonwalker_task_from_map,
    make_se2_task,
    make_se2_task_from_map,
    save_moonwalker_map,
    save_se2_map,
)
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


def test_se2_rotation_weight_costs_more_but_bound_stays_unit_weight() -> None:
    task = make_se2_task(rotation_weight=2.0)
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.5, 0.0, 1.5])
    assert task.objective.edge_cost(a, b) > task.space.distance(a, b)
    # The estimator is deliberately the unit-weight configuration metric.
    assert task.objective.edge_cost_bound(a, b) == pytest.approx(task.space.distance(a, b))
    assert task.objective.edge_cost_bound(a, b) <= task.objective.edge_cost(a, b)

    # A bound cannot be made heavier than the true objective.
    with pytest.raises(ValueError):
        make_se2_task(rotation_weight=1.0, estimator_rotation_weight=2.0)


def test_se2_map_json_roundtrip_and_task(tmp_path) -> None:
    map_config = SE2PianoMap(
        name="roundtrip",
        low=(-3.0, -2.0),
        high=(3.0, 2.0),
        width=0.8,
        height=0.4,
        start=(-2.0, 0.0, 0.0),
        goal=(2.0, 0.0, 1.0),
        obstacles=((0.0, -2.0, 0.4, -1.2),),
    )
    map_dir = save_se2_map(map_config, directory=tmp_path)
    assert map_dir == tmp_path / "roundtrip"
    assert (map_dir / "map.json").is_file()
    loaded = load_se2_map(map_dir)
    assert loaded == map_config
    assert load_se2_map("roundtrip", directory=tmp_path) == map_config

    task = make_se2_task_from_map(loaded, rotation_weight=1.5)
    assert task.name == "roundtrip"
    assert task.objective.edge_cost_bound(task.start, task.goal) <= task.objective.edge_cost(
        task.start, task.goal
    )
    np.testing.assert_allclose(task.start, map_config.start)
    np.testing.assert_allclose(task.goal, map_config.goal)


def test_saved_piano_maps_load_and_are_valid() -> None:
    for name in ("easy", "medium", "hard"):
        map_config = load_se2_map(name)
        assert map_config.name == name
        task = make_se2_task_from_map(map_config)
        assert task.space.is_valid(task.start)
        assert task.space.is_valid(task.goal)
        assert task.objective.edge_cost_bound(task.start, task.goal) <= task.objective.edge_cost(
            task.start, task.goal
        )


def test_cylinder_dimensions_are_length_then_radius() -> None:
    # MotionBenchMaker stores [length, radius]: this one is 2 m long and 0.1 m thick.
    cylinder = Primitive("cylinder", (2.0, 0.1), np.eye(3), np.zeros(3))
    points = np.array([[0.0, 0.0, 0.9], [0.5, 0.0, 0.0], [0.0, 0.0, 1.5]])
    assert cylinder.signed_distance(points) == pytest.approx([-0.1, 0.4, 0.5])


def test_rotated_anisotropic_hill_gradient_matches_finite_difference() -> None:
    hill = Hill(center=(2.0, 3.0), height=2.5, width_x=0.7, width_y=1.9, rotation=0.6)
    x = np.array([2.3, 1.5])
    y = np.array([3.2, 2.8])
    gx, gy = hill.gradient(x, y)
    eps = 1e-6
    fd_x = (hill.evaluate(x + eps, y) - hill.evaluate(x - eps, y)) / (2.0 * eps)
    fd_y = (hill.evaluate(x, y + eps) - hill.evaluate(x, y - eps)) / (2.0 * eps)
    np.testing.assert_allclose(gx, fd_x, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(gy, fd_y, rtol=1e-6, atol=1e-8)


def test_moonwalker_hills_sum_and_legacy_config_is_preserved() -> None:
    hills = (
        Hill(center=(2.0, 3.0), height=2.0, width_x=0.7, width_y=1.5, rotation=0.3),
        Hill(center=(7.0, 6.0), height=1.2, width_x=1.4, width_y=0.5, rotation=1.1),
    )
    space = MoonwalkerSpace(low=(0.0, 0.0), high=(10.0, 10.0), hills=hills, amplitude=0.0)
    x = np.array([2.4, 6.7])
    y = np.array([3.1, 6.2])
    np.testing.assert_allclose(
        space.height(x, y), hills[0].evaluate(x, y) + hills[1].evaluate(x, y)
    )

    legacy = make_moonwalker_task(flat=True)
    assert set(legacy.space.config()) == {
        "name",
        "amplitude",
        "sigma_x",
        "sigma_y",
        "low",
        "high",
        "obstacles",
    }


def test_moonwalker_map_json_roundtrip_and_task(tmp_path) -> None:
    map_config = MoonwalkerMap(
        name="roundtrip",
        hills=(
            Hill(center=(3.0, 4.0), height=2.5, width_x=0.8, width_y=2.0, rotation=0.4),
            Hill(center=(7.0, 2.0), height=-0.8, width_x=1.5, width_y=0.7, rotation=1.2),
        ),
        obstacles=((1.0, 8.0, 0.5), (8.0, 5.0, 0.7)),
    )
    map_dir = save_moonwalker_map(map_config, directory=tmp_path)
    assert map_dir == tmp_path / "roundtrip"
    assert (map_dir / "map.json").is_file()
    loaded = load_moonwalker_map(map_dir)
    assert loaded == map_config
    assert load_moonwalker_map("roundtrip", directory=tmp_path) == map_config

    task = make_moonwalker_task_from_map(loaded)
    assert task.name == "roundtrip"
    np.testing.assert_allclose(task.start, map_config.start)
    np.testing.assert_allclose(task.goal, map_config.goal)
    assert task.space.hills == loaded.hills
    assert task.objective.name == "terrain"


def test_moonwalker_legacy_flat_map_still_loads(tmp_path) -> None:
    map_config = MoonwalkerMap(name="legacy", hills=())
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps(map_config.to_dict()))
    assert load_moonwalker_map(legacy) == map_config
