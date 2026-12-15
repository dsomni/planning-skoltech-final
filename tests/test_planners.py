"""Planner regression tests: correctness, monotonicity, and validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from planbench.core.path import simplify_path
from planbench.core.planner import Budget
from planbench.core.validate import validate_path
from planbench.envs import (
    load_moonwalker_map,
    make_moonwalker_task,
    make_moonwalker_task_from_map,
    make_se2_task,
)
from planbench.planners import (
    AORRTC,
    AORRTCR,
    AORRTCRS,
    AORRTCParams,
    AORRTCStar,
    AORRTCTerrain,
    AORRTCVanilla,
    RRTConnect,
)


def _assert_valid(task, result) -> None:
    assert result.solved
    validation = validate_path(
        task.space, task.objective, result.best_path, start=task.start, goal=task.goal
    )
    assert validation.valid, validation.reason
    np.testing.assert_allclose(validation.cost, result.best_event.cost, rtol=1e-6)


def test_rrt_connect_finds_near_straight_path_on_flat() -> None:
    task = make_moonwalker_task(flat=True)
    result = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_work=3000))
    _assert_valid(task, result)
    # The unobstructed optimum is the straight line of length 8.
    assert result.best_cost <= 8.05


def test_rrt_connect_avoids_obstacle() -> None:
    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    result = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_work=3000))
    _assert_valid(task, result)
    assert result.best_cost > 8.0
    assert result.best_cost < 10.0


def test_simplifier_keeps_the_endpoint_when_budget_runs_out() -> None:
    class _ExhaustAfterOneCheck:
        calls = 0

        def exhausted(self) -> bool:
            self.calls += 1
            return self.calls > 1

    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    path = np.array(
        [[-2.0, 0.0], [-1.0, 1.0], [0.0, 1.5], [1.0, 1.0], [2.0, 0.0]],
        dtype=float,
    )
    simplified = simplify_path(
        task.space,
        task.objective,
        path,
        np.random.default_rng(0),
        budget=_ExhaustAfterOneCheck(),
    )
    np.testing.assert_allclose(simplified[0], path[0])
    np.testing.assert_allclose(simplified[-1], path[-1])


def test_aorttc_improves_monotonically() -> None:
    task = make_moonwalker_task(flat=False)
    result = AORRTC(task, seed=0, range=0.5).solve(Budget(max_time=1.5))
    _assert_valid(task, result)
    costs = [event.cost for event in result.events]
    assert costs == sorted(costs, reverse=True)
    assert costs[-1] < costs[0]
    assert result.stats.first_solution_time <= result.events[-1].time


def test_aorttc_terrain_beats_planar_baseline() -> None:
    """The terrain-aware planner should find a lower surface cost than a planner
    that only optimises horizontal distance on the same height field."""
    terrain_task = make_moonwalker_task(flat=False, objective="terrain")
    planar_task = make_moonwalker_task(flat=False, objective="path_length")
    terrain = AORRTC(terrain_task, seed=0, range=0.5).solve(Budget(max_time=2.0))
    planar = AORRTC(planar_task, seed=0, range=0.5).solve(Budget(max_time=2.0))
    _assert_valid(terrain_task, terrain)
    _assert_valid(planar_task, planar)
    # Rescore both paths with the terrain objective.
    terrain_cost = terrain_task.objective.path_cost(terrain.best_path)
    planar_cost = terrain_task.objective.path_cost(planar.best_path)
    assert terrain_cost <= planar_cost + 0.15


def test_aorttc_on_se2() -> None:
    task = make_se2_task()
    result = AORRTC(task, seed=0, range=0.5).solve(Budget(max_time=1.5))
    _assert_valid(task, result)
    assert result.best_cost < 9.0


def test_vanilla_and_patched_aorttc_counters() -> None:
    """The two cost modes are distinct and expose their estimator usage."""
    task = make_moonwalker_task(flat=False)
    vanilla = AORRTCVanilla(task, seed=0, range=0.5).solve(Budget(max_time=1.0))
    patched = AORRTCTerrain(task, seed=0, range=0.5).solve(Budget(max_time=1.0))
    _assert_valid(task, vanilla)
    _assert_valid(task, patched)
    # Vanilla stores c_hat, so it must query the cheap bound many times and
    # spend very few exact integrals on path costs.
    assert vanilla.stats.edge_bound_calls > 0
    assert vanilla.stats.edge_cost_calls >= 1
    # The patch charges exact costs for accepted edges, so it performs many
    # more surface integrals than vanilla.
    assert patched.stats.edge_cost_calls > vanilla.stats.edge_cost_calls
    assert patched.stats.integral_evals > 0


def test_invalid_cost_mode_rejected() -> None:
    task = make_moonwalker_task(flat=True)
    import pytest

    with pytest.raises(ValueError):
        AORRTC(task, cost_mode="not-a-mode")


def test_named_variants_expose_the_expected_cost_accounting() -> None:
    """AORRTC-rs makes the estimator exact; AORRTC* keeps it cheap."""
    task = make_moonwalker_task(flat=False, obstacles=((0.0, 0.0, 0.5),))
    true_estimate = AORRTCRS(task, seed=0, range=0.5).solve(Budget(max_work=300))
    patched = AORRTCStar(task, seed=0, range=0.5).solve(Budget(max_work=300))
    _assert_valid(task, true_estimate)
    _assert_valid(task, patched)

    # AORRTC-rs passes c through the estimator, so it makes no calls to the
    # actual cheap bound; every screening edge is an integral.
    assert true_estimate.stats.edge_bound_calls == 0
    assert true_estimate.stats.edge_cost_calls > 0
    # The patched planner filters with cheap c_hat calls and integrates only
    # survivors, so its true-cost count is much smaller.
    assert patched.stats.edge_bound_calls > 0
    assert patched.stats.edge_cost_calls > 0
    assert true_estimate.stats.edge_cost_calls > patched.stats.edge_cost_calls
    # The last solution event snapshots cumulative counts at the final
    # incumbent; it cannot exceed the total cost of the whole run.
    snapshot = patched.events[-1]
    assert 0 < snapshot.edge_cost_calls <= patched.stats.edge_cost_calls
    assert 0 < snapshot.edge_bound_calls <= patched.stats.edge_bound_calls
    assert AORRTCR.name == "aorttc-r"
    assert AORRTCRS.name == "aorttc-rs"
    assert AORRTCStar.name == "aorttc-*"


def test_aortc_params_dataclass_roundtrip() -> None:
    task = make_moonwalker_task(flat=True)
    params = AORRTCParams(range=0.25, simplify_iters=10, estimate_mode="exact")
    planner = AORRTC(task, seed=0, params=params)
    assert planner.params == params
    assert planner.range == 0.25
    assert planner.cost_mode == "exact"
    assert planner.estimate_mode == "exact"

    variant = AORRTCR(task, seed=0, params=AORRTCParams(range=0.4))
    assert variant.range == 0.4
    assert variant.cost_mode == "estimate"
    assert variant.estimate_mode == "bound"

    import pytest

    with pytest.raises(ValueError):
        AORRTCParams(cost_mode="not-a-mode")


def test_simplify_path_keeps_the_goal_when_the_budget_ends() -> None:
    # The budget is already used up, so vertex reduction stops after its first step.
    # The rest of the path has to stay: a path without its end would look too cheap.
    class UsedUp:
        def exhausted(self) -> bool:
            return True

    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    path = np.array([[-4.0, 0.0], [-2.0, 1.0], [0.0, 2.0], [2.0, 1.0], [4.0, 0.0]])
    short = simplify_path(
        task.space, task.objective, path, np.random.default_rng(0), budget=UsedUp()
    )
    validation = validate_path(task.space, task.objective, short, start=task.start, goal=task.goal)
    assert validation.valid, validation.reason


def test_aortc_new_switches_default_to_shared_behaviour() -> None:
    """The new sampling/resampling parameters must not change the default algorithm."""
    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    default = AORRTC(task, seed=0, range=0.5).solve(Budget(max_work=300))
    explicit = AORRTC(
        task,
        seed=0,
        range=0.5,
        params=AORRTCParams(
            range=0.5,
            sampler="rejection",
            resample=True,
            resample_in_connect=True,
        ),
    ).solve(Budget(max_work=300))
    assert [(event.work, event.cost) for event in default.events] == [
        (event.work, event.cost) for event in explicit.events
    ]
    _assert_valid(task, explicit)

    # Direct sampling and the resampling switch are explicit experiments, not
    # changes to the default planner.
    direct = AORRTC(task, seed=1, range=0.5, sampler="direct").solve(Budget(max_work=300))
    _assert_valid(task, direct)
    no_resample = AORRTC(
        task,
        seed=1,
        range=0.5,
        params=AORRTCParams(range=0.5, sampler="direct", resample=False),
    ).solve(Budget(max_work=300))
    _assert_valid(task, no_resample)


def test_invalid_sampler_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        AORRTCParams(sampler="not-a-sampler")


def test_connect_stops_when_a_step_repeats() -> None:
    """One CONNECT call must not add the same vertex until the budget ends."""

    class Recorder(AORRTCR):
        longest = 0

        def _connect_bounded(self, *args, **kwargs):
            before = self.tracker.work
            result = super()._connect_bounded(*args, **kwargs)
            self.longest = max(self.longest, self.tracker.work - before)
            return result

    path = Path(__file__).resolve().parents[1] / "data" / "moonwalker" / "labyrinth" / "map.json"
    for seed in range(3):
        task = make_moonwalker_task_from_map(load_moonwalker_map(path))
        planner = Recorder(task, seed=seed, range=0.5)
        planner.solve(Budget(max_work=3000))
        # The map is 10 m wide, so a direct connection needs about 30 steps of 0.5 m.
        assert planner.longest < 100
