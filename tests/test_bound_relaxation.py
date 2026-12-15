"""Regression checks for the Phase 4 search budgets and strict acceptance."""

import numpy as np
import pytest

from planbench.core.objective import WeightedPathLengthObjective
from planbench.core.planner import Budget, BudgetTracker
from planbench.core.validate import validate_path
from planbench.envs import make_moonwalker_task
from planbench.planners import (
    AORRTC,
    AdaptiveRelaxation,
    AORRTCParams,
    AORRTCStar,
    StagnationRelaxation,
)


def test_stagnation_is_a_single_pulse_even_when_no_path_improves() -> None:
    """Two strict batches precede each pulse, including after a failed pulse."""
    policy = StagnationRelaxation()
    np.testing.assert_allclose([policy(10, i) for i in range(7)], [10, 10, 11, 10, 10, 11, 10])


def test_adaptive_slack_saturates_and_tapers() -> None:
    """An explicit 20% cap is attained only at full stagnation with no work spent."""
    policy = AdaptiveRelaxation(epsilon=0.2, saturation=5)
    assert policy(100, 0, 0) == 100
    assert policy(100, 2, 0.2) == pytest.approx(106.4)
    assert policy(100, 5, 0.4) == pytest.approx(112)
    assert policy(100, 12, 0) == pytest.approx(120)
    assert policy(100, 10, 1) == 100


def test_adaptive_uses_the_first_budget_to_expire(monkeypatch) -> None:
    """Exercise wall-clock and work fractions without timing-dependent assertions."""
    planner = AORRTC(make_moonwalker_task(), bound_policy="adaptive")
    planner.tracker = BudgetTracker(Budget(max_time=1, max_work=100))
    monkeypatch.setattr(planner.tracker, "elapsed", lambda: 0.25)
    assert planner._next_bound(100, 5) == pytest.approx(115)
    planner.tracker.tick(80)
    assert planner._next_bound(100, 5) == pytest.approx(104)


@pytest.mark.parametrize(
    "params",
    [
        {"batch_size": 0},
        {"batch_size": 2.5},
        {"epsilon": -0.01},
        {"epsilon": np.nan},
        {"saturation": 0},
        {"patience": -1},
        {"bound_policy": "unknown"},
    ],
)
def test_invalid_experiment_parameters(params) -> None:
    """Reject policies that cannot define finite, positive batches."""
    with pytest.raises(ValueError):
        AORRTC(make_moonwalker_task(), **params)


def test_default_and_nonbinding_strict_batches_have_identical_traces() -> None:
    """Batching cannot change the cost trace until a cap is actually reached."""
    task = make_moonwalker_task()
    budget = Budget(max_work=400)
    baseline = AORRTC(task, seed=3).solve(budget)
    strict = AORRTC(task, seed=3, batch_size=500, bound_policy="strict").solve(budget)
    assert baseline.solved and strict.solved
    assert [(e.work, e.cost) for e in baseline.events] == [(e.work, e.cost) for e in strict.events]
    np.testing.assert_array_equal(baseline.best_path, strict.best_path)
    assert strict.stats.relaxation_activations == 0


def test_first_solution_is_shared_and_all_improvements_are_valid() -> None:
    """A time-independent work run can be checked event by event."""
    task = make_moonwalker_task()
    first = []
    for policy in ["strict", "fixed", "stagnation", "adaptive"]:
        result = AORRTC(task, seed=0, batch_size=100, bound_policy=policy).solve(
            Budget(max_work=1000)
        )
        assert result.solved and result.stats.iterations == 1000
        first.append((result.events[0].work, result.events[0].cost))
        previous = float("inf")
        for event in result.events:
            check = validate_path(
                task.space, task.objective, event.path, start=task.start, goal=task.goal
            )
            assert check.valid and check.cost == pytest.approx(event.cost)
            assert event.cost < previous
            previous = event.cost
        assert result.stats.relaxed_improvements <= result.stats.relaxed_candidates
        assert result.stats.relaxation_activations <= result.stats.batches
        if policy != "strict":
            assert result.stats.relaxation_activations > 0
    assert len(set(first)) == 1


def test_connect_respects_batch_boundaries_and_last_partial_batch(monkeypatch) -> None:
    """With a one-step cap even the greedy connection must wait for a new batch."""
    task = make_moonwalker_task()
    planner = AORRTC(task, seed=0, batch_size=1, bound_policy="stagnation")
    search = planner._bidirectional_search
    lengths = []

    def trace(cmax, cost_bounded):
        before = planner.tracker.work
        path = search(cmax, cost_bounded)
        if cost_bounded:
            lengths.append(planner.tracker.work - before)
        return path

    monkeypatch.setattr(planner, "_bidirectional_search", trace)
    result = planner.solve(Budget(max_work=65))
    assert result.solved and lengths and set(lengths) == {1}
    assert result.stats.relaxation_activations == len(lengths) // 3
    assert result.stats.iterations == 65


def test_complete_search_stops_at_known_optimum() -> None:
    """A flat unobstructed problem needs no sampling after a straight-line shortcut."""
    task = make_moonwalker_task(flat=True)
    result = AORRTC(task, batch_size=25).solve(Budget(max_work=500))
    assert result.status == "lower_bound"
    assert result.best_cost == pytest.approx(8.0)
    assert result.stats.iterations < 500


def test_sampling_stall_does_not_spin_with_work_only_budget(monkeypatch) -> None:
    """No extension attempt means the work counter cannot terminate a stalled run."""
    planner = AORRTC(make_moonwalker_task(), batch_size=10)
    monkeypatch.setattr(planner, "_sample", lambda *args: None)
    result = planner.solve(Budget(max_work=100))
    assert result.status == "sampling_stalled"
    assert not result.solved and result.stats.iterations == 0


def test_sampling_stall_uses_the_whole_time_limit(monkeypatch) -> None:
    """Useless samples must not end a run that still has time."""
    planner = AORRTC(make_moonwalker_task())
    monkeypatch.setattr(planner, "_sample", lambda *args: None)
    result = planner.solve(Budget(max_time=0.05))
    assert result.status == "timeout" and result.wall_time >= 0.05


def test_shortcut_win_requires_over_bound_raw_candidate_and_valid_endpoint(monkeypatch) -> None:
    """Only improvements from previously excluded candidates count as wins."""
    task = make_moonwalker_task(flat=True)
    planner = AORRTC(task, bound_policy="fixed")
    planner.tracker = BudgetTracker(Budget(max_work=100))
    detour = np.array([task.start, [0.0, 2.0], task.goal])
    incumbent = np.array([task.start, [0.0, 1.0], task.goal])
    original = planner._accept(incumbent, task.objective.path_cost(incumbent), float("inf"))
    assert planner._process_candidate(detour, original, True) == pytest.approx(8)
    assert [event.cost for event in planner.events] == [original, 8.0]
    # Simulate interruption of vertex reduction: the retained prefix is short but incomplete.
    monkeypatch.setattr("planbench.planners.aorttc.simplify_path", lambda *a, **k: detour[:2])
    assert planner._process_candidate(detour, 8.0, True) == 8
    row = planner._finalize("timeout").record()
    assert row["relaxed_candidates"] == 2 and row["relaxed_improvements"] == 1
    assert row["shortcut_time"] >= 0


def test_expired_deadline_excludes_late_valid_paths(monkeypatch) -> None:
    """A valid candidate does not qualify if validation finished too late."""
    task = make_moonwalker_task(flat=True)
    planner = AORRTC(task)
    planner.tracker = BudgetTracker(Budget(max_time=0.1))
    monkeypatch.setattr(planner.tracker, "elapsed", lambda: 0.101)
    planner._accept(np.array([task.start, task.goal]), 8.0, float("inf"))
    assert not planner.events


def test_refinement_stops_on_objective_bound_instead_of_configuration_distance() -> None:
    """The objective may have smaller units than distance, as on Panda."""
    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    task.objective = WeightedPathLengthObjective(
        task.space, weights=[0.25, 0.25], estimator_weights=[0.25, 0.25]
    )
    result = AORRTCStar(task, seed=3, batch_size=25).solve(Budget(max_work=300))
    assert result.solved
    assert task.objective.heuristic(task.start, task.goal) < result.best_cost
    assert result.best_cost < task.space.distance(task.start, task.goal)
    assert result.stats.batches > 0 and result.status != "lower_bound"


def test_named_variant_retains_bound_parameters_and_event_cost_counters() -> None:
    """The shared params API and the runner's keyword API give identical traces."""
    task = make_moonwalker_task()
    settings = dict(bound_policy="adaptive", epsilon=0.1, batch_size=32, saturation=3)
    budget = Budget(max_work=500)
    structured = AORRTCStar(task, seed=7, params=AORRTCParams(**settings)).solve(budget)
    keywords = AORRTCStar(task, seed=7, **settings).solve(budget)
    assert structured.stats.relaxation_activations == keywords.stats.relaxation_activations > 0
    assert [(e.work, e.cost) for e in structured.events] == [
        (e.work, e.cost) for e in keywords.events
    ]
    for event in structured.events:
        assert 0 < event.edge_cost_calls <= structured.stats.edge_cost_calls
        assert 0 < event.integral_evals <= structured.stats.integral_evals
        assert 0 <= event.edge_bound_calls <= structured.stats.edge_bound_calls
