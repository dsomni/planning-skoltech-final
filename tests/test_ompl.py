"""Parity checks against the OMPL reference oracle (optional dependency)."""

from __future__ import annotations

from statistics import median

import pytest

from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task

pytestmark = [pytest.mark.ompl, pytest.mark.slow]


def _ompl_available() -> bool:
    try:
        import ompl  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _ompl_available(), reason="ompl extra not installed")
def test_rrtconnect_matches_ompl_distributionally() -> None:
    """Compare two samples of unsimplified first solutions on the same task."""
    from planbench.planners import RRTConnect
    from planbench.planners.ompl_adapter import OMPLPlanner

    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    python_costs, ompl_costs = [], []
    # OMPL's adapter returns the raw path and does not seed the C++ sampler.
    # Match the postprocessing and compare medians across independent streams.
    for seed in range(30):
        ours = RRTConnect(task, seed=seed, range=0.5, simplify=False).solve(Budget(max_work=5000))
        ompl = OMPLPlanner(task, seed=seed, planner="rrtconnect", range=0.5).solve(
            Budget(max_time=1.0)
        )
        assert ours.solved and ompl.solved
        python_costs.append(ours.best_cost)
        ompl_costs.append(ompl.best_cost)
    reference = median(ompl_costs)
    assert abs(median(python_costs) - reference) / reference < 0.2


@pytest.mark.skipif(not _ompl_available(), reason="ompl extra not installed")
def test_aorttc_matches_ompl_on_flat_with_obstacle() -> None:
    from planbench.planners import AORRTC
    from planbench.planners.ompl_adapter import OMPLPlanner

    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    ours = AORRTC(task, seed=0, range=0.5).solve(Budget(max_time=1.5))
    ompl = OMPLPlanner(task, seed=0, planner="aorttc", range=0.5).solve(Budget(max_time=1.5))
    assert ours.solved and ompl.solved
    # The terrain proposal's exact-cost patch and OMPL's implementation should
    # converge to the same neighbourhood on a Euclidean task.
    assert abs(ours.best_cost - ompl.best_cost) / ompl.best_cost < 0.05


@pytest.mark.skipif(not _ompl_available(), reason="ompl extra not installed")
def test_ompl_aorttc_i_records_only_the_final_path() -> None:
    from planbench.planners import AORRTCI

    task = make_moonwalker_task(flat=False, obstacles=((0.0, 0.0, 0.6),))
    result = AORRTCI(task, seed=0, range=0.5).solve(Budget(max_time=0.5))
    assert result.solved
    assert result.planner_name == "aorttc-i"
    # The binding exposes no intermediate-solution callback, so the adapter
    # has only the final path.
    assert len(result.events) == 1


@pytest.mark.skipif(not _ompl_available(), reason="ompl extra not installed")
def test_ompl_rrtconnect_i_records_only_the_final_path() -> None:
    from planbench.planners import RRTConnectI

    task = make_moonwalker_task(flat=False, obstacles=((0.0, 0.0, 0.6),))
    result = RRTConnectI(task, seed=0, range=0.5).solve(Budget(max_time=1.0))
    assert result.solved
    assert result.planner_name == "rrt-connect-i"
    assert len(result.events) == 1
