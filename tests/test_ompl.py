"""Parity checks against the OMPL reference oracle (optional dependency)."""

from __future__ import annotations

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
    from planbench.planners import RRTConnect
    from planbench.planners.ompl_adapter import OMPLPlanner

    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    ours = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_work=5000))
    ompl = OMPLPlanner(task, seed=0, planner="rrtconnect", range=0.5).solve(Budget(max_time=1.0))
    assert ours.solved and ompl.solved
    # Both should find a path that clears the obstacle; exact paths differ.
    assert abs(ours.best_cost - ompl.best_cost) / ompl.best_cost < 0.2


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
