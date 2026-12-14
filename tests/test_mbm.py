"""MotionBenchMaker smoke test: 7-DoF Panda on one primitive-only scene."""

from __future__ import annotations

import numpy as np
import pytest

from planbench.core.planner import Budget
from planbench.core.validate import validate_path

pytestmark = pytest.mark.mbm


def test_mbm_box_task_and_plan() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task
    from planbench.planners import RRTConnect

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")

    task = make_mbm_task("box", 1)
    assert task.dim == 7
    assert task.space.model.dim == 7
    assert len(task.space.model.sphere_radii) > 20
    assert task.space.is_valid(task.start)
    assert task.space.is_valid(task.goal)

    result = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_work=2000))
    assert result.solved
    validation = validate_path(
        task.space, task.objective, result.best_path, start=task.start, goal=task.goal
    )
    assert validation.valid, validation.reason


def test_mbm_forward_kinematics_shape() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task("box", 1)
    centers, radii = task.space.model.spheres(task.start)
    assert centers.shape == (len(radii), 3)
    assert np.all(radii > 0)


def test_mbm_table_pick_endpoints_are_valid() -> None:
    """With swapped cylinder dimensions, every `table_pick` goal was in collision."""
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    for index in (1, 2, 3):
        task = make_mbm_task("table_pick", index)
        assert task.space.is_valid(task.start)
        assert task.space.is_valid(task.goal)
