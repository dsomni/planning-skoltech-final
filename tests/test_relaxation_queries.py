"""Check the cost-bound tasks against the fixed configurations in notebooks 01–03."""

import numpy as np
import pytest

from planbench.envs import (
    load_moonwalker_map,
    load_se2_map,
    make_moonwalker_task_from_map,
    make_se2_task_from_map,
)
from planbench.envs.relaxation_queries import make_query


@pytest.mark.parametrize(
    ("environment", "index", "name"),
    [
        ("moonwalker", 0, "mountain"),
        ("moonwalker", 1, "serpentine"),
        ("moonwalker", 2, "labyrinth"),
        ("se2", 0, "slalom"),
        pytest.param("panda", 0, "mbm-table_pick-2", marks=pytest.mark.mbm),
    ],
)
def test_bound_tasks_match_cost_notebooks(environment, index, name):
    """Use the team map files, endpoints, collision geometry and objective settings."""
    if environment == "moonwalker":
        baseline = make_moonwalker_task_from_map(load_moonwalker_map(name), objective="terrain")
    elif environment == "se2":
        baseline = make_se2_task_from_map(
            load_se2_map(name), rotation_weight=6.0, estimator_rotation_weight=1.0
        )
    else:
        from planbench.envs.mbm import DATA_DIR, make_mbm_task

        if not (DATA_DIR / "panda_spherized.urdf").exists():
            pytest.skip("local MotionBenchMaker data unavailable")
        baseline = make_mbm_task(
            "table_pick",
            2,
            true_cost="end_effector",
            estimator="end_effector_endpoint",
            rotation_weight=2.0,
            quadrature_nodes=16,
        )
    task = make_query(environment, "test", index)
    assert task.name == name
    assert task.config() == baseline.config()
    assert not task.space.is_motion_valid(task.start, task.goal)

    # The edge may be blocked. Testing the lower bound is independent of validity.
    estimate = task.objective.edge_cost_bound(task.start, task.goal)
    assert estimate <= task.objective.edge_cost(task.start, task.goal) + 1e-12
    task.start[0] += 1
    repeated = make_query(environment, "test", index)
    np.testing.assert_array_equal(repeated.start, baseline.start)
    assert repeated.objective.counters()["edge_calls"] == 0


@pytest.mark.parametrize(
    ("environment", "split", "index"),
    [
        ("maze", "test", 0),
        ("moonwalker", "dev", 0),
        ("moonwalker", "test", 3),
        ("moonwalker", "test", True),
        ("se2", "test", -1),
        ("se2", "test", 1),
        ("panda", "test", 1),
    ],
)
def test_invalid_query_identifiers_are_rejected(environment, split, index):
    """Do not silently substitute a legacy map or a different Panda request."""
    with pytest.raises(ValueError):
        make_query(environment, split, index)
