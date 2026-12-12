"""Verify split independence, known feasible paths, and optional benchmark inputs."""

import json

import numpy as np
import pytest

from planbench.core.validate import validate_path
from planbench.envs.relaxation_queries import make_query


@pytest.mark.parametrize(
    "environment",
    [
        "moonwalker",
        "se2",
        pytest.param("maze", marks=pytest.mark.gym),
        pytest.param("panda", marks=pytest.mark.mbm),
    ],
)
def test_query_splits_are_disjoint_and_repeatable(environment):
    if environment == "maze":
        pytest.importorskip("gymnasium_robotics")
    if environment == "panda":
        from planbench.envs.mbm import DATA_DIR

        if not (DATA_DIR / "panda_spherized.urdf").exists():
            pytest.skip("local MotionBenchMaker data unavailable")

    names = set()
    problems = set()
    for split in ("dev", "test"):
        for index in range(3):
            task = make_query(environment, split, index)
            original = task.config()
            names.add(task.name)
            # Compare actual geometry and endpoints, ignoring split and task labels.
            geometry = dict(original["space"])
            for key in ("seed", "problem", "index", "goal"):
                geometry.pop(key, None)
            problems.add(
                json.dumps([geometry, original["start"], original["goal"]], sort_keys=True)
            )

            if environment == "panda":
                assert task.dim == 7
                assert not task.space.is_motion_valid(task.start, task.goal)
            else:
                # Construct an explicit witness independent of the tested planners.
                if environment == "moonwalker":
                    path = np.array([task.start, task.goal])
                    assert task.objective.path_cost(path) > 8.0
                elif environment == "se2":
                    assert not task.space.is_motion_valid(task.start, task.goal)
                    path = np.array([task.start, [-2.5, 2.5, 0.0], task.goal])
                else:
                    assert not task.space.is_motion_valid(task.start, task.goal)
                    path = np.array(
                        [task.start, [1.0, task.start[1]], [1.0, task.goal[1]], task.goal]
                    )
                checked = validate_path(
                    task.space, task.objective, path, start=task.start, goal=task.goal
                )
                assert checked.valid, checked.reason

            # A previous run's mutable data must never leak across seeds.
            task.objective.edge_cost(task.start, task.goal)
            task.start[0] += 1
            repeated = make_query(environment, split, index)
            assert repeated.config() == original
            assert repeated.objective.counters()["edge_calls"] == 0
    assert len(names) == len(problems) == 6


@pytest.mark.parametrize(
    ("environment", "split", "index"),
    [("bad", "dev", 0), ("maze", "bad", 0), ("se2", "test", -1), ("moonwalker", "dev", 3)],
)
def test_invalid_query_identifiers_are_rejected(environment, split, index):
    with pytest.raises(ValueError):
        make_query(environment, split, index)
