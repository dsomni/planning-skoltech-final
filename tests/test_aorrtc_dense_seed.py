from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from planbench.core.path import validate_path
from planbench.core.planner import Budget, BudgetTracker
from planbench.envs import make_moonwalker_task
from planbench.planners.aorrtc_dense_seed import AORRTCDenseSeed
from planbench.planners.aorttc import AORRTC


def make_task():
    return make_moonwalker_task(flat=True, objective="path_length", obstacles=((0.0, 0.0, 1.0),))


@pytest.mark.parametrize("mode,spacing", [("half", None), ("half", 1.0), ("bi", 1.0), ("bi", 0.5)])
def test_seed_chain(mode, spacing):
    task = make_task()
    p = AORRTCDenseSeed(task, seed_mode=mode, seed_spacing=spacing, range=0.5)
    p.tracker = BudgetTracker(Budget(max_work=1000))
    path = np.array([task.start, [-2.0, 2.0], [2.0, 2.0], task.goal])
    cap = task.objective.path_cost(path)
    p.events = [SimpleNamespace(path=path)]
    s, g = p._initial_trees(cap)
    for tree, other in [(s, task.goal), (g, task.start)]:
        assert len(tree) > 1
        for i in range(1, len(tree)):
            parent = tree.parent(i)
            assert 0 <= parent < i
            a, b = tree.state(parent), tree.state(i)
            assert task.space.is_motion_valid(a, b)
            assert tree.cost(i) == pytest.approx(tree.cost(parent) + task.objective.edge_cost(a, b))
            assert tree.cost(i) + task.objective.heuristic(other, b) < cap
            if spacing is not None:
                assert task.space.distance(a, b) <= 0.5 * spacing + 1e-10


def test_first_solution_and_paths():
    a = AORRTC(make_task(), seed=2, range=0.5).solve(Budget(max_work=1000))
    b = AORRTCDenseSeed(make_task(), seed=2, range=0.5).solve(Budget(max_work=1000))
    assert a.solved and b.solved
    assert a.events[0].work == b.events[0].work
    assert a.events[0].cost == pytest.approx(b.events[0].cost)
    np.testing.assert_allclose(a.events[0].path, b.events[0].path)
    for event in b.events:
        check = validate_path(
            b.task.space, b.task.objective, event.path, start=b.task.start, goal=b.task.goal
        )
        assert check.valid
        assert check.cost == pytest.approx(event.cost)
    assert all(v.cost < u.cost for u, v in pairwise(b.events))
