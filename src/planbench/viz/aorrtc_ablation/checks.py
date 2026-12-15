"""Given code: a check for each function you write. A check prints OK or says what is wrong."""

import numpy as np
from scipy.stats import ks_2samp

from . import aorrtc as A

from .helpers import Budget, make_simplify, problem
from planbench.core.metric import NeighborMetric
from planbench.core.tree import Tree as TeamTree
from planbench.core.validate import validate_path

INF = float("inf")


def _random_tree(task, rng, n=60):
    """A tree with random vertices; costs are at least the straight-line distance to the root."""
    t = A.Tree(task.start)
    while len(t) < n:
        x, j = task.space.sample(rng), rng.integers(len(t))
        t.add(x, j, t.costs[j] + task.space.distance(t.states[j], x))
    return t


def check_steer():
    s, rng = problem().space, np.random.default_rng(0)
    for _ in range(200):
        a, b = s.sample(rng), s.sample(rng)
        d = s.distance(a, b)
        x, reached = A.steer(s, a, b, 0.5)
        assert bool(reached) == (d <= 0.5), f"distance {d:.2f}, step 0.5, but reached = {reached}"
        assert abs(s.distance(a, x) - min(d, 0.5)) < 1e-9, "x_new is at the wrong distance from a"
        assert abs(s.distance(a, x) + s.distance(x, b) - d) < 1e-9, "x_new is not on the segment a-b"
    print("steer: OK")


def check_nearest(bounded=False):
    task, rng = problem(), np.random.default_rng(1)
    s = task.space
    for _ in range(400):
        t, x = _random_tree(task, rng), s.sample(rng)
        if not bounded:
            i = A.nearest(s, t, x)
            assert i is not None and np.isclose(s.distance(t.states[i], x), s.distance_many(t.states, x).min()), "not the nearest vertex"
            continue
        # Compare with the team's implementation of L46.
        team = TeamTree(s, task.start)
        for k in range(1, len(t)):
            team.add(t.states[k], t.parent[k], t.costs[k])
        c, alpha = s.distance(t.root, x) * rng.uniform(0.8, 6.0), rng.choice([0.0, 0.25, 1.0, 4.0])
        want = team.nearest_augmented(x, c, NeighborMetric(2.0, alpha), s.distance_many(t.states, x))
        got = A.nearest(s, t, x, c, alpha)
        assert (got is None) == (want is None), f"you returned {got}, expected {want}: check the constraint in L46"
        assert got == want, f"vertex {got} satisfies or ranks differently from {want}: check the ranking in L46 (alpha = {alpha})"
    print(f"nearest ({'with cost bound' if bounded else 'plain'}): OK")


def _parents(task, opts):
    """Parents chosen by `extend` in one seeded run."""
    rng, s, out = np.random.default_rng(7), task.space, []
    t = _random_tree(task, rng)
    for _ in range(200):
        x = s.sample(rng)
        near = next((i for i in range(len(t)) if s.is_motion_valid(t.states[i], x)), None)
        if near is not None:
            out.append(t.parent[A.extend(s, t, near, x, rng, opts)])
    return out


def check_extend(resample=False):
    task, rng = problem(), np.random.default_rng(2)
    s, opts, cheaper = task.space, A.Options(resample=resample), 0
    for _ in range(200):
        t = _random_tree(task, rng)
        near, x = int(rng.integers(len(t))), s.sample(rng)
        if not s.is_motion_valid(t.states[near], x):
            continue
        before, n = t.costs[near] + s.distance(t.states[near], x), len(t)
        i = A.extend(s, t, near, x, rng, opts)
        assert len(t) == n + 1 and i == n, "extend must add exactly one vertex and return its index"
        p = t.parent[i]
        assert np.isclose(t.costs[i], t.costs[p] + s.distance(t.states[p], x)), "stored cost != parent cost + edge cost"
        assert s.is_motion_valid(t.states[p], x), "the new parent edge is in collision: check L32"
        assert t.costs[i] <= before + 1e-9, "the new parent is more expensive than the one you were given"
        cheaper += t.costs[i] < before - 1e-9
        if not resample:
            assert p == near, "without resampling the parent must be i_near"
    if resample:
        assert _parents(task, opts) == _parents(task, opts), "the same seed gives different parents: take the random numbers from `rng`"
        # Straight from the root: g_hat(x) = c_new, and rounding can even make it slightly larger
        for _ in range(300):
            x = s.sample(rng)
            a, _ = A.steer(s, task.start, x, 0.5)
            b, _ = A.steer(s, a, x, 0.5)
            if s.is_motion_valid(task.start, b):
                t = A.Tree(task.start)
                A.extend(s, t, t.add(a, 0, s.distance(task.start, a)), b, rng, opts)
    assert not resample or cheaper > 20, f"a cheaper parent was found only {cheaper} times: is the loop running?"
    print(f"extend ({'with' if resample else 'without'} resampling): OK" + (f", cheaper parent in {cheaper} cases" if resample else ""))


def check_connect(bounded=False):
    task, rng = problem(), np.random.default_rng(3)
    s, opts, hit, miss = task.space, A.Options(resample=False), 0, 0
    for k in range(600):
        t, x = A.Tree(task.start), s.sample(rng)
        d = s.distance(task.start, x)
        tight = bounded and k % 3 == 2  # just enough budget: rounding decides whether the walk arrives
        c_left = np.nextafter(d, INF) if tight else (3.0 if bounded and k % 3 == 1 else INF)
        budget = Budget(max_work=1000)
        i = A.connect(s, t, x, c_left, rng, budget, opts)
        assert budget.work > 0, "call budget.tick() once per step"
        assert budget.work < 1000, "connect never stopped: what if a step brings the tree no closer to x?"
        if i is not None:
            assert np.allclose(t.states[i], x), "the returned vertex is not at x"
        possible = s.is_motion_valid(task.start, x) and d < c_left
        assert tight or (i is not None) == possible, f"reached = {i is not None}, but the straight line is {'free' if possible else 'blocked or too expensive'}"
        hit, miss = hit + (i is not None), miss + (i is None)
    print(f"connect ({'with cost bound' if bounded else 'plain'}): OK ({hit} reached, {miss} blocked or too expensive)")


def _check_path(task, path, c_max=INF):
    v = validate_path(task.space, task.objective, np.asarray(path), start=task.start, goal=task.goal)
    assert v.valid, f"invalid path: {v.reason}"
    assert v.cost < c_max, f"path cost {v.cost:.3f} is not below c_max = {c_max:.3f}"
    return v.cost


def check_rrt_connect(c_max=INF, seeds=20, work=3000):
    task, costs = problem(), []
    for seed in range(seeds):
        r = A.rrt_connect(task.space, task.start, task.goal, c_max, np.random.default_rng(seed), Budget(max_work=work), A.Options())
        if r.path is not None:
            costs.append(_check_path(task, r.path, c_max))
        for t in (r.start_tree, r.goal_tree):
            assert (t.costs >= task.space.distance_many(t.states, t.root) - 1e-9).all(), "a stored cost is below the straight line"
    need = seeds if c_max == INF else 0.8 * seeds
    assert len(costs) >= need, f"only {len(costs)}/{seeds} searches found a path"
    print(f"rrt_connect (c_max = {c_max:g}): OK, {len(costs)}/{seeds} solved, cost {min(costs):.2f} to {max(costs):.2f}")


def check_sampler(sampler):
    task, rng, c_max = problem(), np.random.default_rng(5), 9.0
    s = task.space
    x = np.array([A.sample_informed(s, task.start, task.goal, c_max, rng, Budget(max_time=20), A.Options(sampler=sampler)) for _ in range(4000)])
    f = s.distance_many(x, task.start) + s.distance_many(x, task.goal)
    assert (f < c_max).all(), "a sample is outside the informed set"
    assert all(s.contains(q) for q in x), "a sample is outside the bounds"
    assert not ((x == s.low) | (x == s.high)).any(), "samples lie exactly on the border of the map: moving them there is not uniform"
    ref = rng.uniform(s.low, s.high, (60000, 2))
    ref = ref[s.distance_many(ref, task.start) + s.distance_many(ref, task.goal) < c_max]
    # Same distribution? Compare the share of samples in each cell of a coarse grid.
    bins = [np.linspace(-4, 4, 9), np.linspace(-3, 3, 5)]
    p, q = (np.histogram2d(*a.T, bins=bins)[0] / len(a) for a in (x, ref))
    tv = 0.5 * np.abs(p - q).sum()
    assert tv < 0.06, f"samples are not uniform in the informed set (total variation {tv:.3f}, expected < 0.06)"
    print(f"sample_informed ({sampler}): OK, uniform in the informed set (total variation {tv:.3f})")
    if sampler == "direct":
        _check_direct()



def check_shared_sampler(sampler):
    """Check the shared direct/rejection sampler on the discs problem."""
    from planbench.planners.aorttc import sample_informed

    task, rng, c_max = problem(), np.random.default_rng(5), 9.0
    s = task.space
    x = np.array([
        sample_informed(s, task.start, task.goal, c_max, rng, Budget(max_time=20), sampler=sampler)
        for _ in range(4000)
    ])
    f = s.distance_many(x, task.start) + s.distance_many(x, task.goal)
    assert (f < c_max).all(), "a sample is outside the informed set"
    assert all(s.contains(q) for q in x), "a sample is outside the bounds"
    assert not ((x == s.low) | (x == s.high)).any(), "samples lie exactly on the border of the map"
    ref = rng.uniform(s.low, s.high, (60000, 2))
    ref = ref[s.distance_many(ref, task.start) + s.distance_many(ref, task.goal) < c_max]
    bins = [np.linspace(-4, 4, 9), np.linspace(-3, 3, 5)]
    p, q = (np.histogram2d(*a.T, bins=bins)[0] / len(a) for a in (x, ref))
    tv = 0.5 * np.abs(p - q).sum()
    assert tv < 0.06, f"samples are not uniform in the informed set (total variation {tv:.3f}, expected < 0.06)"
    print(f"shared sample_informed ({sampler}): OK, total variation {tv:.3f}")

def _check_direct():
    """Extra tests for direct sampling: no bound, an impossible bound, and the 7-D Panda joint space."""
    opts = A.Options(sampler="direct")
    task, rng = problem(), np.random.default_rng(6)
    s = task.space
    x = np.array([A.sample_informed(s, task.start, task.goal, INF, rng, Budget(max_time=5), opts) for _ in range(500)])
    assert all(s.contains(q) for q in x) and (np.ptp(x, axis=0) > 0.9 * (s.high - s.low)).all(), \
        "with c_max = INF the samples must cover the whole map"
    c_min = s.distance(task.start, task.goal)
    q = A.sample_informed(s, task.start, task.goal, 0.999 * c_min, rng, Budget(max_work=200, max_time=2), opts)
    assert q is None, "no state is useful when c_max is below the straight line: expected None when the budget ends"
    print("  no bound and impossible bound: OK")

    task = problem("box/1")
    s = task.space
    c_max = 1.3 * s.distance(task.start, task.goal)
    total = lambda q: s.distance_many(q, task.start) + s.distance_many(q, task.goal)
    ref = []
    for _ in range(12):  # many uniform samples of the joint box, keep the useful ones
        q = rng.uniform(s.low, s.high, (500_000, s.dim))
        ref.append(q[total(q) < c_max])
    ref = np.concatenate(ref)
    for a, b in ((task.start, task.goal), (task.goal, task.start)):  # the roots change places after every swap
        x = np.array([A.sample_informed(s, a, b, c_max, rng, Budget(max_time=5), opts) for _ in range(4000)])
        assert (total(x) < c_max).all(), "box/1: a sample is outside the informed set"
        assert all(s.contains(q) for q in x), "box/1: a sample is outside the joint limits"
        limit = 2.2 * np.sqrt(1 / len(x) + 1 / len(ref))
        gap = ks_2samp(total(x), total(ref)).statistic
        assert gap < limit, f"box/1: the samples are not spread evenly between the centre and the surface ({gap:.3f}, expected < {limit:.3f})"
        for j in range(s.dim):
            gap = ks_2samp(x[:, j], ref[:, j]).statistic
            assert gap < limit, f"box/1: joint {j + 1} has the wrong distribution ({gap:.3f}, expected < {limit:.3f})"
    print(f"  box/1 (7-D): OK, same distribution as {len(ref)} samples found by rejection")


def check_aorrtc(seeds=10, work=3000):
    """Costs must strictly decrease and end close to the team planner's result."""
    from planbench.core.planner import Budget as B
    from planbench.planners import AORRTC

    task, mine, team = problem(), [], []
    rng = np.random.default_rng(0)
    none = A.aorrtc(task.space, task.start, task.goal, rng, Budget(max_work=2), A.Options(), make_simplify(task, rng))
    assert none == [], "no path was found within this tiny budget, so the list must be empty"
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        h = A.aorrtc(task.space, task.start, task.goal, rng, Budget(max_work=work), A.Options(), make_simplify(task, rng))
        assert h, "no solution"
        c = [s.cost for s in h]
        assert all(b < a for a, b in zip(c, c[1:])), "costs do not strictly decrease"
        for s in h:
            assert np.isclose(_check_path(task, s.path), s.cost), "stored cost differs from the path's length"
        mine.append(c[-1])
        team.append(AORRTC(task, seed=seed).solve(B(max_work=work)).best_cost)
    m, t = np.median(mine), np.median(team)
    assert m < 1.01 * t, f"median final cost {m:.3f} is more than 1% above the team planner's {t:.3f}"
    print(f"aorrtc: OK, median final cost {m:.3f} (team planner {t:.3f}), {seeds} seeds, work budget {work}")
