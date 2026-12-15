"""
AORRTC from scratch. Notebook 04 explains it; it is study-local reference code, not a production planner.

Line numbers (L12, L46, ...) refer to Algorithm 1 in the paper (page 4).

Conventions
- A state is a numpy array of shape (dim,). A path is an array of shape (n, dim).
- Geometry comes only from `space` (the team's planbench Space):
    space.sample(rng)                 uniform random state
    space.distance(a, b)              metric between two states
    space.distance_many(states, x)    distances from every row of `states` to x
    space.interpolate(a, b, t)        point at fraction t in [0, 1] from a to b
    space.is_motion_valid(a, b)       is the straight motion a -> b collision free?
    space.contains(x)                 inside the joint limits / map bounds?
  Use only these and the code also runs on SE(2) and the 7-DoF Panda.
- The cost of a path is its length, or the sum of `Options.cost` over its edges if that is given.
    c      exact cost of an edge, from `edge_cost`: stored in the trees and used to compare paths
    c_hat  lower bound of c, always space.distance: used for sampling, cost bounds and filters
  For path length both are the same.
- Randomness comes only from `rng` (numpy Generator).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from planbench.core.planner import BudgetTracker
from planbench.core.space import Space

INF = float("inf")


# ------------------------------------------------------------------ given: bookkeeping
class Tree:
    """Vertices (x, c): a state plus its cost-to-come from the root (L12, L13)."""

    def __init__(self, root: np.ndarray) -> None:
        """
        Args:
            root (np.ndarray): Root state, shape (dim,).
        """
        self._x, self._c, self.parent = np.array([root], float), np.zeros(1), [-1]
        self.n = 1

    def __len__(self) -> int:
        return self.n

    @property
    def root(self) -> np.ndarray:
        """np.ndarray: Root state, shape (dim,)."""
        return self._x[0]

    @property
    def states(self) -> np.ndarray:
        """np.ndarray: All vertex states, shape (n, dim)."""
        return self._x[: self.n]

    @property
    def costs(self) -> np.ndarray:
        """np.ndarray: Cost-to-come of every vertex, shape (n,)."""
        return self._c[: self.n]

    def add(self, x: np.ndarray, parent: int, cost: float) -> int:
        """
        Appends a vertex to the tree.

        Args:
            x (np.ndarray): State of the new vertex, shape (dim,).
            parent (int): Index of its parent vertex.
            cost (float): Its cost-to-come from the root.

        Returns:
            int: Index of the new vertex.
        """
        if self.n == len(self._c):  # double the storage when it is full
            self._x = np.concatenate([self._x, np.empty_like(self._x)])
            self._c = np.concatenate([self._c, np.empty_like(self._c)])
        self._x[self.n], self._c[self.n] = x, cost
        self.parent.append(int(parent))
        self.n += 1
        return self.n - 1

    def path_from_root(self, i: int) -> np.ndarray:
        """
        Follows the parents of a vertex back to the root.

        Args:
            i (int): Index of the vertex.

        Returns:
            np.ndarray: States from the root to vertex i, shape (k, dim).
        """
        chain = []
        while i != -1:
            chain.append(self._x[i])
            i = self.parent[i]
        return np.array(chain[::-1])


@dataclass
class Options:
    """Every ingredient you can switch on and off in Part 6."""

    step: float = 0.5           # steering range
    alpha: float = 1.0          # weight of the cost axis in `nearest`; the paper uses 1
    resample: bool = True       # search for a cheaper parent in `extend` (L27-L32)
    simplify: bool = True       # shortcut each new solution (L2, L5)
    sampler: str = "rejection"  # "rejection" or "direct" informed sampling (L15)
    # Exact cost of the straight motion a -> b, as cost(a, b). None: path length. Must never be less than space.distance.
    cost: Callable[[np.ndarray, np.ndarray], float] | None = None


@dataclass
class Solution:
    """One improvement found by `aorrtc`: how much budget it took, and the path."""

    work: int
    time: float
    cost: float
    path: np.ndarray


@dataclass
class SearchResult:
    """What one `rrt_connect` call returns. `path` is None when the budget ran out."""

    path: np.ndarray | None
    start_tree: Tree
    goal_tree: Tree


def edge_cost(space: Space, opts: Options) -> Callable[[np.ndarray, np.ndarray], float]:
    """The exact cost c(a, b) of a straight motion: `opts.cost`, or the distance if it is None."""
    return space.distance if opts.cost is None else opts.cost


# ------------------------------------------------------------------ Part 1: RRT-Connect
def steer(space: Space, a: np.ndarray, b: np.ndarray, step: float) -> tuple[np.ndarray, bool]:
    """
    Moves from a towards b by at most `step`.

    Args:
        space (Space): The team's planbench Space.
        a (np.ndarray): State to start from, shape (dim,).
        b (np.ndarray): State to move towards, shape (dim,).
        step (float): Largest distance to move. Must be > 0.

    Returns:
        tuple: (x_new, reached_b)
            x_new (np.ndarray): The new state on the segment a-b, shape (dim,).
            reached_b (bool): True if b is within `step` of a, so that x_new is b.
    """
    full_size = space.distance(a, b)
    if full_size <= step:  # return b itself, so that two trees can meet at exactly the same state
        return b, True
    return space.interpolate(a, b, step / full_size), False


def nearest(space: Space, tree: Tree, x: np.ndarray, c: float = INF, alpha: float = 1.0) -> int | None:
    """
    Chooses the best vertex of the tree to connect x to (L44-L47).

    Part 1: c is infinite, plain nearest neighbour.
    Part 2: c is finite, so add the cost constraint and the cost-axis distance.

    Args:
        space (Space): The team's planbench Space.
        tree (Tree): Tree to search. Its vertices are `tree.states` and `tree.costs`.
        x (np.ndarray): State to connect, shape (dim,).
        c (float, optional): Cost bound for reaching x from the root of this tree. Defaults to INF (no bound).
        alpha (float, optional): Weight of the cost axis in the distance, >= 0. Defaults to 1.0.

    Returns:
        int or None: Index of the chosen vertex, or None if no vertex satisfies the bound.
    """
    dist = space.distance_many(tree.states, x)
    if c == INF:  # no bound: plain nearest neighbour
        return np.argmin(dist)

    # L46, constraint: going through the vertex in a straight line must cost less than c.
    allowed = tree.costs + dist < c
    if not allowed.any():
        return None

    # L46, ranking: squared distance in the space plus squared distance on the cost axis.
    score = dist**2 + (alpha * np.abs(tree.costs - c))**2
    return np.argmin(np.where(allowed, score, INF))


def extend(space: Space, tree: Tree, i_near: int, x_new: np.ndarray, rng: np.random.Generator,
           opts: Options) -> int:
    """
    Adds x_new to the tree (L26-L35).

    The motion from i_near to x_new was already validated by the caller.
    Part 1: connect to i_near and store the cost-to-come.
    Part 3: with `opts.resample`, look for a cheaper parent first.

    Args:
        space (Space): The team's planbench Space.
        tree (Tree): Tree to grow. Changed in place: exactly one vertex is added.
        i_near (int): Index of the vertex that x_new can connect to.
        x_new (np.ndarray): State to add, shape (dim,).
        rng (np.random.Generator): Source of the random cost bounds in Part 3.
        opts (Options): Uses `resample`, `alpha` and `cost`.

    Returns:
        int: Index of the new vertex.
    """
    cost = edge_cost(space, opts)
    i_parent = i_near
    c_new = tree.costs[i_parent] + cost(tree.states[i_parent], x_new)  # L29

    if opts.resample:
        g_hat = space.distance(tree.root, x_new)  # no parent can give a lower cost than this
        while c_new - g_hat >= 1e-6:
            # Ask for a parent that reaches x_new below a random cost, cheaper than now (L30, L31).
            c_rand = rng.uniform(g_hat, c_new)
            i_near = nearest(space, tree, x_new, c_rand, opts.alpha)

            # Stop if there is none, it is the same one, or the motion is blocked (L32).
            if i_near is None or i_near == i_parent or not space.is_motion_valid(tree.states[i_near], x_new):
                break

            # `nearest` only compared the lower bound with c_rand. The exact cost can still be higher than now.
            c_try = tree.costs[i_near] + cost(tree.states[i_near], x_new)
            if c_try >= c_new:
                break

            i_parent, c_new = i_near, c_try

    return tree.add(x_new, i_parent, c_new)  # L33, L34: i_parent is the last parent that was valid


def connect(space: Space, tree: Tree, x: np.ndarray, c_left: float, rng: np.random.Generator,
            budget: BudgetTracker, opts: Options) -> int | None:
    """
    Grows the tree step by step until it reaches x (L36-L43).

    Call `budget.tick()` once per step.

    Args:
        space (Space): The team's planbench Space.
        tree (Tree): Tree to grow. Changed in place: new vertices stay even if x is not reached.
        x (np.ndarray): State to reach, shape (dim,).
        c_left (float): Cost this tree may still spend to reach x (c_max - c in L38). INF means no bound.
        rng (np.random.Generator): Passed on to `extend`.
        budget (BudgetTracker): Shared budget. `budget.exhausted()` says when to stop.
        opts (Options): Uses `step`, `alpha`, `resample` and `cost`.

    Returns:
        int or None: Index of the vertex at x, or None if x was not reached (blocked, too expensive,
            or out of budget).
    """
    reached = False
    i_last = None
    while not reached and not budget.exhausted():
        budget.tick()

        # The same vertex twice means that the last step brought the tree no closer to x. This happens when
        # rounding puts the new vertex just above the bound, and it would repeat until the budget ends.
        i_near = nearest(space, tree, x, c_left, opts.alpha)  # L38
        if i_near is None or i_near == i_last:
            return None

        x_new, reached = steer(space, tree.states[i_near], x, opts.step)  # L39
        if not space.is_motion_valid(tree.states[i_near], x_new):  # L40
            return None

        i_new = extend(space, tree, i_near, x_new, rng, opts)  # L41
        i_last = i_near

        # The exact cost of the step can be higher than the lower bound that `nearest` used. Stop if x cannot be
        # reached below the bound any more. With path length this never happens, apart from rounding.
        if opts.cost is not None and tree.costs[i_new] + space.distance(x_new, x) >= c_left:
            return None

    return i_new if reached else None


def sample_unit_ball(dim: int, rng: np.random.Generator) -> np.ndarray:
    """
    Draws a uniform random point inside the unit ball.

    Args:
        dim (int): Number of dimensions.
        rng (np.random.Generator): Source of randomness.

    Returns:
        np.ndarray: The point, shape (dim,), at most 1 away from the origin.
    """
    # The normal distribution looks the same from every side, so this direction is uniform.
    x = rng.standard_normal(dim)
    direction = x / np.linalg.norm(x)

    # The volume within radius r grows with r^dim, so a uniform number needs the dim-th root.
    radius = rng.random() ** (1 / dim)
    return radius * direction


def sample_informed(space: Space, x_a: np.ndarray, x_b: np.ndarray, c_max: float, rng: np.random.Generator,
                    budget: BudgetTracker, opts: Options) -> np.ndarray | None:
    """
    Draws a random state that could still be on a path cheaper than c_max (L15).

    Part 1: c_max is infinite, plain uniform sampling.
    Part 4: rejection sampling. Part 6: "direct" sampling of the ellipsoid with foci x_a and x_b. The direct
    version assumes that `space.distance` is the Euclidean distance.

    Args:
        space (Space): The team's planbench Space.
        x_a (np.ndarray): Root of one tree, shape (dim,).
        x_b (np.ndarray): Root of the other tree, shape (dim,).
        c_max (float): Cost to beat. INF means no bound.
        rng (np.random.Generator): Source of randomness.
        budget (BudgetTracker): Shared budget. Stop searching when `budget.exhausted()`.
        opts (Options): Uses `sampler`.

    Returns:
        np.ndarray or None: The sampled state, shape (dim,), or None if the budget ran out first
            or no state can be useful.
    """
    if opts.sampler == "direct" and c_max < INF:  # without a bound, every state is useful: sample uniformly below
        d = space.distance(x_a, x_b)
        if c_max <= d:  # nothing is shorter than the straight line
            return None

        # Semi-axes of the ellipsoid: long along x_a -> x_b, equal and short in all other directions.
        semi_axes = np.full(space.dim, np.sqrt(c_max**2 - d**2) / 2)
        semi_axes[0] = c_max / 2

        # Rotation: QR makes the columns perpendicular, and the first one stays along x_a -> x_b.
        # Its sign may flip, which does not matter because the ellipsoid is symmetric.
        M = np.eye(space.dim)
        M[:, 0] = (x_b - x_a) / d
        Q, _ = np.linalg.qr(M)
        centre = (x_a + x_b) / 2

        while not budget.exhausted():
            x = centre + Q @ (semi_axes * sample_unit_ball(space.dim, rng))  # stretch, rotate, move
            if space.contains(x):  # the ellipsoid can stick out of the joint limits
                return x
            budget.tick()
        return None

    while not budget.exhausted():
        x = space.sample(rng)
        # Useful only if the straight lines root -> x -> other root are cheaper than c_max.
        # Without a bound (INF) the first sample is always accepted.
        if space.distance(x_a, x) + space.distance(x_b, x) < c_max:
            return x
        budget.tick()  # a rejected sample also uses up budget
    return None


def rrt_connect(space: Space, start: np.ndarray, goal: np.ndarray, c_max: float, rng: np.random.Generator,
                budget: BudgetTracker, opts: Options) -> SearchResult:
    """
    Runs one bidirectional search for a path cheaper than c_max (L11-L25).

    Call `budget.tick()` once per sample and stop when `budget.exhausted()`.

    Args:
        space (Space): The team's planbench Space.
        start (np.ndarray): Start state, shape (dim,).
        goal (np.ndarray): Goal state, shape (dim,).
        c_max (float): Cost to beat. INF accepts any path.
        rng (np.random.Generator): Source of randomness.
        budget (BudgetTracker): Shared budget, also used by `connect` and `sample_informed`.
        opts (Options): Passed on to the functions above.

    Returns:
        SearchResult: The path from start to goal, shape (n, dim), or None if the budget ran out, and the
            two trees. `start_tree` is always the one rooted at start, even after the trees were swapped.
    """
    start_tree, goal_tree = Tree(start), Tree(goal)
    T_a, T_b = start_tree, goal_tree  # T_a grows towards the sample, T_b then tries to connect to it

    while not budget.exhausted():
        budget.tick()

        # A useful state (L15).
        x_rand = sample_informed(space, T_a.root, T_b.root, c_max, rng, budget, opts)
        if x_rand is None:
            break

        # A random cost for reaching it (L16): at least the straight line from the root of T_a, and at most
        # what still leaves enough for the straight line to the root of T_b. Both are lower bounds, so they use
        # the distance: the exact cost of the straight line can be higher than that of a detour.
        if c_max == INF:
            c_rand = INF
        else:
            g_hat = space.distance(T_a.root, x_rand)
            h_hat = space.distance(T_b.root, x_rand)
            c_rand = rng.uniform(g_hat, c_max - h_hat)

        # One step of T_a towards the sample (L17-L20).
        i_near = nearest(space, T_a, x_rand, c_rand, opts.alpha)
        if i_near is not None:
            x_new, _ = steer(space, T_a.states[i_near], x_rand, opts.step)
            if space.is_motion_valid(T_a.states[i_near], x_new):
                i_a = extend(space, T_a, i_near, x_new, rng, opts)

                # T_b tries to reach the new vertex with the cost that is left (L21).
                i_b = connect(space, T_b, x_new, c_max - T_a.costs[i_a], rng, budget, opts)
                if i_b is not None:
                    # Join the two halves (L22). Both contain x_new, so the second half skips it.
                    i_start, i_goal = (i_a, i_b) if T_a is start_tree else (i_b, i_a)
                    from_start = start_tree.path_from_root(i_start)
                    to_goal = goal_tree.path_from_root(i_goal)[::-1]
                    return SearchResult(np.concatenate([from_start, to_goal[1:]]), start_tree, goal_tree)

        T_a, T_b = T_b, T_a  # L23

    return SearchResult(None, start_tree, goal_tree)  # L25


# ------------------------------------------------------------------ Part 4: the outer loop
def aorrtc(space: Space, start: np.ndarray, goal: np.ndarray, rng: np.random.Generator, budget: BudgetTracker,
           opts: Options, simplify: Callable[[np.ndarray], np.ndarray]) -> list[Solution]:
    """
    Searches again and again below the best cost so far (L1-L10).

    Args:
        space (Space): The team's planbench Space.
        start (np.ndarray): Start state, shape (dim,).
        goal (np.ndarray): Goal state, shape (dim,).
        rng (np.random.Generator): Source of randomness.
        budget (BudgetTracker): Shared by all searches. `budget.work` and `budget.elapsed()` give the work
            and the seconds used so far.
        opts (Options): Uses `simplify` and `cost` here; the rest is passed on.
        simplify (callable): Given. `simplify(path)` returns a shorter valid path, shape (m, dim).
            Use it if `opts.simplify`.

    Returns:
        list: One Solution per improvement, with strictly decreasing costs. Empty if no path was found.
    """
    cost = edge_cost(space, opts)
    solutions = []
    c_min = INF  # no path yet, so the first search accepts any path

    while not budget.exhausted():
        # Search for a path cheaper than the best one so far (L2, L5).
        path = rrt_connect(space, start, goal, c_min, rng, budget, opts).path
        if path is None:  # the budget ran out
            break

        # Shorten it first, so that the next search has to beat the shortened path.
        if opts.simplify:
            path = simplify(path)
        c_path = sum(cost(a, b) for a, b in zip(path[:-1], path[1:]))

        # Keep every improvement with the budget used so far (L6-L8).
        if c_path < c_min:
            c_min = c_path
            solutions.append(Solution(work=budget.work, time=budget.elapsed(), cost=c_path, path=path))

    return solutions
