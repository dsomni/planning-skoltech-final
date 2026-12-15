"""AORRTC: almost-surely asymptotically optimal RRT-Connect.

This is a Python port of Algorithm 1 of Wilson et al. (RA-L 2025) plus the
implementation details that matter for parity with the OMPL version: a
cost-augmented nearest-neighbour metric, sampled cost budgets, resampling of
cheaper parents, and randomized shortcutting of each new solution.

It also implements the exact-cost patch from the terrain-cost proposal: the
stored cost-to-come is ``G(parent) + c(parent, x_new)`` (the *true* edge cost),
never ``c_hat``, and an edge is accepted only if that exact cost is below the
active budget. ``c_hat`` is used only as an admissible filter.

The experimental variants are explicit classes: ``AORRTCR`` follows the
published pseudocode and stores ``c_hat``; ``AORRTCRS`` additionally replaces
the edge estimator with the exact objective; ``AORRTCStar`` is the patched
planner that stores exact costs and keeps the cheap admissible filter.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.path import as_path, simplify_path
from planbench.core.planner import Capabilities, Planner
from planbench.core.space import State
from planbench.core.tree import Tree
from planbench.planners.common import join_paths, sample_valid, steer

INF = float("inf")
TRAPPED = "trapped"
ADVANCED = "advanced"
REACHED = "reached"


@dataclass(frozen=True)
class AORRTCParams:
    """Parameters shared by the AORRTC variants.

    The named variants fix ``cost_mode`` and ``estimate_mode``; the remaining
    fields are the search parameters from the original constructor.
    """

    range: float = 0.5
    simplify: bool = True
    simplify_iters: int = 150
    bound_policy: Any = "strict"
    metric_p: float = 2.0
    metric_alpha: float = 1.0
    cost_mode: str = "exact"
    estimate_mode: str = "bound"
    # Informed sampling: "rejection" keeps the original dev behaviour;
    # "direct" draws inside the start-goal ellipsoid (for Euclidean path length).
    sampler: str = "rejection"
    # Cheaper-parent resampling (lines 27-32). Both switches default to True so
    # the default AORRTC algorithm is identical to the pre-parameter version.
    resample: bool = True
    resample_in_connect: bool = True

    def __post_init__(self) -> None:
        if self.cost_mode not in {"exact", "estimate"}:
            raise ValueError("cost_mode must be 'exact' or 'estimate'")
        if self.estimate_mode not in {"bound", "exact"}:
            raise ValueError("estimate_mode must be 'bound' or 'exact'")
        if self.sampler not in {"rejection", "direct"}:
            raise ValueError("sampler must be 'rejection' or 'direct'")


def _resolve_aorttc_params(params: AORRTCParams | None, overrides: dict[str, Any]) -> AORRTCParams:
    """Merge a parameter object with legacy keyword overrides."""
    base = params if params is not None else AORRTCParams()
    if not overrides:
        return base
    return replace(base, **overrides)


@dataclass
class StrictBound:
    """Baseline: the next search is bounded by the incumbent cost."""

    def __call__(self, incumbent: float, no_improvement: int) -> float:
        return incumbent


@dataclass
class FixedRelaxation:
    """Search with ``B = (1 + epsilon) * incumbent``; accept only improvements."""

    epsilon: float = 0.1

    def __call__(self, incumbent: float, no_improvement: int) -> float:
        return (1.0 + self.epsilon) * incumbent


@dataclass
class StagnationRelaxation:
    """Relax after ``patience`` searches without improvement, then reset."""

    factor: float = 1.10
    patience: int = 2

    def __call__(self, incumbent: float, no_improvement: int) -> float:
        return self.factor * incumbent if no_improvement >= self.patience else incumbent


def make_bound_policy(spec: str | Any) -> Any:
    """Resolve a string/object bound policy."""
    if not isinstance(spec, str):
        return spec
    if spec == "strict":
        return StrictBound()
    if spec == "stagnation":
        return StagnationRelaxation()
    raise ValueError(f"unknown bound policy {spec!r}")


def sample_unit_ball(dim: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Draw a uniform point inside the unit ball in ``dim`` dimensions."""
    # The normal distribution is isotropic, so normalising gives a uniform direction.
    direction = rng.standard_normal(dim)
    direction /= np.linalg.norm(direction)
    # The volume of a ball grows with r**dim, so the radius needs the dim-th root.
    radius = rng.random() ** (1.0 / dim)
    return radius * direction


def sample_informed(
    space: Any,
    x_a: State,
    x_b: State,
    c_max: float,
    rng: np.random.Generator,
    budget: Any = None,
    *,
    sampler: str = "rejection",
    heuristic: Any = None,
) -> State | None:
    """Draw a state that can still lie on a path cheaper than ``c_max``.

    ``rejection`` checks the straight-line lower bound from both roots, while
    ``direct`` draws inside the start-goal ellipsoid. Direct sampling assumes a
    Euclidean space metric, as in the original study. ``budget`` is optional so
    that the helper can also be used for sampling diagnostics.
    """
    h = heuristic if heuristic is not None else (lambda a, b: space.distance(a, b))

    if sampler == "direct" and c_max < INF:
        d = space.distance(x_a, x_b)
        if c_max <= d:  # no state is cheaper than the straight line between the roots
            return None
        semi_axes = np.full(space.dim, np.sqrt(c_max**2 - d**2) / 2.0)
        semi_axes[0] = c_max / 2.0
        rotation = np.eye(space.dim)
        rotation[:, 0] = (x_b - x_a) / d
        rotation, _ = np.linalg.qr(rotation)
        centre = (x_a + x_b) / 2.0
        while budget is None or not budget.exhausted():
            candidate = centre + rotation @ (semi_axes * sample_unit_ball(space.dim, rng))
            if space.contains(candidate):
                return candidate
            if budget is not None:
                budget.tick()
        return None

    while budget is None or not budget.exhausted():
        candidate = sample_valid(space, rng)
        if candidate is not None and (
            c_max == INF or h(x_a, candidate) + h(x_b, candidate) < c_max
        ):
            return candidate
        if budget is not None:
            budget.tick()
    return None


class AORRTC(Planner):
    """Anytime cost-bounded bidirectional search."""

    name = "aorttc"
    capabilities = Capabilities(
        anytime=True, optimal=True, bidirectional=True, uses_cost_bound=True
    )

    def __init__(
        self,
        task: Any,
        seed: int = 0,
        *,
        params: AORRTCParams | None = None,
        **overrides: Any,
    ) -> None:
        config = _resolve_aorttc_params(params, overrides)
        super().__init__(
            task,
            seed=seed,
            range=config.range,
            simplify=config.simplify,
            simplify_iters=config.simplify_iters,
            bound_policy=(
                config.bound_policy if isinstance(config.bound_policy, str) else "custom"
            ),
            metric_p=config.metric_p,
            metric_alpha=config.metric_alpha,
            cost_mode=config.cost_mode,
            estimate_mode=config.estimate_mode,
            sampler=config.sampler,
            resample=config.resample,
            resample_in_connect=config.resample_in_connect,
        )
        self.params = config
        self.range = float(config.range)
        self.simplify = bool(config.simplify)
        self.simplify_iters = int(config.simplify_iters)
        self.sampler = config.sampler
        self.resample = bool(config.resample)
        self.resample_in_connect = bool(config.resample_in_connect)
        self.bound_policy = make_bound_policy(config.bound_policy)
        from planbench.core.metric import NeighborMetric

        self.metric = NeighborMetric(p=config.metric_p, alpha=config.metric_alpha)
        # "exact" is the terrain-proposal patch: G = G(parent) + c. "estimate"
        # reproduces the published pseudocode, which adds c_hat at line 29.
        self.cost_mode = config.cost_mode
        # "bound" uses c_hat as the admissible edge estimator. "exact" passes
        # c through the estimator interface, which is the AORRTC-rs control:
        # the accounting is correct but every filter call performs an integral.
        self.estimate_mode = config.estimate_mode
        self._nodes_start = 0
        self._nodes_goal = 0

    # ------------------------------------------------------------------ search
    def _step_cost(self, a: State, b: State) -> float:
        """Stored cost of one edge.

        ``exact`` is the patch from the terrain proposal; ``estimate`` is the
        published pseudocode's ``c_hat`` (which can underestimate the true cost
        and makes the stored cost-to-come optimistic).
        """
        if self.cost_mode == "estimate":
            return self._estimate(a, b)
        return self._edge_cost(a, b)

    def _estimate(self, a: State, b: State) -> float:
        """Evaluate the edge estimator and route it through the cost model.

        With ``estimate_mode="exact"`` the true edge cost is deliberately
        invoked through the estimator path. The objective's exact-cost counter
        records each of those integral calls; the cheap-bound counter only sees
        calls to the actual cheap lower-bound function.
        """
        if self.estimate_mode == "exact":
            return self._edge_cost(a, b)
        return self._edge_bound(a, b)

    def _estimate_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        """Vectorised edge-estimator evaluation used by the budget filters."""
        if self.estimate_mode == "exact":
            # Exact-as-estimate control: every candidate edge is integrated.
            return np.array([self._edge_cost(s, q) for s in states], dtype=float)
        return self.task.objective.edge_cost_bound_many(states, q)

    def _extend_bounded(
        self,
        tree: Tree,
        target: State,
        *,
        c_sample: float,
        cmax: float,
        root: State,
        other_root: State,
        cost_bounded: bool,
        budget_cap: float | None = None,
        connect_mode: bool = False,
    ) -> tuple[str, int, float]:
        """One bounded extension; returns status, node index, and exact g."""
        self._tick()
        space = self.task.space
        distances = space.distance_many(tree.states, target)

        if cost_bounded:
            # Screen candidates with the admissible bound before steering; this
            # is line 46 of Algorithm 1.
            cost_bound = self._estimate_many(tree.states, target)
            parent = tree.nearest_augmented(target, c_sample, self.metric, cost_bound)
            if parent is None:
                return TRAPPED, -1, INF
        else:
            parent = int(np.argmin(distances))

        new_state, reached = steer(space, tree.state(parent), target, self.range)
        if not self._motion_valid(tree.state(parent), new_state):
            return TRAPPED, -1, INF

        if budget_cap is None:
            # Remaining global budget: the new vertex must still be able to
            # close the gap to the opposite root. The objective supplies an
            # admissible lower bound on that remaining cost.
            budget_cap = (
                INF
                if not cost_bounded
                else cmax - self.task.objective.heuristic(other_root, new_state)
            )
        budget = budget_cap
        if reached and cost_bounded:
            budget = min(budget, c_sample)
        if budget <= 0.0:
            return TRAPPED, -1, INF
        if cost_bounded and not np.isfinite(budget):
            return TRAPPED, -1, INF

        g_new = tree.cost(parent) + self._step_cost(tree.state(parent), new_state)
        if g_new >= budget:
            return TRAPPED, -1, INF
        # A connecting vertex is only useful if it can still reach the
        # active-tree vertex within the remaining budget. Without this check the
        # tree can keep re-extending from the same parent and never make the new
        # vertex admissible, an infinite loop.
        if connect_mode and cost_bounded and g_new + self._estimate(new_state, target) >= budget:
            return TRAPPED, -1, INF

        if cost_bounded and self.resample and (self.resample_in_connect or not connect_mode):
            # After a vertex is added, resample a tighter cost budget and look
            # for a cheaper parent at the same endpoint (lines 27-32).
            g_hat = self.task.objective.heuristic(root, new_state)
            edge_bounds = self._estimate_many(tree.states, new_state)
            while g_hat < g_new - 1e-12:
                b = self.rng.uniform(g_hat, g_new)
                candidate = tree.nearest_augmented(new_state, b, self.metric, edge_bounds)
                if candidate is None or candidate == parent:
                    break
                # A cheaper parent is only acceptable if its motion to the new
                # vertex is valid; otherwise the rewired edge could cross an
                # obstacle even though the original parent edge did not.
                if not self._motion_valid(tree.state(candidate), new_state):
                    break
                trial = tree.cost(candidate) + self._step_cost(tree.state(candidate), new_state)
                if trial >= b:
                    break
                parent, g_new = candidate, trial

        index = tree.add(new_state, parent, g_new)
        return (REACHED if reached else ADVANCED), index, g_new

    def _connect_bounded(
        self,
        tree: Tree,
        target: State,
        *,
        remaining: float,
        cmax: float,
        root: State,
        cost_bounded: bool,
    ) -> tuple[str, int, float]:
        """Greedily extend the opposite tree with the remaining global budget."""
        status, index, cost = ADVANCED, -1, 0.0
        while status == ADVANCED:
            if self._exhausted():
                return TRAPPED, index, cost
            status, index, cost = self._extend_bounded(
                tree,
                target,
                c_sample=remaining,
                cmax=cmax,
                root=root,
                other_root=target,
                cost_bounded=cost_bounded,
                budget_cap=remaining,
                connect_mode=True,
            )
            if status == TRAPPED:
                return TRAPPED, index, cost
        return status, index, cost

    def _sample(
        self, root: State, other_root: State, cmax: float, cost_bounded: bool
    ) -> tuple[State, float] | None:
        """Valid sample plus its sampled cost budget (inf when unbounded)."""
        space = self.task.space
        if self.sampler == "direct" and cost_bounded and cmax < INF:
            while not self._exhausted():
                q = sample_informed(
                    space,
                    root,
                    other_root,
                    cmax,
                    self.rng,
                    self.tracker,
                    sampler="direct",
                    heuristic=self.task.objective.heuristic,
                )
                if q is None:
                    return None
                g_hat = self.task.objective.heuristic(root, q)
                h_hat = self.task.objective.heuristic(other_root, q)
                slack = cmax - g_hat - h_hat
                if slack <= 0.0:
                    continue
                c_sample = g_hat + self.rng.uniform(0.0, slack)
                return q, c_sample
            return None
        for _ in range(1000):
            if self._exhausted():
                return None
            q = sample_valid(space, self.rng)
            if q is None:
                continue
            if not cost_bounded:
                return q, INF
            g_hat = self.task.objective.heuristic(root, q)
            h_hat = self.task.objective.heuristic(other_root, q)
            slack = cmax - g_hat - h_hat
            if slack <= 0.0:
                continue
            # Sample a cost coordinate uniformly in the feasible interval
            # (g_hat, cmax - h_hat); this is line 16 of Algorithm 1.
            c_sample = g_hat + self.rng.uniform(0.0, slack)
            return q, c_sample
        return None

    def _bidirectional_search(self, cmax: float, cost_bounded: bool) -> NDArray[np.float64] | None:
        """One RRT-Connect search, optionally constrained by ``cmax``."""
        space = self.task.space
        start_tree = Tree(space, self.task.start)
        goal_tree = Tree(space, self.task.goal)
        tree_a, tree_b = start_tree, goal_tree
        a_is_start = True

        while not self._exhausted():
            if a_is_start:
                root_a, other_root_a = self.task.start, self.task.goal
                root_b = self.task.goal
            else:
                root_a, other_root_a = self.task.goal, self.task.start
                root_b = self.task.start

            sampled = self._sample(root_a, other_root_a, cmax, cost_bounded)
            if sampled is None:
                break
            target, c_sample = sampled

            status, index_a, g_new = self._extend_bounded(
                tree_a,
                target,
                c_sample=c_sample,
                cmax=cmax,
                root=root_a,
                other_root=other_root_a,
                cost_bounded=cost_bounded,
            )
            if status != TRAPPED:
                remaining = cmax - g_new
                if remaining > 0.0:
                    status_b, index_b, _ = self._connect_bounded(
                        tree_b,
                        tree_a.state(index_a),
                        remaining=remaining,
                        cmax=cmax,
                        root=root_b,
                        cost_bounded=cost_bounded,
                    )
                    if status_b == REACHED:
                        path = join_paths(
                            tree_a.path_to_root(index_a),
                            tree_b.path_to_root(index_b),
                            a_is_start,
                        )
                        if self.task.objective.path_cost(path) < cmax + 1e-9:
                            self._nodes_start = len(start_tree) if a_is_start else len(goal_tree)
                            self._nodes_goal = len(goal_tree) if a_is_start else len(start_tree)
                            return path
            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start

        self._nodes_start = len(start_tree)
        self._nodes_goal = len(goal_tree)
        return None

    # ------------------------------------------------------------------ anytime
    def _solve(self) -> str:
        best_cost = INF
        no_improvement = 0

        while not self._exhausted():
            if best_cost == INF:
                path = self._bidirectional_search(INF, cost_bounded=False)
            else:
                search_bound = self.bound_policy(best_cost, no_improvement)
                path = self._bidirectional_search(search_bound, cost_bounded=True)
            if path is None:
                if not self._exhausted():
                    no_improvement += 1
                continue

            simplified = path
            if self.simplify:
                simplified = simplify_path(
                    self.task.space,
                    self.task.objective,
                    as_path(path),
                    self.rng,
                    max_iters=self.simplify_iters,
                    budget=self.tracker,
                )

            improved = False
            # A relaxed search may return a path worse than the incumbent; only
            # a simplification that beats the incumbent is accepted. This keeps
            # the incumbent cost monotonically non-increasing.
            for candidate in (path, simplified):
                cost = self.task.objective.path_cost(candidate)
                if cost < best_cost - 1e-12:
                    best_cost = cost
                    self._emit(candidate)
                    improved = True
            no_improvement = 0 if improved else no_improvement + 1

        return "timeout"


class AORRTCR(AORRTC):
    """AORRTC-r: Algorithm 1 as published, with ``c_hat`` stored at line 29.

    The true objective ``c`` is used to score complete paths, while the search
    stores the admissible estimate ``c_hat``. On a path-length objective
    ``c == c_hat``; for terrain this optimistic accounting is the gap described
    in ``materials/AORRTC_Terrain_Cost_Proposal.pdf``.
    """

    name = "aorttc-r"

    def __init__(
        self,
        task: Any,
        seed: int = 0,
        *,
        params: AORRTCParams | None = None,
        **overrides: Any,
    ) -> None:
        overrides.pop("cost_mode", None)
        overrides.pop("estimate_mode", None)
        config = _resolve_aorttc_params(params, overrides)
        super().__init__(
            task,
            seed=seed,
            params=replace(config, cost_mode="estimate", estimate_mode="bound"),
        )


class AORRTCRS(AORRTC):
    """AORRTC-rs: AORRTC-r with the edge estimator replaced by the exact cost.

    Both the stored edge cost and the edge estimator use ``c``. Correct
    accounting is restored, but every estimator invocation is now an integral.
    The root-to-root admissible heuristics ``g_hat`` and ``h_hat`` remain
    configuration-space lower bounds, as in the terrain proposal.
    """

    name = "aorttc-rs"

    def __init__(
        self,
        task: Any,
        seed: int = 0,
        *,
        params: AORRTCParams | None = None,
        **overrides: Any,
    ) -> None:
        overrides.pop("cost_mode", None)
        overrides.pop("estimate_mode", None)
        config = _resolve_aorttc_params(params, overrides)
        super().__init__(
            task,
            seed=seed,
            params=replace(config, cost_mode="exact", estimate_mode="exact"),
        )


class AORRTCStar(AORRTC):
    """AORRTC*: the terrain-cost patch from the proposal.

    The stored cost-to-come is exact, ``G(parent) + c``, and the cheap
    admissible ``c_hat`` is used only to filter candidates. This closes the
    accounting gap while keeping most edge tests cheap.
    """

    name = "aorttc-*"

    def __init__(
        self,
        task: Any,
        seed: int = 0,
        *,
        params: AORRTCParams | None = None,
        **overrides: Any,
    ) -> None:
        overrides.pop("cost_mode", None)
        overrides.pop("estimate_mode", None)
        config = _resolve_aorttc_params(params, overrides)
        super().__init__(
            task,
            seed=seed,
            params=replace(config, cost_mode="exact", estimate_mode="bound"),
        )


class AORRTCVanilla(AORRTCR):
    """Backward-compatible name for the published-pseudocode baseline."""

    name = "aorttc-vanilla"


class AORRTCTerrain(AORRTCStar):
    """Backward-compatible name for the terrain-cost patch."""

    name = "aorttc-terrain"
