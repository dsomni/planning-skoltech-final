"""AORRTC: almost-surely asymptotically optimal RRT-Connect.

This is a Python port of Algorithm 1 of Wilson et al. (RA-L 2025) plus the
implementation details that matter for parity with the OMPL version: a
cost-augmented nearest-neighbour metric, sampled cost budgets, resampling of
cheaper parents, and randomized shortcutting of each new solution.

It also implements the exact-cost patch from the terrain-cost proposal: the
stored cost-to-come is ``G(parent) + c(parent, x_new)`` (the *true* edge cost),
never ``c_hat``, and an edge is accepted only if that exact cost is below the
active budget. ``c_hat`` is used only as an admissible filter.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.path import as_path, simplify_path
from planbench.core.planner import Capabilities, Planner, RunResult
from planbench.core.space import State
from planbench.core.tree import Tree
from planbench.core.validate import validate_path
from planbench.planners.common import join_paths, sample_valid, steer

INF = float("inf")
TRAPPED = "trapped"
ADVANCED = "advanced"
REACHED = "reached"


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
        # A pulse lasts one batch. Even after an unsuccessful pulse the next
        # batch is strict, and a fresh improvement clears the counter.
        pulse = no_improvement % (self.patience + 1) == self.patience
        return self.factor * incumbent if pulse else incumbent


@dataclass
class AdaptiveRelaxation:
    """Increase slack with consecutive stalls, taper it near the deadline."""

    epsilon: float = 0.2
    saturation: int = 5

    def __call__(self, incumbent: float, no_improvement: int, spent: float) -> float:
        # Both factors are in [0, 1], so the extra search allowance cannot
        # exceed epsilon times the incumbent. Acceptance is always strict.
        stall_fraction = min(1.0, no_improvement / self.saturation)
        remaining = max(0.0, 1.0 - spent)
        return incumbent * (1.0 + self.epsilon * stall_fraction * remaining)


def make_bound_policy(
    spec: str | Any, *, epsilon: float | None = None, patience: int = 2, saturation: int = 5
) -> Any:
    """Resolve a string/object bound policy."""
    if not isinstance(spec, str):
        if not callable(spec):
            raise ValueError("bound_policy must be a policy name or callable")
        return spec
    if spec == "strict":
        return StrictBound()
    if spec == "fixed":
        return FixedRelaxation(0.1 if epsilon is None else epsilon)
    if spec == "stagnation":
        return StagnationRelaxation(1.0 + (0.1 if epsilon is None else epsilon), patience)
    if spec == "adaptive":
        return AdaptiveRelaxation(0.2 if epsilon is None else epsilon, saturation)
    raise ValueError(f"unknown bound policy {spec!r}")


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
        range: float = 0.5,
        simplify: bool = True,
        simplify_iters: int = 150,
        bound_policy: str | Any = "strict",
        batch_size: int | None = None,
        epsilon: float | None = None,
        patience: int = 2,
        saturation: int = 5,
        metric_p: float = 2.0,
        metric_alpha: float = 1.0,
        cost_mode: str = "exact",
    ) -> None:
        if cost_mode not in {"exact", "estimate"}:
            raise ValueError("cost_mode must be 'exact' or 'estimate'")
        for label, value in (
            ("batch_size", batch_size),
            ("patience", patience),
            ("saturation", saturation),
        ):
            if label == "batch_size" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{label} must be a positive integer")
        if epsilon is not None and (not np.isfinite(epsilon) or epsilon < 0):
            raise ValueError("epsilon must be finite and nonnegative")
        super().__init__(
            task,
            seed=seed,
            range=range,
            simplify=simplify,
            simplify_iters=simplify_iters,
            bound_policy=bound_policy if isinstance(bound_policy, str) else "custom",
            batch_size=batch_size,
            epsilon=epsilon,
            patience=patience,
            saturation=saturation,
            metric_p=metric_p,
            metric_alpha=metric_alpha,
            cost_mode=cost_mode,
        )
        self.range = float(range)
        self.simplify = bool(simplify)
        self.simplify_iters = int(simplify_iters)
        self.bound_policy = make_bound_policy(
            bound_policy, epsilon=epsilon, patience=patience, saturation=saturation
        )
        self.batch_size = batch_size
        self._batch_end: int | None = None
        self._batches = 0
        self._activations = 0
        self._relaxed_candidates = 0
        self._relaxed_improvements = 0
        self._shortcut_time = 0.0
        from planbench.core.metric import NeighborMetric

        self.metric = NeighborMetric(p=metric_p, alpha=metric_alpha)
        # "exact" is the terrain-proposal patch: G = G(parent) + c. "estimate"
        # reproduces the published pseudocode, which adds c_hat at line 29.
        self.cost_mode = cost_mode
        self._nodes_start = 0
        self._nodes_goal = 0

    # ------------------------------------------------------------------ search
    def _search_exhausted(self) -> bool:
        """Check local allowance as well as the entire run, including CONNECT."""
        assert self.tracker is not None
        return self._exhausted() or (
            self._batch_end is not None and self.tracker.work >= self._batch_end
        )

    def _next_bound(self, best_cost: float, stalled: int) -> float:
        """Evaluate the policy once at the start of each refinement batch."""
        assert self.tracker is not None
        if isinstance(self.bound_policy, AdaptiveRelaxation):
            budget = self.tracker.budget
            # With two limits, the first to run out determines the deadline.
            work = self.tracker.work / budget.max_work if budget.max_work else 0.0
            elapsed = self.tracker.elapsed() / budget.max_time if budget.max_time else 0.0
            return self.bound_policy(best_cost, stalled, max(work, elapsed))
        return self.bound_policy(best_cost, stalled)

    def _step_cost(self, a: State, b: State) -> float:
        """Stored cost of one edge.

        ``exact`` is the patch from the terrain proposal; ``estimate`` is the
        published pseudocode's ``c_hat`` (which can underestimate the true cost
        and makes the stored cost-to-come optimistic).
        """
        if self.cost_mode == "estimate":
            return self._edge_bound(a, b)
        return self._edge_cost(a, b)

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
            cost_bound = self.task.objective.edge_cost_bound_many(tree.states, target)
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
            # close the gap to the opposite root.
            budget_cap = INF if not cost_bounded else cmax - space.distance(other_root, new_state)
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
        if (
            connect_mode
            and cost_bounded
            and g_new + self.task.objective.edge_cost_bound(new_state, target) >= budget
        ):
            return TRAPPED, -1, INF

        if cost_bounded:
            # After a vertex is added, resample a tighter cost budget and look
            # for a cheaper parent at the same endpoint (lines 27-32).
            g_hat = space.distance(root, new_state)
            edge_bounds = self.task.objective.edge_cost_bound_many(tree.states, new_state)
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
            if self._search_exhausted():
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
        for _ in range(1000):
            if self._search_exhausted():
                return None
            q = sample_valid(space, self.rng)
            if q is None:
                continue
            if not cost_bounded:
                return q, INF
            g_hat = space.distance(root, q)
            h_hat = space.distance(other_root, q)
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

        while not self._search_exhausted():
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
    def _accept(self, path: NDArray[np.float64], cost: float, best_cost: float) -> float:
        """Only complete, independently validated improvements become events."""
        if cost >= best_cost - 1e-12:
            return best_cost
        check = validate_path(
            self.task.space, self.task.objective, path, start=self.task.start, goal=self.task.goal
        )
        # A shortcut interrupted by the deadline may return a path prefix.
        if check.valid and check.cost < best_cost - 1e-12:
            self._emit(path, verified_cost=check.cost)
        return self.events[-1].cost if self.events else best_cost

    def _process_candidate(
        self, path: NDArray[np.float64], best_cost: float, relaxed: bool
    ) -> float:
        """Measure whether a path excluded by the strict bound leads to a win."""
        raw_cost = self.task.objective.path_cost(path)
        over_bound = relaxed and raw_cost > best_cost + 1e-9
        self._relaxed_candidates += int(over_bound)
        previous = best_cost
        best_cost = self._accept(path, raw_cost, best_cost)
        if self.simplify and not self._exhausted():
            started = time.perf_counter()
            simplified = simplify_path(
                self.task.space,
                self.task.objective,
                as_path(path),
                self.rng,
                max_iters=self.simplify_iters,
                budget=self.tracker,
            )
            self._shortcut_time += time.perf_counter() - started
            best_cost = self._accept(
                simplified, self.task.objective.path_cost(simplified), best_cost
            )
        self._relaxed_improvements += int(over_bound and best_cost < previous)
        return best_cost

    def _solve(self) -> str:
        assert self.tracker is not None
        best_cost = INF
        no_improvement = 0
        # Every supported objective dominates direct configuration distance.
        lower_bound = self.task.space.distance(self.task.start, self.task.goal)

        while not self._exhausted():
            if best_cost <= lower_bound + 1e-12:
                return "lower_bound"
            bounded = best_cost < INF
            previous = best_cost
            search_bound = self._next_bound(best_cost, no_improvement) if bounded else INF
            relaxed = search_bound > best_cost
            self._batches += int(bounded)
            self._activations += int(relaxed)
            # First solution uses the original unbounded search. Subsequent
            # batches restart both trees under the same rules for all policies.
            self._batch_end = (
                self.tracker.work + self.batch_size if bounded and self.batch_size else None
            )
            while not self._search_exhausted():
                start_work = self.tracker.work
                path = self._bidirectional_search(search_bound, cost_bounded=bounded)
                if path is None:
                    # Sampling itself does not consume extension work. A wholly
                    # unsuccessful sample loop must not spin on work-only runs.
                    if self.tracker.work == start_work and not self._exhausted():
                        return "sampling_stalled"
                    if self._batch_end is None:
                        break
                    continue
                best_cost = self._process_candidate(path, best_cost, relaxed)
                # An improvement immediately tightens the next bound. Failed
                # candidates consume the remaining batch before a new pulse.
                if best_cost < previous or self._batch_end is None:
                    break
            no_improvement = 0 if best_cost < previous else no_improvement + 1

        return "timeout"

    def _finalize(self, status: str) -> RunResult:
        """Attach diagnostic counts to the shared run record."""
        result = super()._finalize(status)
        result.stats.batches = self._batches
        result.stats.relaxation_activations = self._activations
        result.stats.relaxed_candidates = self._relaxed_candidates
        result.stats.relaxed_improvements = self._relaxed_improvements
        result.stats.shortcut_time = self._shortcut_time
        return result


class AORRTCVanilla(AORRTC):
    """Algorithm 1 as published: stored costs use ``c_hat`` (line 29).

    Kept as an explicit baseline for the terrain-cost comparison. On a
    path-length objective ``c == c_hat``, so this is identical to the exact
    planner; the difference only appears for a non-Euclidean objective.
    """

    name = "aorttc-vanilla"

    def __init__(self, task: Any, seed: int = 0, **params: Any) -> None:
        params.pop("cost_mode", None)
        super().__init__(task, seed=seed, cost_mode="estimate", **params)


class AORRTCTerrain(AORRTC):
    """Explicit patched planner from the terrain-cost proposal.

    Exact costs are used for the stored cost-to-come and for acceptance; the
    cheap bound is only a filter. This is the default behaviour of `AORRTC`;
    the subclass makes the experimental condition explicit in the run records.
    """

    name = "aorttc-terrain"

    def __init__(self, task: Any, seed: int = 0, **params: Any) -> None:
        params.pop("cost_mode", None)
        super().__init__(task, seed=seed, cost_mode="exact", **params)
