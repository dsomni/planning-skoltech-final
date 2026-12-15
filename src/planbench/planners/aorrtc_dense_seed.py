"""Experimental path seeding for AORRTC; the original planner is unchanged."""

from dataclasses import replace
from itertools import pairwise
from typing import cast

import numpy as np
from numpy.typing import NDArray

from planbench.core.path import as_path
from planbench.core.space import State
from planbench.core.tree import Tree
from planbench.planners.aorttc import AORRTC, REACHED, TRAPPED
from planbench.planners.common import join_paths


class AORRTCDenseSeed(AORRTC):
    name = "aorttc-dense-seed"
    # The original optimality argument does not automatically apply to seeding.
    capabilities = replace(AORRTC.capabilities, optimal=False)

    def __init__(self, task, seed=0, *, seed_mode="bi", seed_spacing=1.0, **kwargs):
        super().__init__(task, seed=seed, **kwargs)
        if seed_mode not in {"half", "bi"}:
            raise ValueError("seed_mode must be half or bi")
        if seed_spacing is not None and (not np.isfinite(seed_spacing) or seed_spacing <= 0):
            raise ValueError("seed_spacing must be positive or None (sparse)")
        if self.cost_mode != "exact":
            raise ValueError("seeding currently supports exact cost accounting only")
        self.seed_mode = seed_mode
        self.seed_spacing = seed_spacing
        self.seed_counts = []
        self.seed_attempts = 0

    def _dense_path(self, path: NDArray[np.float64]) -> NDArray[np.float64] | None:
        space = self.task.space
        path = as_path(path)
        if self.seed_spacing is None:
            return path
        step = self.range * self.seed_spacing
        if step <= 0:
            raise ValueError("range must be positive")
        dense = [path[0]]
        for a, b in pairwise(path):
            a, b = cast(State, a), cast(State, b)
            if self._exhausted():
                return None
            n = max(1, int(np.ceil(space.distance(a, b) / step)))
            for k in range(1, n):
                if self._exhausted():
                    return None
                dense.append(space.interpolate(a, b, k / n))
            dense.append(b)
        return np.asarray(dense)

    def _seed_chain(self, tree, part, other_root, cmax):
        parent = 0
        for q in part[1:]:
            if self._exhausted():
                break
            a = tree.state(parent)
            if self.task.space.distance(a, q) <= 1e-12:
                continue
            # Re-evaluate the exact cost of subedges, important for terrain costs.
            g = tree.cost(parent) + self._step_cost(a, q)
            h = self.task.objective.heuristic(other_root, q)
            if not np.isfinite(g + h) or g + h >= cmax - 1e-10:
                break
            # The incumbent was valid at the original resolution; subdivision
            # changes the sampling grid. Validate each new subedge independently.
            if self._exhausted():
                break
            self.seed_attempts += 1
            if not self._motion_valid(a, q):
                break
            parent = tree.add(q, parent, g)

    def _initial_trees(self, cmax):
        task = self.task
        start_tree, goal_tree = Tree(task.space, task.start), Tree(task.space, task.goal)
        if not self.events:
            return start_tree, goal_tree
        q = self._dense_path(self.events[-1].path)
        if q is None or len(q) < 2:
            self.seed_counts.append(0)
            return start_tree, goal_tree
        if self.seed_mode == "bi":
            parts = (q[:-1], q[:0:-1])
        else:
            distances = [
                task.space.distance(cast(State, a), cast(State, b)) for a, b in pairwise(q)
            ]
            arc = np.r_[0.0, np.cumsum(distances)]
            mid = int(np.clip(np.searchsorted(arc, arc[-1] / 2), 1, len(q) - 1))
            parts = (q[:mid], q[mid:][::-1])
        self._seed_chain(start_tree, parts[0], task.goal, cmax)
        self._seed_chain(goal_tree, parts[1], task.start, cmax)
        self.seed_counts.append(len(start_tree) + len(goal_tree) - 2)
        return start_tree, goal_tree

    def _bidirectional_search(self, cmax, cost_bounded):
        # Preserve the original first-solution search byte-for-byte in behavior.
        if not cost_bounded or not self.events:
            return super()._bidirectional_search(cmax, cost_bounded)
        start_tree, goal_tree = self._initial_trees(cmax)
        tree_a, tree_b = start_tree, goal_tree
        a_is_start = True
        while not self._exhausted():
            root_a = self.task.start if a_is_start else self.task.goal
            root_b = self.task.goal if a_is_start else self.task.start
            sampled = self._sample(root_a, root_b, cmax, cost_bounded)
            if sampled is None:
                break
            target, c_sample = sampled
            status, index_a, g_new = self._extend_bounded(
                tree_a,
                target,
                c_sample=c_sample,
                cmax=cmax,
                root=root_a,
                other_root=root_b,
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
                            tree_a.path_to_root(index_a), tree_b.path_to_root(index_b), a_is_start
                        )
                        # Match the upstream search tolerance; the inherited _solve
                        # accepts only strict improvements of the incumbent.
                        if self.task.objective.path_cost(path) < cmax + 1e-9:
                            self._nodes_start = len(start_tree)
                            self._nodes_goal = len(goal_tree)
                            return path
            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start
        self._nodes_start = len(start_tree)
        self._nodes_goal = len(goal_tree)
        return None
