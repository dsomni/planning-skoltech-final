"""Bidirectional RRT-Connect (Kuffner & LaValle, 2000).

Satisficing baseline: grow one tree toward a sample, then greedily connect the
other tree to the new vertex. The first connection is a valid path; with
``simplify=True`` the path is shortcut before being returned, matching the
"RRT-Connect + simplification" baseline used by the AORRTC paper.
"""

from __future__ import annotations

from typing import Any

from planbench.core.path import as_path, simplify_path
from planbench.core.planner import Capabilities, Planner
from planbench.core.space import State
from planbench.core.tree import Tree
from planbench.planners.common import join_paths, sample_valid, steer

TRAPPED = "trapped"
ADVANCED = "advanced"
REACHED = "reached"


class RRTConnect(Planner):
    """Bidirectional RRT-Connect with optional shortcutting."""

    name = "rrt-connect"
    capabilities = Capabilities(anytime=False, optimal=False, bidirectional=True)

    def __init__(
        self,
        task: Any,
        seed: int = 0,
        *,
        range: float = 0.5,
        simplify: bool = False,
        simplify_iters: int = 200,
    ) -> None:
        super().__init__(
            task, seed=seed, range=range, simplify=simplify, simplify_iters=simplify_iters
        )
        self.range = float(range)
        self.simplify = bool(simplify)
        self.simplify_iters = int(simplify_iters)
        self._nodes_start = 0
        self._nodes_goal = 0

    # ------------------------------------------------------------------ search
    def _extend(self, tree: Tree, target: State) -> tuple[str, int]:
        """One RRT extension step toward ``target``."""
        self._tick()
        parent = tree.nearest(target)
        new_state, reached = steer(self.task.space, tree.state(parent), target, self.range)
        if not self._motion_valid(tree.state(parent), new_state):
            return TRAPPED, -1
        cost = tree.cost(parent) + self._edge_cost(tree.state(parent), new_state)
        index = tree.add(new_state, parent, cost)
        return (REACHED if reached else ADVANCED), index

    def _connect(self, tree: Tree, target: State) -> tuple[str, int]:
        """Greedily extend ``tree`` until it reaches ``target`` or is trapped."""
        status, index = ADVANCED, -1
        while status == ADVANCED:
            status, index = self._extend(tree, target)
            if status == TRAPPED:
                return TRAPPED, index
        return status, index

    def _solve(self) -> str:
        space = self.task.space
        start_tree = Tree(space, self.task.start)
        goal_tree = Tree(space, self.task.goal)
        tree_a, tree_b = start_tree, goal_tree
        a_is_start = True

        while not self._exhausted():
            sample = sample_valid(space, self.rng)
            if sample is None:
                continue
            status, index_a = self._extend(tree_a, sample)
            if status != TRAPPED:
                status_b, index_b = self._connect(tree_b, tree_a.state(index_a))
                if status_b == REACHED:
                    path = join_paths(
                        tree_a.path_to_root(index_a), tree_b.path_to_root(index_b), a_is_start
                    )
                    if self.simplify:
                        path = simplify_path(
                            space,
                            self.task.objective,
                            as_path(path),
                            self.rng,
                            max_iters=self.simplify_iters,
                            budget=self.tracker,
                        )
                    self._nodes_start = len(start_tree) if a_is_start else len(goal_tree)
                    self._nodes_goal = len(goal_tree) if a_is_start else len(start_tree)
                    self._emit(path)
                    return "solved"
            tree_a, tree_b = tree_b, tree_a
            a_is_start = not a_is_start

        self._nodes_start = len(start_tree)
        self._nodes_goal = len(goal_tree)
        return "timeout"
