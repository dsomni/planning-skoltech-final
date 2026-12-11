"""Growable motion tree shared by RRT-Connect and AORRTC.

The tree stores states, their accumulated costs (``g``), and parent indices.
Nearest-neighbour queries are vectorised brute force: all target tasks are small
(few thousand nodes), and this keeps the implementation independent of SciPy
KD-tree rebuild costs and of tie-breaking details we cannot match to OMPL.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from planbench.core.metric import NeighborMetric
from planbench.core.space import Space, State


class Tree:
    """A rooted tree of configurations with cost-to-come values."""

    def __init__(self, space: Space, root: State, capacity: int = 256) -> None:
        self.space = space
        self._states = np.empty((capacity, space.dim), dtype=float)
        self._costs = np.empty(capacity, dtype=float)
        self._parents = np.full(capacity, -1, dtype=int)
        self._size = 0
        self.add(root, parent=-1, cost=0.0)

    # ------------------------------------------------------------------ access
    def __len__(self) -> int:
        return self._size

    @property
    def states(self) -> NDArray[np.float64]:
        return self._states[: self._size]

    @property
    def costs(self) -> NDArray[np.float64]:
        return self._costs[: self._size]

    @property
    def parents(self) -> NDArray[np.int64]:
        return self._parents[: self._size]

    def state(self, index: int) -> State:
        return self._states[index]

    def cost(self, index: int) -> float:
        return float(self._costs[index])

    def parent(self, index: int) -> int:
        return int(self._parents[index])

    # ------------------------------------------------------------------- growth
    def add(self, state: State, parent: int, cost: float) -> int:
        if self._size >= len(self._costs):
            self._grow()
        index = self._size
        self._states[index] = state
        self._costs[index] = cost
        self._parents[index] = parent
        self._size += 1
        return index

    def _grow(self) -> None:
        capacity = max(64, 2 * len(self._costs))
        states = np.empty((capacity, self.space.dim), dtype=float)
        costs = np.empty(capacity, dtype=float)
        parents = np.full(capacity, -1, dtype=int)
        states[: self._size] = self._states[: self._size]
        costs[: self._size] = self._costs[: self._size]
        parents[: self._size] = self._parents[: self._size]
        self._states, self._costs, self._parents = states, costs, parents

    # ---------------------------------------------------------------- queries
    def nearest(self, q: State) -> int:
        """Nearest vertex under the configuration-space metric."""
        distances = self.space.distance_many(self.states, q)
        return int(np.argmin(distances))

    def nearest_augmented(
        self,
        q: State,
        cost_sample: float,
        metric: NeighborMetric,
        cost_bound: NDArray[np.float64],
    ) -> int | None:
        """Best vertex under the augmented metric that respects the budget.

        Implements line 46 of Algorithm 1: minimise the weighted configuration
        and cost distance over vertices with ``c_v + c_hat(x_v, x) < c_sample``.
        The filter uses the admissible bound, never the exact edge cost, so it
        can only discard edges that cannot fit the sampled budget.
        """
        distances = self.space.distance_many(self.states, q)
        scores = metric(distances, self.costs - cost_sample)
        order = np.argsort(scores)
        admissible = self.costs + cost_bound < cost_sample + 1e-12
        for index in order:
            if admissible[index]:
                return int(index)
        return None

    def path_to_root(self, index: int) -> NDArray[np.float64]:
        """States from the root to ``index`` (inclusive)."""
        chain = []
        while index != -1:
            chain.append(self._states[index])
            index = int(self._parents[index])
        chain.reverse()
        return np.asarray(chain, dtype=float)
