"""Path objectives.

An objective supplies two functions for every edge:

* ``edge_cost(a, b)`` -- the exact cost of the straight motion from ``a`` to
  ``b`` (the motion a planner actually adds after steering);
* ``edge_cost_bound(a, b)`` -- a cheap, provably admissible lower bound.

An objective also supplies ``heuristic(a, b)``, the admissible lower bound on
the cost of any path between two states. The cost-bounded search uses this
instead of the configuration-space metric, so objectives with different units
or weights can still provide a valid cost-to-go estimate.

Keeping them separate is what allows a non-Euclidean objective such as surface
length on a height field: the search may screen edges with planar distance while
charging the true surface length. Mixing the two (using the estimate as the
stored cost) is exactly the gap in the published pseudocode that the terrain
proposal patches.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.space import Space, State


class Objective(ABC):
    """Additive, non-negative edge-cost model."""

    name: str = "objective"

    @abstractmethod
    def edge_cost(self, a: State, b: State) -> float:
        """Exact cost of the motion from ``a`` to ``b``."""

    def edge_cost_bound(self, a: State, b: State) -> float:
        """Admissible lower bound on :meth:`edge_cost`; defaults to equality."""
        return self.edge_cost(a, b)

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        """Vectorised :meth:`edge_cost_bound`, used by cost-budget filters."""
        return np.array([self.edge_cost_bound(s, q) for s in states], dtype=float)

    def heuristic(self, a: State, b: State) -> float:
        """Admissible lower bound on the cost of any path from ``a`` to ``b``.

        The default uses the edge lower bound, which is also a path lower bound
        for metric objectives such as path length, terrain length, and the
        weighted/end-effector objectives used here. Objectives whose edge bound
        is not a metric lower bound must override this method.
        """
        return self.edge_cost_bound(a, b)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        """Vectorised :meth:`heuristic`, used by cost-budget filters."""
        return self.edge_cost_bound_many(states, q)

    def path_cost(self, path: NDArray[np.float64]) -> float:
        """Sum of edge costs along a polyline."""
        if len(path) < 2:
            return 0.0
        return float(sum(self.edge_cost(path[i], path[i + 1]) for i in range(len(path) - 1)))

    def path_cost_many(self, path: NDArray[np.float64]) -> NDArray[np.float64]:
        """Per-edge costs, useful for diagnostics."""
        return np.array(
            [self.edge_cost(path[i], path[i + 1]) for i in range(len(path) - 1)], dtype=float
        )

    def reset_counters(self) -> None:  # noqa: B027 - optional hook, not abstract
        """Reset diagnostic counters (called once per run)."""

    def counters(self) -> dict[str, int]:
        return {}

    def config(self) -> dict[str, Any]:
        return {"name": self.name}


class PathLengthObjective(Objective):
    """Euclidean path length in the space's own metric."""

    name = "path_length"

    def __init__(self, space: Space) -> None:
        self.space = space
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def reset_counters(self) -> None:
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def counters(self) -> dict[str, int]:
        return {"edge_calls": self.n_edge_calls, "bound_calls": self.n_bound_calls}

    def edge_cost(self, a: State, b: State) -> float:
        self.n_edge_calls += 1
        return self.space.distance(a, b)

    def edge_cost_bound(self, a: State, b: State) -> float:
        # For a metric space the straight-line distance is exactly the edge
        # cost, so the bound is tight.
        self.n_bound_calls += 1
        return self.space.distance(a, b)

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        self.n_bound_calls += len(states)
        return self.space.distance_many(states, q)

    def heuristic(self, a: State, b: State) -> float:
        # The metric distance is the admissible cost-to-go bound. It is a
        # heuristic, not an edge-estimator call, so it is not counted in
        # ``bound_calls`` (which tracks c_hat evaluations).
        return self.space.distance(a, b)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return self.space.distance_many(states, q)

    def exact_length(self, path: NDArray[np.float64]) -> float:
        return self.path_cost(path)


class WeightedPathLengthObjective(Objective):
    """Weighted Euclidean path length with a separate cheaper estimator.

    For joint displacement ``d = b - a`` the true edge cost is

        c(a, b) = sqrt(sum_i (w_i d_i)^2),

    and the estimator is the same norm with weights ``w_hat``. The estimator is
    admissible when ``0 <= w_hat_i <= w_i`` for every coordinate, which is
    checked at construction. Using the unweighted norm (all ones) as the
    estimator is the natural control for a weighted "true" cost.
    """

    name = "weighted_path_length"

    def __init__(
        self,
        space: Space,
        *,
        weights: Any = None,
        estimator_weights: Any = None,
    ) -> None:
        dim = int(space.dim)
        cost_weights = (
            np.ones(dim, dtype=float)
            if weights is None
            else np.asarray(weights, dtype=float).reshape(-1)
        )
        bound_weights = (
            np.ones(dim, dtype=float)
            if estimator_weights is None
            else np.asarray(estimator_weights, dtype=float).reshape(-1)
        )
        if cost_weights.shape != (dim,) or bound_weights.shape != (dim,):
            raise ValueError(f"weights must have length {dim}")
        if not (np.all(np.isfinite(cost_weights)) and np.all(np.isfinite(bound_weights))):
            raise ValueError("weights must be finite")
        if np.any(cost_weights < 0.0) or np.any(bound_weights < 0.0):
            raise ValueError("weights must be non-negative")
        # The weighted Euclidean norms are monotone in their per-coordinate
        # weights, so coordinate-wise dominance proves the estimator bound.
        if np.any(bound_weights > cost_weights + 1e-12):
            raise ValueError("estimator_weights must not exceed weights")
        self.space = space
        self.weights = cost_weights
        self.estimator_weights = bound_weights
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def reset_counters(self) -> None:
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def counters(self) -> dict[str, int]:
        return {"edge_calls": self.n_edge_calls, "bound_calls": self.n_bound_calls}

    def _norm(self, a: State, b: State, weights: NDArray[np.float64]) -> float:
        d = weights * (np.asarray(b, dtype=float) - np.asarray(a, dtype=float))
        return float(np.linalg.norm(d))

    def edge_cost(self, a: State, b: State) -> float:
        self.n_edge_calls += 1
        return self._norm(a, b, self.weights)

    def edge_cost_bound(self, a: State, b: State) -> float:
        self.n_bound_calls += 1
        return self._norm(a, b, self.estimator_weights)

    def _norm_many(
        self, states: NDArray[np.float64], q: State, weights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        return np.linalg.norm((states - q) * weights, axis=1)

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        self.n_bound_calls += len(states)
        return self._norm_many(states, q, self.estimator_weights)

    def heuristic(self, a: State, b: State) -> float:
        # The weighted estimator norm is also a path lower bound; like the
        # baseline, this heuristic call is not charged to the c_hat counter.
        return self._norm(a, b, self.estimator_weights)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return self._norm_many(states, q, self.estimator_weights)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": self.weights.tolist(),
            "estimator_weights": self.estimator_weights.tolist(),
        }


class TerrainObjective(Objective):
    """Surface length of a straight planar motion lifted onto a height field.

    For ``q(t) = a + t d`` with ``d = b - a`` the lifted length is

        c(a, b) = integral_0^1 sqrt(|d|^2 + (grad H(q(t)) . d)^2) dt,

    and the planar distance ``|d|`` is an admissible lower bound because the
    vertical term can only increase the integrand. This is the exact model from
    the terrain-cost proposal; the integral is evaluated with fixed-order
    Gauss-Legendre quadrature and the node count is reported in the run stats.
    """

    name = "terrain"

    def __init__(
        self,
        space: Space,
        height: Any,
        gradient: Any,
        *,
        quadrature_nodes: int = 64,
        label: str = "terrain",
    ) -> None:
        self.space = space
        self.height = height
        self.gradient = gradient
        self.label = label
        self.quadrature_nodes = int(quadrature_nodes)
        nodes, weights = np.polynomial.legendre.leggauss(self.quadrature_nodes)
        # Map Gauss-Legendre nodes from [-1, 1] to [0, 1].
        self._t = 0.5 * (nodes + 1.0)
        self._w = 0.5 * weights
        self.n_edge_calls = 0
        self.n_bound_calls = 0
        self.n_integral_evals = 0

    def reset_counters(self) -> None:
        self.n_edge_calls = 0
        self.n_bound_calls = 0
        self.n_integral_evals = 0

    def counters(self) -> dict[str, int]:
        return {
            "edge_calls": self.n_edge_calls,
            "bound_calls": self.n_bound_calls,
            "integral_evals": self.n_integral_evals,
        }

    def _quadrature_cost(self, a: State, b: State) -> float:
        d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
        planar = float(np.linalg.norm(d))
        if planar <= 1e-12:
            return 0.0
        # q(t) = a + t d, with t at the Gauss nodes.
        qx = a[0] + self._t * d[0]
        qy = a[1] + self._t * d[1]
        gx, gy = self.gradient(qx, qy)
        # |d q/dt|^2 = |d|^2 + (grad H . d)^2; the vertical term is the slope
        # contribution along the direction of travel.
        integrand = np.sqrt(planar * planar + (gx * d[0] + gy * d[1]) ** 2)
        self.n_integral_evals += self.quadrature_nodes
        return float(np.dot(self._w, integrand))

    def edge_cost(self, a: State, b: State) -> float:
        self.n_edge_calls += 1
        return self._quadrature_cost(a, b)

    def edge_cost_bound(self, a: State, b: State) -> float:
        # Planar distance: the lifted straight segment is at least as long as
        # its horizontal projection.
        self.n_bound_calls += 1
        return self.space.distance(a, b)

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        self.n_bound_calls += len(states)
        return self.space.distance_many(states, q)

    def heuristic(self, a: State, b: State) -> float:
        # Planar distance is the admissible cost-to-go bound and, as in the
        # baseline, heuristic evaluation is not counted as a c_hat call.
        return self.space.distance(a, b)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return self.space.distance_many(states, q)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "quadrature_nodes": self.quadrature_nodes,
        }
