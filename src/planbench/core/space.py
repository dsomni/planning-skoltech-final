"""Configuration-space abstraction.

`Space` is the only thing a planner knows about geometry. It provides a metric
(for nearest-neighbour ranking), interpolation (for steering and edge
validation), validity queries, and optional clearance. Cost is *not* part of a
space: a non-Euclidean objective (for example surface length on a height field)
must not leak into the metric used for nearest-neighbour lookups.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

State = NDArray[np.float64]


class Space(ABC):
    """Continuous configuration space with a metric and a validity predicate."""

    name: str = "space"
    dim: int
    low: NDArray[np.float64]
    high: NDArray[np.float64]
    # Sampling resolution used when checking whether a straight motion is valid.
    # Units are the same as `distance` (metres, or a mixed SE(2) metric).
    motion_resolution: float = 0.05

    # ------------------------------------------------------------------ sampling
    @abstractmethod
    def sample(self, rng: np.random.Generator) -> State:
        """Draw a state uniformly from the bounded domain."""

    # ------------------------------------------------------------------- metric
    @abstractmethod
    def distance(self, a: State, b: State) -> float:
        """Metric distance. Used for nearest-neighbour ranking and heuristics."""

    def distance_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        """Vectorised distance from each row of ``states`` to ``q``.

        Subclasses should override this with a vectorised implementation; the
        default exists only for correctness on small trees.
        """
        return np.array([self.distance(s, q) for s in states], dtype=float)

    # ------------------------------------------------------------ interpolation
    def wrap(self, q: State) -> State:
        """Canonical representation of a state (identity for R^n)."""
        return q

    @abstractmethod
    def interpolate(self, a: State, b: State, t: float) -> State:
        """Point at parameter ``t`` in [0, 1] on the motion from ``a`` to ``b``."""

    # ----------------------------------------------------------------- validity
    @abstractmethod
    def is_valid(self, q: State) -> bool:
        """True iff the configuration is collision free (and inside bounds)."""

    def is_motion_valid(self, a: State, b: State) -> bool:
        """Check the straight motion from ``a`` to ``b`` by sampling.

        The default samples at ``motion_resolution``. Environments with exact
        continuous checks (for example circle/segment intersection) should
        override this; sampling is the conservative fallback used everywhere
        else, including the 7-DoF joint space.
        """
        if not self.is_valid(a) or not self.is_valid(b):
            return False
        length = self.distance(a, b)
        steps = max(1, int(np.ceil(length / self.motion_resolution)))
        return all(self.is_valid(self.interpolate(a, b, i / steps)) for i in range(1, steps))

    def clearance(self, q: State) -> float:
        """Distance from the robot to the nearest obstacle (optional)."""
        raise NotImplementedError(f"{self.name} does not provide clearance queries")

    # ------------------------------------------------------------------ domain
    def contains(self, q: State) -> bool:
        return bool(np.all(q >= self.low) and np.all(q <= self.high))

    # ---------------------------------------------------------------- reporting
    def config(self) -> dict[str, Any]:
        """JSON-serialisable description used in run IDs and metadata."""
        return {"name": self.name, "dim": int(self.dim)}


class EuclideanSpace(Space):
    """Bounded R^n with the Euclidean metric and linear interpolation."""

    def __init__(self, low: NDArray[np.float64], high: NDArray[np.float64]) -> None:
        low = np.asarray(low, dtype=float)
        high = np.asarray(high, dtype=float)
        if low.shape != high.shape:
            raise ValueError("low and high must have the same shape")
        self.low = low
        self.high = high
        self.dim = int(low.size)

    def sample(self, rng: np.random.Generator) -> State:
        return rng.uniform(self.low, self.high)

    def distance(self, a: State, b: State) -> float:
        return float(np.linalg.norm(b - a))

    def distance_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return np.linalg.norm(states - q, axis=1)

    def interpolate(self, a: State, b: State, t: float) -> State:
        # Linear interpolation is exact for R^n; subclasses with periodic
        # coordinates override this to wrap the angular component.
        return a + t * (b - a)

    def is_valid(self, q: State) -> bool:  # subclasses add obstacles
        return self.contains(q)
