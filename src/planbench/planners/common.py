"""Helpers shared by the Python planners."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from planbench.core.space import Space, State


def steer(space: Space, origin: State, target: State, max_step: float) -> tuple[State, bool]:
    """Move at most ``max_step`` from ``origin`` toward ``target``.

    Returns the new state and whether the target was reached exactly. Steering
    in the space's own interpolation is what makes angle-aware SE(2) motion
    correct without planner-specific code.
    """
    distance = space.distance(origin, target)
    if distance <= max_step or distance < 1e-12:
        return np.array(target, dtype=float), True
    return space.interpolate(origin, target, max_step / distance), False


def sample_valid(space: Space, rng: np.random.Generator, attempts: int = 100) -> State | None:
    """Uniform rejection sampling of a collision-free state."""
    for _ in range(attempts):
        q = space.sample(rng)
        if space.is_valid(q):
            return q
    return None


def join_paths(
    path_root_a: NDArray[np.float64],
    path_root_b: NDArray[np.float64],
    a_is_start: bool,
) -> NDArray[np.float64]:
    """Join two root-to-connection paths into one start-to-goal path.

    ``path_root_a`` and ``path_root_b`` both end at the connection state. One
    tree is rooted at the start and the other at the goal; the flag says which
    one is tree A. The duplicated connection state is removed.
    """
    if a_is_start:
        # path A: start -> x; path B: goal -> x, reversed to x -> goal.
        return np.vstack([path_root_a, path_root_b[:-1][::-1]])
    # path A: goal -> x; path B: start -> x, reversed to x -> goal.
    return np.vstack([path_root_b, path_root_a[:-1][::-1]])
