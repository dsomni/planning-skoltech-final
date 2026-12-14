"""Path utilities: cost, length, independent validation, and shortcutting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from planbench.core.objective import Objective
from planbench.core.space import Space


def as_path(path: list[NDArray] | NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalise a path to an ``(n, dim)`` float array, dropping duplicates."""
    array = np.asarray(path, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if len(array) < 2:
        return array
    keep = np.ones(len(array), dtype=bool)
    keep[1:] = np.any(np.abs(np.diff(array, axis=0)) > 1e-12, axis=1)
    return array[keep]


def path_length(space: Space, path: NDArray[np.float64]) -> float:
    path = as_path(path)
    return float(sum(space.distance(path[i], path[i + 1]) for i in range(len(path) - 1)))


def path_cost(objective: Objective, path: NDArray[np.float64]) -> float:
    return objective.path_cost(as_path(path))


def simplify_path(
    space: Space,
    objective: Objective,
    path: NDArray[np.float64],
    rng: np.random.Generator,
    *,
    max_iters: int = 200,
    budget: object | None = None,
    min_gain: float = 1e-9,
) -> NDArray[np.float64]:
    """Randomised shortcutting, the simplifier used by AORRTC.

    Two phases, both accepting only valid motions with a strictly lower cost:

    1. vertex reduction -- greedily replace a subpath by a straight edge;
    2. random shortcutting -- pick two indices and replace the subpath between
       them by the straight edge.

    ``budget`` may be a :class:`planbench.core.planner.BudgetTracker`; the
    simplifier yields when the planning budget is exhausted, matching OMPL's
    behaviour where simplification time is charged to the run.
    """
    path = as_path(path)
    if len(path) <= 2:
        return path

    def exhausted() -> bool:
        return bool(getattr(budget, "exhausted", lambda: False)())

    # Simplifier phase 1: greedy vertex reduction. Walk forward and keep the
    # farthest vertex that can be connected directly without increasing cost.
    reduced = [path[0]]
    i = 0
    n = len(path)
    while i < n - 1:
        if exhausted():
            # A partial shortcut must still reach the original endpoint; append
            # the untouched suffix instead of returning a truncated prefix.
            reduced.extend(path[i + 1 :])
            break
        best = i + 1
        for j in range(n - 1, i + 1, -1):
            old = float(sum(objective.edge_cost(path[k], path[k + 1]) for k in range(i, j)))
            if (
                space.is_motion_valid(path[i], path[j])
                and objective.edge_cost(path[i], path[j]) <= old + 1e-12
            ):
                best = j
                break
        reduced.append(path[best])
        i = best
    path = as_path(np.asarray(reduced))

    # Simplifier phase 2: randomised shortcuts with a fixed iteration cap so
    # the simplifier cannot dominate the planner budget.
    n = len(path)
    for _ in range(max_iters):
        if exhausted() or n <= 3:
            break
        i, j = np.sort(rng.choice(n, size=2, replace=False))
        i, j = int(i), int(j)
        if j - i < 2:
            continue
        if space.is_motion_valid(path[i], path[j]):
            old = float(sum(objective.edge_cost(path[k], path[k + 1]) for k in range(i, j)))
            new = objective.edge_cost(path[i], path[j])
            if new < old - min_gain:
                path = as_path(np.vstack([path[: i + 1], path[j:]]))
                n = len(path)
    return path


def densify_path(
    space: Space,
    path: NDArray[np.float64],
    *,
    resolution: float = 0.05,
    max_frames: int = 160,
) -> NDArray[np.float64]:
    """Resample a polyline for smooth animation.

    Straight-line segments between simplified waypoints produce a slideshow if
    animated directly. This inserts intermediate states using the space's own
    interpolation (including angle wrapping) and caps the frame count.
    """
    path = as_path(path)
    if len(path) < 2:
        return path
    total = sum(space.distance(path[i], path[i + 1]) for i in range(len(path) - 1))
    step = max(float(resolution), total / max(1, max_frames))
    dense = [path[0]]
    for i in range(len(path) - 1):
        distance = space.distance(path[i], path[i + 1])
        count = max(1, int(np.ceil(distance / step)))
        for k in range(1, count + 1):
            dense.append(space.interpolate(path[i], path[i + 1], k / count))
    return np.asarray(dense, dtype=float)


@dataclass
class ValidationResult:
    valid: bool
    cost: float
    reason: str = ""
    n_states: int = 0


def validate_path(
    space: Space,
    objective: Objective,
    path: NDArray[np.float64],
    *,
    start: NDArray[np.float64] | None = None,
    goal: NDArray[np.float64] | None = None,
    tol: float = 1e-6,
) -> ValidationResult:
    """Independently re-check a path and recompute its cost.

    This function is deliberately independent of the planners: it re-samples
    every motion, checks every state, verifies the endpoints, and recomputes the
    objective. A planner result that fails here is recorded as invalid.
    """
    path = as_path(path)
    if len(path) < 2:
        return ValidationResult(False, float("nan"), "path has fewer than two states", len(path))
    if not np.all(np.isfinite(path)):
        return ValidationResult(False, float("nan"), "path contains non-finite states", len(path))
    if start is not None and not np.allclose(path[0], start, atol=tol):
        return ValidationResult(
            False, float("nan"), "path does not start at the task start", len(path)
        )
    if goal is not None and not np.allclose(path[-1], goal, atol=tol):
        return ValidationResult(
            False, float("nan"), "path does not end at the task goal", len(path)
        )
    for i in range(len(path)):
        state = np.asarray(path[i], dtype=float)
        if not space.is_valid(state):
            return ValidationResult(False, float("nan"), f"state {i} is invalid", len(path))
    for i in range(len(path) - 1):
        start_state = np.asarray(path[i], dtype=float)
        end_state = np.asarray(path[i + 1], dtype=float)
        if not space.is_motion_valid(start_state, end_state):
            return ValidationResult(False, float("nan"), f"motion {i} is invalid", len(path))
    cost = objective.path_cost(path)
    if not np.isfinite(cost):
        return ValidationResult(False, float("nan"), "path cost is not finite", len(path))
    return ValidationResult(True, cost, "", len(path))
