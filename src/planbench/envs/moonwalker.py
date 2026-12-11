"""2-D point robot on a Gaussian height field (the terrain-cost proposal).

The configuration is the horizontal position ``q = (x, y)``. The robot sees the
surface through the objective, not through the configuration space: nearest
neighbours use planar distance, while edge costs integrate the lifted segment.
The flat control (``amplitude=0``) turns the task into ordinary 2-D Euclidean
planning, which is the bridge used to compare against OMPL.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.objective import TerrainObjective
from planbench.core.space import EuclideanSpace, State
from planbench.core.task import Task


class MoonwalkerSpace(EuclideanSpace):
    """Bounded plane with an optional Gaussian hill and circular obstacles."""

    name = "moonwalker-2d"

    def __init__(
        self,
        *,
        amplitude: float = 3.0,
        sigma_x: float = 0.5,
        sigma_y: float = 1.2,
        low: tuple[float, float] = (-4.0, -3.0),
        high: tuple[float, float] = (4.0, 3.0),
        obstacles: tuple[tuple[float, float, float], ...] = (),
    ) -> None:
        super().__init__(np.asarray(low, dtype=float), np.asarray(high, dtype=float))
        self.amplitude = float(amplitude)
        self.sigma_x = float(sigma_x)
        self.sigma_y = float(sigma_y)
        self.obstacles = tuple((float(cx), float(cy), float(r)) for cx, cy, r in obstacles)
        self.motion_resolution = 0.05

    # ---------------------------------------------------------------- surface
    def height(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Gaussian hill z = A exp(-x^2/sx^2 - y^2/sy^2)."""
        if self.amplitude == 0.0:
            return np.zeros_like(np.asarray(x, dtype=float))
        return self.amplitude * np.exp(
            -(np.asarray(x) ** 2) / self.sigma_x**2 - (np.asarray(y) ** 2) / self.sigma_y**2
        )

    def gradient(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Analytic gradient of the height field (zero on the flat control)."""
        if self.amplitude == 0.0:
            zeros = np.zeros_like(np.asarray(x, dtype=float))
            return zeros, zeros
        h = self.height(x, y)
        return -2.0 * np.asarray(x) * h / self.sigma_x**2, -2.0 * np.asarray(
            y
        ) * h / self.sigma_y**2

    # ---------------------------------------------------------------- validity
    def is_valid(self, q: State) -> bool:
        if not self.contains(q):
            return False
        for cx, cy, radius in self.obstacles:
            if (q[0] - cx) ** 2 + (q[1] - cy) ** 2 <= radius**2:
                return False
        return True

    def is_motion_valid(self, a: State, b: State) -> bool:
        # The domain is convex, so a straight segment stays inside it iff both
        # endpoints do. Circular obstacles are checked analytically with the
        # point-to-segment distance, which is exact and avoids dense sampling.
        if not self.contains(a) or not self.contains(b):
            return False
        d = b - a
        dd = float(np.dot(d, d))
        for cx, cy, radius in self.obstacles:
            if dd == 0.0:
                distance = float(np.hypot(a[0] - cx, a[1] - cy))
            else:
                t = float(np.dot(np.array([cx, cy]) - a, d) / dd)
                t = min(1.0, max(0.0, t))
                closest = a + t * d
                distance = float(np.hypot(closest[0] - cx, closest[1] - cy))
            if distance <= radius:
                return False
        return True

    def clearance(self, q: State) -> float:
        """Distance to the nearest obstacle or to the domain boundary."""
        distances = [
            float(np.hypot(q[0] - cx, q[1] - cy)) - radius for cx, cy, radius in self.obstacles
        ]
        distances.append(
            float(
                min(
                    q[0] - self.low[0], self.high[0] - q[0], q[1] - self.low[1], self.high[1] - q[1]
                )
            )
        )
        return min(distances)

    # ---------------------------------------------------------------- plotting
    def draw_background(self, ax: Any, *, resolution: int = 240) -> None:
        """Contour plot of the height field with obstacles overlaid."""
        from matplotlib.patches import Circle

        x = np.linspace(self.low[0], self.high[0], resolution)
        y = np.linspace(self.low[1], self.high[1], resolution)
        xx, yy = np.meshgrid(x, y)
        zz = self.height(xx, yy)
        contour = ax.contourf(xx, yy, zz, levels=24, cmap="Greys", alpha=0.55)
        ax.contour(xx, yy, zz, levels=12, colors="0.35", linewidths=0.4)
        for cx, cy, radius in self.obstacles:
            ax.add_patch(Circle((cx, cy), radius, color="0.25", alpha=0.85, zorder=3))
        ax.set_xlim(self.low[0], self.high[0])
        ax.set_ylim(self.low[1], self.high[1])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        return contour

    def draw_state(self, ax: Any, q: State, **kwargs: Any) -> None:
        ax.plot([q[0]], [q[1]], "o", zorder=6, **kwargs)

    # ---------------------------------------------------------------- config
    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "amplitude": self.amplitude,
            "sigma_x": self.sigma_x,
            "sigma_y": self.sigma_y,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "obstacles": [list(o) for o in self.obstacles],
        }


def make_moonwalker_task(
    *,
    flat: bool = False,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    quadrature_nodes: int = 64,
    objective: str = "terrain",
    name: str | None = None,
) -> Task:
    """The proposal's benchmark: start (-4, 0), goal (4, 0).

    ``flat=True`` sets ``H = 0``. The terrain objective then reduces to planar
    distance, which is the task used for OMPL parity; with the hill enabled only
    the Python planners are run.
    """
    space = MoonwalkerSpace(
        amplitude=0.0 if flat else 3.0,
        sigma_x=0.5,
        sigma_y=1.2,
        obstacles=obstacles,
    )
    if objective == "path_length":
        # Control baseline: the planner sees planar distance and is scored by
        # the same objective, while the notebook can rescore its path with the
        # terrain objective to show the cost of ignoring the surface.
        from planbench.core.objective import PathLengthObjective

        cost_model = PathLengthObjective(space)
    elif objective == "terrain":
        cost_model = TerrainObjective(
            space,
            space.height,
            space.gradient,
            quadrature_nodes=quadrature_nodes,
            label="flat" if flat else "hill",
        )
    else:
        raise ValueError(f"unknown moonwalker objective {objective!r}")
    terrain = "flat" if flat else "hill"
    task_name = name or f"moonwalker-{terrain}-{objective}"
    return Task(
        name=task_name,
        space=space,
        objective=cost_model,
        start=np.array([-4.0, 0.0]),
        goal=np.array([4.0, 0.0]),
        meta={"description": "point robot on a Gaussian height field", "flat": flat},
    )
