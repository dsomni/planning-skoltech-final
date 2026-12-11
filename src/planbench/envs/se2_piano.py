"""SE(2) piano-mover task.

A rigid rectangle moves through an L-shaped corridor. The state is
``(x, y, theta)`` with ``theta`` on a circle; distances and interpolation must
use the shortest wrapped angular displacement. This is the non-Euclidean test
from the proposal and the angle-wrapping regression case.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box

from planbench.core.objective import PathLengthObjective
from planbench.core.space import Space, State
from planbench.core.task import Task


def wrap_angle(angle: float | NDArray[np.float64]) -> Any:
    """Wrap an angle (or array) to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


class SE2PianoSpace(Space):
    """Rectangle moving in an L-shaped corridor."""

    name = "se2-piano"
    dim = 3

    def __init__(
        self,
        *,
        width: float = 1.2,
        height: float = 0.6,
        outer: tuple[float, float, float, float] = (-4.0, -4.0, 4.0, 4.0),
        obstacles: tuple[tuple[float, float, float, float], ...] = ((0.0, -4.0, 4.0, 0.0),),
        motion_resolution: float = 0.05,
    ) -> None:
        self.width = float(width)
        self.height = float(height)
        self.low = np.array([outer[0], outer[1], -np.pi])
        self.high = np.array([outer[2], outer[3], np.pi])
        self.outer = box(*outer)
        self.obstacles = tuple(box(*rect) for rect in obstacles)
        self._obstacle_rects = tuple(tuple(float(v) for v in rect) for rect in obstacles)
        self._base = box(-self.width / 2, -self.height / 2, self.width / 2, self.height / 2)
        self.radius = 0.5 * float(np.hypot(self.width, self.height))
        self.motion_resolution = float(motion_resolution)

    # ---------------------------------------------------------------- geometry
    def polygon(self, q: State) -> Polygon:
        """World-frame rectangle for pose ``q``."""
        # Rotate the base rectangle about its centre, then translate.
        rotated = rotate(self._base, float(q[2]), origin=(0.0, 0.0), use_radians=True)
        return translate(rotated, xoff=float(q[0]), yoff=float(q[1]))

    # ---------------------------------------------------------------- sampling
    def sample(self, rng: np.random.Generator) -> State:
        return np.array(
            [
                rng.uniform(self.low[0], self.high[0]),
                rng.uniform(self.low[1], self.high[1]),
                rng.uniform(-np.pi, np.pi),
            ]
        )

    # ----------------------------------------------------------------- metric
    def distance(self, a: State, b: State) -> float:
        dtheta = float(wrap_angle(b[2] - a[2]))
        return float(np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (self.radius * dtheta) ** 2))

    def distance_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        dtheta = wrap_angle(states[:, 2] - q[2])
        return np.sqrt(
            (states[:, 0] - q[0]) ** 2 + (states[:, 1] - q[1]) ** 2 + (self.radius * dtheta) ** 2
        )

    def wrap(self, q: State) -> State:
        return np.array([q[0], q[1], float(wrap_angle(q[2]))])

    def interpolate(self, a: State, b: State, t: float) -> State:
        # Translation is linear; rotation follows the shortest angular arc so
        # that 179 deg -> -179 deg is a 2 deg motion, not a 358 deg one.
        dtheta = float(wrap_angle(b[2] - a[2]))
        return np.array(
            [
                a[0] + t * (b[0] - a[0]),
                a[1] + t * (b[1] - a[1]),
                float(wrap_angle(a[2] + t * dtheta)),
            ]
        )

    # ---------------------------------------------------------------- validity
    def is_valid(self, q: State) -> bool:
        if not self.contains(q):
            return False
        poly = self.polygon(q)
        if not self.outer.contains(poly):
            return False
        return all(not poly.intersects(obstacle) for obstacle in self.obstacles)

    def clearance(self, q: State) -> float:
        poly = self.polygon(q)
        distances = [poly.distance(obstacle) for obstacle in self.obstacles]
        distances.append(poly.distance(self.outer.boundary))
        return float(min(distances))

    # ---------------------------------------------------------------- plotting
    def draw_background(self, ax: Any) -> None:
        from matplotlib.patches import Polygon as PolygonPatch

        ax.add_patch(
            PolygonPatch(
                np.asarray(self.outer.exterior.coords),
                closed=True,
                fill=False,
                edgecolor="black",
                linewidth=1.5,
                zorder=2,
            )
        )
        for obstacle in self.obstacles:
            ax.add_patch(
                PolygonPatch(
                    np.asarray(obstacle.exterior.coords),
                    closed=True,
                    facecolor="0.3",
                    edgecolor="0.15",
                    zorder=3,
                )
            )
        ax.set_xlim(self.low[0], self.high[0])
        ax.set_ylim(self.low[1], self.high[1])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    def draw_state(self, ax: Any, q: State, **kwargs: Any) -> None:
        from matplotlib.patches import Polygon as PolygonPatch

        poly = self.polygon(q)
        ax.add_patch(
            PolygonPatch(
                np.asarray(poly.exterior.coords),
                closed=True,
                facecolor=kwargs.pop("color", "tab:orange"),
                edgecolor="black",
                alpha=kwargs.pop("alpha", 0.8),
                zorder=6,
                **kwargs,
            )
        )

    # ---------------------------------------------------------------- config
    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "outer": [self.low[0], self.low[1], self.high[0], self.high[1]],
            "obstacles": [list(r) for r in self._obstacle_rects],
            "motion_resolution": self.motion_resolution,
        }


def make_se2_task(
    *,
    name: str = "se2-piano",
    width: float = 1.2,
    height: float = 0.6,
    obstacles: tuple[tuple[float, float, float, float], ...] = ((0.0, -4.0, 4.0, 0.0),),
    start: tuple[float, float, float] = (-2.5, -2.5, 0.0),
    goal: tuple[float, float, float] = (2.5, 2.5, 0.0),
) -> Task:
    """L-corridor task: the rectangle must turn the inner corner at the origin."""
    space = SE2PianoSpace(width=width, height=height, obstacles=obstacles)
    objective = PathLengthObjective(space)
    return Task(
        name=name,
        space=space,
        objective=objective,
        start=np.asarray(start, dtype=float),
        goal=np.asarray(goal, dtype=float),
        meta={"description": "rigid rectangle in an L-shaped corridor"},
    )
