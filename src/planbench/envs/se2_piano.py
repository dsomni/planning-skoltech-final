"""SE(2) piano-mover task.

A rigid rectangle moves through a planar environment. The state is
``(x, y, theta)`` with ``theta`` on a circle; distances and interpolation use
the shortest wrapped angular displacement. Editable maps can be saved as JSON
and loaded into planner tasks, mirroring the Moonwalker map interface.

The configuration-space metric uses the rectangle's half-diagonal to convert
radians to a comparable length. An objective may charge rotation more heavily
with ``rotation_weight`` while keeping the unit-weight distance as its cheap
admissible estimator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from shapely.affinity import rotate, translate
from shapely.geometry import Polygon, box

from planbench.core.objective import Objective
from planbench.core.space import Space, State
from planbench.core.task import Task
from planbench.envs.map_io import load_map_payload, save_map_payload

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_PIANO_MAP_DIR = _REPO / "data" / "piano"
_PIANO_MAP_FORMAT = "planbench.se2piano.map.v1"


def wrap_angle(angle: float | NDArray[np.float64]) -> Any:
    """Wrap an angle (or array) to [-pi, pi)."""
    return (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi


class SE2PianoSpace(Space):
    """Rectangle moving in a bounded planar arena with rectangular obstacles."""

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
        # The half-diagonal is the characteristic length used to compare a
        # radian of rotation with a metre of translation.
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
    def _metric(self, a: State, b: State, rotation_weight: float) -> float:
        dtheta = float(wrap_angle(b[2] - a[2]))
        return float(
            np.sqrt(
                (b[0] - a[0]) ** 2
                + (b[1] - a[1]) ** 2
                + (rotation_weight * self.radius * dtheta) ** 2
            )
        )

    def distance(self, a: State, b: State) -> float:
        return self._metric(a, b, 1.0)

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


class SE2PianoObjective(Objective):
    """Wrapped SE(2) path length with a heavier rotation penalty.

    The true edge cost is the wrapped metric scaled by ``rotation_weight``:

        c(a, b) = sqrt(|p_b - p_a|^2 + (w r dtheta)^2),

    while the cheap estimator uses ``estimator_rotation_weight`` (one by
    default). Because both are Euclidean norms in the same coordinates, a
    smaller estimator weight proves the bound coordinate-wise; larger values
    are rejected rather than silently becoming inadmissible.
    """

    name = "se2_piano"

    def __init__(
        self,
        space: SE2PianoSpace,
        *,
        rotation_weight: float = 1.0,
        estimator_rotation_weight: float = 1.0,
    ) -> None:
        self.space = space
        self.rotation_weight = float(rotation_weight)
        self.estimator_rotation_weight = float(estimator_rotation_weight)
        if not all(
            math.isfinite(value) for value in (self.rotation_weight, self.estimator_rotation_weight)
        ):
            raise ValueError("rotation weights must be finite")
        if self.rotation_weight < 0.0 or self.estimator_rotation_weight < 0.0:
            raise ValueError("rotation weights must be non-negative")
        if self.estimator_rotation_weight > self.rotation_weight + 1e-12:
            raise ValueError("estimator_rotation_weight must not exceed rotation_weight")
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def reset_counters(self) -> None:
        self.n_edge_calls = 0
        self.n_bound_calls = 0

    def counters(self) -> dict[str, int]:
        return {"edge_calls": self.n_edge_calls, "bound_calls": self.n_bound_calls}

    def edge_cost(self, a: State, b: State) -> float:
        self.n_edge_calls += 1
        return self.space._metric(a, b, self.rotation_weight)

    def edge_cost_bound(self, a: State, b: State) -> float:
        self.n_bound_calls += 1
        return self.space._metric(a, b, self.estimator_rotation_weight)

    def _distance_many(
        self, states: NDArray[np.float64], q: State, rotation_weight: float
    ) -> NDArray[np.float64]:
        dtheta = wrap_angle(states[:, 2] - q[2])
        return np.sqrt(
            (states[:, 0] - q[0]) ** 2
            + (states[:, 1] - q[1]) ** 2
            + (rotation_weight * self.space.radius * dtheta) ** 2
        )

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        self.n_bound_calls += len(states)
        return self._distance_many(states, q, self.estimator_rotation_weight)

    def heuristic(self, a: State, b: State) -> float:
        # The estimator is a metric on the wrapped configuration space, so it
        # is an admissible cost-to-go heuristic too; as in the baseline, the
        # heuristic call is not charged to the c_hat counter.
        return self.space._metric(a, b, self.estimator_rotation_weight)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return self._distance_many(states, q, self.estimator_rotation_weight)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rotation_weight": self.rotation_weight,
            "estimator_rotation_weight": self.estimator_rotation_weight,
        }


@dataclass(frozen=True)
class SE2PianoMap:
    """Complete editable piano-mover map and query.

    Bounds, rectangle dimensions, start/goal poses, and rectangular obstacles
    are serialized to JSON. The class is the analogue of Moonwalker's
    :class:`~planbench.envs.moonwalker.MoonwalkerMap`.
    """

    name: str = "piano-map"
    low: tuple[float, float] = (-4.0, -4.0)
    high: tuple[float, float] = (4.0, 4.0)
    width: float = 1.2
    height: float = 0.6
    start: tuple[float, float, float] = (-2.5, -2.5, 0.0)
    goal: tuple[float, float, float] = (2.5, 2.5, 0.0)
    obstacles: tuple[tuple[float, float, float, float], ...] = ((0.0, -4.0, 4.0, 0.0),)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name).strip())
        if not self.name:
            raise ValueError("map name must be non-empty")
        object.__setattr__(self, "low", (float(self.low[0]), float(self.low[1])))
        object.__setattr__(self, "high", (float(self.high[0]), float(self.high[1])))
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "start", tuple(float(value) for value in self.start))
        object.__setattr__(self, "goal", tuple(float(value) for value in self.goal))
        values = (*self.low, *self.high, self.width, self.height, *self.start, *self.goal)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("map bounds, dimensions, and query must be finite")
        if self.low[0] >= self.high[0] or self.low[1] >= self.high[1]:
            raise ValueError("map bounds must have positive width and height")
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("rectangle dimensions must be positive")
        object.__setattr__(
            self,
            "obstacles",
            tuple(
                (float(x0), float(y0), float(x1), float(y1)) for x0, y0, x1, y1 in self.obstacles
            ),
        )
        for obstacle in self.obstacles:
            if not all(math.isfinite(value) for value in obstacle):
                raise ValueError("obstacle bounds must be finite")
            if obstacle[0] >= obstacle[2] or obstacle[1] >= obstacle[3]:
                raise ValueError("obstacle rectangles must have positive area")
        # Validate the query against the actual rectangle geometry, not just the
        # nominal arena bounds.
        space = self.make_space()
        for label, state in (("start", self.start), ("goal", self.goal)):
            if not space.is_valid(np.asarray(state, dtype=float)):
                raise ValueError(f"{label} configuration is in collision or out of bounds")

    def make_space(self) -> SE2PianoSpace:
        return SE2PianoSpace(
            width=self.width,
            height=self.height,
            outer=(self.low[0], self.low[1], self.high[0], self.high[1]),
            obstacles=self.obstacles,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _PIANO_MAP_FORMAT,
            "name": self.name,
            "low": list(self.low),
            "high": list(self.high),
            "width": self.width,
            "height": self.height,
            "start": list(self.start),
            "goal": list(self.goal),
            "obstacles": [list(obstacle) for obstacle in self.obstacles],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SE2PianoMap:
        format_name = data.get("format")
        if format_name is not None and format_name != _PIANO_MAP_FORMAT:
            raise ValueError(f"unsupported piano map format {format_name!r}")
        return cls(
            name=str(data.get("name", "piano-map")),
            low=tuple(data.get("low", (-4.0, -4.0))),
            high=tuple(data.get("high", (4.0, 4.0))),
            width=float(data.get("width", 1.2)),
            height=float(data.get("height", 0.6)),
            start=tuple(data.get("start", (-2.5, -2.5, 0.0))),
            goal=tuple(data.get("goal", (2.5, 2.5, 0.0))),
            obstacles=tuple(tuple(obstacle) for obstacle in data.get("obstacles", ())),
        )


def make_se2_task_from_map(
    map_config: SE2PianoMap,
    *,
    rotation_weight: float = 1.0,
    estimator_rotation_weight: float = 1.0,
    name: str | None = None,
) -> Task:
    """Build a planner task from a saved or constructed :class:`SE2PianoMap`."""
    space = map_config.make_space()
    return Task(
        name=name or map_config.name,
        space=space,
        objective=SE2PianoObjective(
            space,
            rotation_weight=rotation_weight,
            estimator_rotation_weight=estimator_rotation_weight,
        ),
        start=np.asarray(map_config.start, dtype=float),
        goal=np.asarray(map_config.goal, dtype=float),
        meta={
            "description": "rigid rectangle in an editable SE(2) arena",
            "map": map_config.to_dict(),
        },
    )


def make_se2_task(
    *,
    name: str = "se2-piano",
    width: float = 1.2,
    height: float = 0.6,
    obstacles: tuple[tuple[float, float, float, float], ...] = ((0.0, -4.0, 4.0, 0.0),),
    start: tuple[float, float, float] = (-2.5, -2.5, 0.0),
    goal: tuple[float, float, float] = (2.5, 2.5, 0.0),
    rotation_weight: float = 1.0,
    estimator_rotation_weight: float = 1.0,
) -> Task:
    """Build the legacy L-corridor task, now through the editable-map API."""
    map_config = SE2PianoMap(
        name=name,
        low=(-4.0, -4.0),
        high=(4.0, 4.0),
        width=width,
        height=height,
        start=start,
        goal=goal,
        obstacles=obstacles,
    )
    return make_se2_task_from_map(
        map_config,
        rotation_weight=rotation_weight,
        estimator_rotation_weight=estimator_rotation_weight,
    )


def save_se2_map(
    map_config: SE2PianoMap,
    name: str | None = None,
    *,
    directory: str | Path | None = None,
) -> Path:
    """Write a piano map to ``data/piano/<name>/map.json`` and return its directory."""
    return save_map_payload(
        map_config.to_dict(),
        name or map_config.name,
        directory=directory if directory is not None else DEFAULT_PIANO_MAP_DIR,
    )


def load_se2_map(
    source: str | Path,
    *,
    directory: str | Path | None = None,
) -> SE2PianoMap:
    """Load a piano map from a directory, ``map.json``, legacy JSON, or short name."""
    data = load_map_payload(
        source, directory=directory if directory is not None else DEFAULT_PIANO_MAP_DIR
    )
    return SE2PianoMap.from_dict(data)
