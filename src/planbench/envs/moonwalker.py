"""2-D point robot on a Gaussian height field (the terrain-cost proposal).

The configuration is the horizontal position ``q = (x, y)``. The robot sees the
surface through the objective, not through the configuration space: nearest
neighbours use planar distance, while edge costs integrate the lifted segment.
The flat control (``amplitude=0``) turns the task into ordinary 2-D Euclidean
planning, which is the bridge used to compare against OMPL.

A height field is a sum of rotated, anisotropic Gaussian hills. The legacy
single-hill constructor (center at the origin, no rotation) is preserved for
the original benchmark; maps for the construction notebook are passed as
:class:`MoonwalkerMap` objects and can be saved as JSON.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.objective import PathLengthObjective, TerrainObjective
from planbench.core.space import EuclideanSpace, State
from planbench.core.task import Task

_REPO = Path(__file__).resolve().parents[3]
DEFAULT_MOONWALKER_MAP_DIR = _REPO / "data" / "moonwalker"
_MAP_FORMAT = "planbench.moonwalker.map.v1"


@dataclass(frozen=True)
class Hill:
    """One rotated, anisotropic Gaussian hill.

    ``width_x`` and ``width_y`` are the e-folding scales along the hill's
    principal axes. A smaller width makes that axis steeper. ``rotation`` is the
    counter-clockwise angle of the principal ``x`` axis, in radians. Negative
    heights are allowed (they make a valley with the same slope magnitude).
    """

    center: tuple[float, float]
    height: float
    width_x: float
    width_y: float
    rotation: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "center", (float(self.center[0]), float(self.center[1])))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "width_x", float(self.width_x))
        object.__setattr__(self, "width_y", float(self.width_y))
        object.__setattr__(self, "rotation", float(self.rotation))
        if not all(
            math.isfinite(value)
            for value in (self.height, self.width_x, self.width_y, self.rotation)
        ):
            raise ValueError("hill height, widths, and rotation must be finite")
        if not all(math.isfinite(value) for value in self.center):
            raise ValueError("hill center must be finite")
        if self.width_x <= 0.0 or self.width_y <= 0.0:
            raise ValueError("hill widths must be positive")

    def _rotated(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[Any, Any]:
        """Coordinates in the hill's principal frame and its unit vectors."""
        dx = np.asarray(x, dtype=float) - self.center[0]
        dy = np.asarray(y, dtype=float) - self.center[1]
        cosine = math.cos(self.rotation)
        sine = math.sin(self.rotation)
        u = cosine * dx + sine * dy
        v = -sine * dx + cosine * dy
        return u, v

    def evaluate(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Height ``A exp(-(u/wx)^2 - (v/wy)^2)`` at the given points."""
        u, v = self._rotated(x, y)
        return self.height * np.exp(-((u / self.width_x) ** 2) - (v / self.width_y) ** 2)

    def gradient(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Analytic gradient with respect to the world coordinates."""
        u, v = self._rotated(x, y)
        value = self.evaluate(x, y)
        cosine = math.cos(self.rotation)
        sine = math.sin(self.rotation)
        # dH/dq = -2H[(u/wx^2) grad(u) + (v/wy^2) grad(v)].
        common_u = u / self.width_x**2
        common_v = v / self.width_y**2
        gx = -2.0 * value * (common_u * cosine - common_v * sine)
        gy = -2.0 * value * (common_u * sine + common_v * cosine)
        return gx, gy

    def to_dict(self) -> dict[str, Any]:
        return {
            "center": [self.center[0], self.center[1]],
            "height": self.height,
            "width_x": self.width_x,
            "width_y": self.width_y,
            "rotation": self.rotation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Hill:
        return cls(
            center=tuple(data["center"]),
            height=float(data["height"]),
            width_x=float(data["width_x"]),
            width_y=float(data["width_y"]),
            rotation=float(data.get("rotation", 0.0)),
        )


@dataclass(frozen=True)
class MoonwalkerMap:
    """Complete editable Moonwalker map and query.

    The terrain is the sum of ``hills``; the query is ``start`` to ``goal``.
    Obstacles are circles ``(x, y, radius)`` in plan view. The class can be
    serialized to JSON and converted to a planner :class:`Task`.
    """

    name: str = "moonwalker-map"
    low: tuple[float, float] = (0.0, 0.0)
    high: tuple[float, float] = (10.0, 10.0)
    start: tuple[float, float] = (0.5, 0.5)
    goal: tuple[float, float] = (9.5, 9.5)
    hills: tuple[Hill, ...] = ()
    obstacles: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name).strip())
        if not self.name:
            raise ValueError("map name must be non-empty")
        object.__setattr__(self, "low", (float(self.low[0]), float(self.low[1])))
        object.__setattr__(self, "high", (float(self.high[0]), float(self.high[1])))
        object.__setattr__(self, "start", (float(self.start[0]), float(self.start[1])))
        object.__setattr__(self, "goal", (float(self.goal[0]), float(self.goal[1])))
        if not all(
            math.isfinite(value) for value in (*self.low, *self.high, *self.start, *self.goal)
        ):
            raise ValueError("map bounds and query must be finite")
        if self.low[0] >= self.high[0] or self.low[1] >= self.high[1]:
            raise ValueError("map bounds must have positive width and height")
        for label, q in (("start", self.start), ("goal", self.goal)):
            if not (self.low[0] <= q[0] <= self.high[0] and self.low[1] <= q[1] <= self.high[1]):
                raise ValueError(f"{label} must lie inside the map bounds")
        object.__setattr__(self, "hills", tuple(self.hills))
        if not all(isinstance(hill, Hill) for hill in self.hills):
            raise TypeError("hills must be Hill instances")
        object.__setattr__(
            self,
            "obstacles",
            tuple((float(cx), float(cy), float(radius)) for cx, cy, radius in self.obstacles),
        )
        for obstacle in self.obstacles:
            if not all(math.isfinite(value) for value in obstacle):
                raise ValueError("obstacle centers and radii must be finite")
            if obstacle[2] <= 0.0:
                raise ValueError("obstacle radii must be positive")
            for label, q in (("start", self.start), ("goal", self.goal)):
                if math.hypot(q[0] - obstacle[0], q[1] - obstacle[1]) <= obstacle[2]:
                    raise ValueError(f"{label} lies inside an obstacle")

    def make_space(self) -> MoonwalkerSpace:
        """Build the matching configuration space."""
        return MoonwalkerSpace(
            low=self.low,
            high=self.high,
            obstacles=self.obstacles,
            hills=self.hills,
            amplitude=0.0,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": _MAP_FORMAT,
            "name": self.name,
            "low": list(self.low),
            "high": list(self.high),
            "start": list(self.start),
            "goal": list(self.goal),
            "hills": [hill.to_dict() for hill in self.hills],
            "obstacles": [list(obstacle) for obstacle in self.obstacles],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoonwalkerMap:
        format_name = data.get("format")
        if format_name is not None and format_name != _MAP_FORMAT:
            raise ValueError(f"unsupported Moonwalker map format {format_name!r}")
        return cls(
            name=str(data.get("name", "moonwalker-map")),
            low=tuple(data.get("low", (0.0, 0.0))),
            high=tuple(data.get("high", (10.0, 10.0))),
            start=tuple(data.get("start", (0.5, 0.5))),
            goal=tuple(data.get("goal", (9.5, 9.5))),
            hills=tuple(Hill.from_dict(hill) for hill in data.get("hills", ())),
            obstacles=tuple(tuple(obstacle) for obstacle in data.get("obstacles", ())),
        )


@dataclass
class MoonwalkerTask(Task):
    """Moonwalker task with its environment-specific path renderers.

    The base :class:`Task` methods provide generic 2-D rendering. Moonwalker
    overrides them so the notebook can ask the task object for its heatmap
    figure, animation, and 3-D surface without passing plotting callbacks.
    """

    map_config: MoonwalkerMap | None = None

    def plot_path(
        self, path: NDArray[np.float64], *, title: str | None = None, **kwargs: Any
    ) -> Any:
        if self.map_config is None:
            return super().plot_path(path, title=title, **kwargs)
        from planbench.viz.moonwalker import plot_moonwalker_map

        kwargs.setdefault("resolution", 300)
        return plot_moonwalker_map(self.map_config, path=path, title=title, **kwargs)

    def animate_path(
        self,
        path: NDArray[np.float64],
        filename: str | Path | None = None,
        *,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        if self.map_config is None:
            return super().animate_path(path, filename, title=title, **kwargs)
        from planbench.viz.moonwalker import animate_moonwalker_path

        kwargs.setdefault("resolution", 220)
        kwargs.setdefault("dpi", 65)
        kwargs.setdefault("max_frames", 30)
        return animate_moonwalker_path(
            self.map_config,
            path,
            filename,
            title=title,
            **kwargs,
        )

    def plot_path_3d(
        self,
        path: NDArray[np.float64],
        *,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any | None:
        if self.map_config is None:
            return None
        from planbench.viz.moonwalker import plot_moonwalker_3d

        kwargs.setdefault("resolution", 70)
        return plot_moonwalker_3d(self.map_config, path=path, title=title, **kwargs)


class MoonwalkerSpace(EuclideanSpace):
    """Bounded plane with Gaussian hills and circular obstacles."""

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
        hills: Sequence[Hill] | None = None,
    ) -> None:
        super().__init__(np.asarray(low, dtype=float), np.asarray(high, dtype=float))
        # ``hills is None`` is the original single-hill benchmark constructor.
        # Keep its config serialization unchanged so old run identities remain
        # stable; explicit hills use the newer map format.
        self._legacy = hills is None
        self.amplitude = float(amplitude)
        self.sigma_x = float(sigma_x)
        self.sigma_y = float(sigma_y)
        if hills is None:
            self.hills = (
                ()
                if self.amplitude == 0.0
                else (Hill((0.0, 0.0), self.amplitude, self.sigma_x, self.sigma_y, 0.0),)
            )
        else:
            self.hills = tuple(hills)
        self.obstacles = tuple((float(cx), float(cy), float(r)) for cx, cy, r in obstacles)
        self.motion_resolution = 0.05

    # ---------------------------------------------------------------- surface
    def height(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sum of all hill heights at ``(x, y)``."""
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
        result = np.zeros(np.broadcast(x_array, y_array).shape, dtype=float)
        for hill in self.hills:
            result = result + hill.evaluate(x_array, y_array)
        return result

    def gradient(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Analytic gradient of the summed height field."""
        x_array = np.asarray(x, dtype=float)
        y_array = np.asarray(y, dtype=float)
        gx = np.zeros(np.broadcast(x_array, y_array).shape, dtype=float)
        gy = np.zeros_like(gx)
        for hill in self.hills:
            hill_gx, hill_gy = hill.gradient(x_array, y_array)
            gx = gx + hill_gx
            gy = gy + hill_gy
        return gx, gy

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
        if self._legacy:
            return {
                "name": self.name,
                "amplitude": self.amplitude,
                "sigma_x": self.sigma_x,
                "sigma_y": self.sigma_y,
                "low": self.low.tolist(),
                "high": self.high.tolist(),
                "obstacles": [list(o) for o in self.obstacles],
            }
        return {
            "name": self.name,
            "format": _MAP_FORMAT,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "hills": [hill.to_dict() for hill in self.hills],
            "obstacles": [list(o) for o in self.obstacles],
        }


def _moonwalker_objective(
    space: MoonwalkerSpace,
    objective: str,
    quadrature_nodes: int,
    label: str,
) -> Any:
    if objective == "path_length":
        # Control baseline: the planner sees planar distance and is scored by
        # the same objective, while the notebook can rescore its path with the
        # terrain objective to show the cost of ignoring the surface.
        return PathLengthObjective(space)
    if objective == "terrain":
        return TerrainObjective(
            space,
            space.height,
            space.gradient,
            quadrature_nodes=quadrature_nodes,
            label=label,
        )
    raise ValueError(f"unknown moonwalker objective {objective!r}")


def make_moonwalker_task(
    *,
    flat: bool = False,
    obstacles: tuple[tuple[float, float, float], ...] = (),
    quadrature_nodes: int = 64,
    objective: str = "terrain",
    name: str | None = None,
) -> MoonwalkerTask:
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
    terrain = "flat" if flat else "hill"
    task_name = name or f"moonwalker-{terrain}-{objective}"
    start = np.array([-4.0, 0.0])
    goal = np.array([4.0, 0.0])
    map_config = MoonwalkerMap(
        name=task_name,
        low=tuple(space.low),
        high=tuple(space.high),
        start=tuple(start),
        goal=tuple(goal),
        hills=space.hills,
        obstacles=space.obstacles,
    )
    return MoonwalkerTask(
        name=task_name,
        space=space,
        objective=_moonwalker_objective(
            space, objective, quadrature_nodes, label="flat" if flat else "hill"
        ),
        start=start,
        goal=goal,
        meta={"description": "point robot on a Gaussian height field", "flat": flat},
        map_config=map_config,
    )


def make_moonwalker_task_from_map(
    map_config: MoonwalkerMap,
    *,
    quadrature_nodes: int = 64,
    objective: str = "terrain",
    name: str | None = None,
) -> MoonwalkerTask:
    """Build a planner task from a saved/constructed :class:`MoonwalkerMap`."""
    space = map_config.make_space()
    return MoonwalkerTask(
        name=name or map_config.name,
        space=space,
        objective=_moonwalker_objective(space, objective, quadrature_nodes, label=map_config.name),
        start=np.asarray(map_config.start, dtype=float),
        goal=np.asarray(map_config.goal, dtype=float),
        meta={
            "description": "point robot on a user-defined Moonwalker height field",
            "map": map_config.to_dict(),
        },
        map_config=map_config,
    )


def save_moonwalker_map(
    map_config: MoonwalkerMap,
    name: str | None = None,
    *,
    directory: str | Path | None = None,
) -> Path:
    """Write a map to ``data/moonwalker/<name>/map.json``.

    Returns the map directory so callers can place the companion ``2d.png`` and
    ``3d.html`` files next to the configuration.
    """
    stem = name or map_config.name
    if stem.endswith(".json"):
        stem = stem[:-5]
    if not stem or Path(stem).name != stem:
        raise ValueError("map name must be a plain filename stem")
    directory_path = Path(directory) if directory is not None else DEFAULT_MOONWALKER_MAP_DIR
    map_dir = directory_path / stem
    map_dir.mkdir(parents=True, exist_ok=True)
    payload = map_config.to_dict()
    payload["name"] = stem
    (map_dir / "map.json").write_text(json.dumps(payload, indent=2) + "\n")
    return map_dir


def _resolve_moonwalker_map_path(
    source: str | Path,
    directory: str | Path | None,
) -> Path:
    """Resolve a map directory, ``map.json``, legacy flat JSON, or short name."""
    source_path = Path(source)
    directory_path = Path(directory) if directory is not None else DEFAULT_MOONWALKER_MAP_DIR

    if source_path.exists():
        return source_path / "map.json" if source_path.is_dir() else source_path

    if source_path.suffix == ".json":
        # A legacy flat file that has since been migrated to the directory
        # layout: fall back to <name>/map.json when the flat file is gone.
        migrated = directory_path / source_path.stem / "map.json"
        if migrated.exists():
            return migrated
        return source_path

    new_layout = directory_path / source_path.name / "map.json"
    if new_layout.exists():
        return new_layout
    legacy_layout = directory_path / f"{source_path.name}.json"
    return legacy_layout


def load_moonwalker_map(
    source: str | Path,
    *,
    directory: str | Path | None = None,
) -> MoonwalkerMap:
    """Load a map from a directory, ``map.json``, legacy JSON, or a short name."""
    source_path = _resolve_moonwalker_map_path(source, directory)
    data = json.loads(source_path.read_text())
    return MoonwalkerMap.from_dict(data)
