"""PointMaze task from Gymnasium-Robotics.

The environment is used as a map and query provider: a fixed seed gives a fixed
start, the maze layout is fixed per environment id, and the point-mass dynamics
are deliberately ignored. Planning is therefore geometric, exactly like the
other tasks, and runs through the same `Space` interface.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.objective import PathLengthObjective
from planbench.core.space import EuclideanSpace, State
from planbench.core.task import Task


def _point_segment_distance(points: NDArray[np.float64], rect: NDArray[np.float64]) -> float:
    """Distance from a single 2-D point to an axis-aligned rectangle."""
    x, y = float(points[0]), float(points[1])
    xmin, ymin, xmax, ymax = (float(v) for v in rect)
    dx = max(xmin - x, 0.0, x - xmax)
    dy = max(ymin - y, 0.0, y - ymax)
    return float(np.hypot(dx, dy))


class MazeSpace(EuclideanSpace):
    """Planar maze with wall cells inflated by the point-robot radius."""

    name = "maze-point"

    def __init__(
        self,
        maze_map: NDArray[np.int_],
        *,
        radius: float = 0.1,
        env_id: str = "PointMaze_UMaze-v3",
        seed: int = 0,
        goal: NDArray[np.float64] | None = None,
    ) -> None:
        maze = np.asarray(maze_map, dtype=int)
        rows, cols = maze.shape
        # World coordinates: cell (row, col) centre is
        # (col - (cols-1)/2, (rows-1)/2 - row); the outer boundary is at
        # +/- n/2 because each cell is one unit wide.
        self.maze = maze
        self.env_id = env_id
        self.seed = int(seed)
        self.radius = float(radius)
        self.goal_position = None if goal is None else np.asarray(goal, dtype=float)
        low = np.array([-cols / 2.0, -rows / 2.0])
        high = np.array([cols / 2.0, rows / 2.0])
        super().__init__(low, high)
        self.motion_resolution = 0.05

        walls = []
        for row in range(rows):
            for col in range(cols):
                if maze[row, col]:
                    cx = col - (cols - 1) / 2.0
                    cy = (rows - 1) / 2.0 - row
                    walls.append([cx - 0.5, cy - 0.5, cx + 0.5, cy + 0.5])
        self.walls = np.asarray(walls, dtype=float)

    def is_valid(self, q: State) -> bool:
        if not self.contains(q):
            return False
        return all(_point_segment_distance(q, wall) >= self.radius for wall in self.walls)

    def clearance(self, q: State) -> float:
        wall_distance = min(_point_segment_distance(q, wall) for wall in self.walls)
        boundary = min(
            q[0] - self.low[0], self.high[0] - q[0], q[1] - self.low[1], self.high[1] - q[1]
        )
        return float(min(wall_distance - self.radius, boundary))

    def draw_background(self, ax: Any) -> None:
        from matplotlib.patches import Rectangle

        for wall in self.walls:
            ax.add_patch(
                Rectangle(
                    (wall[0], wall[1]),
                    wall[2] - wall[0],
                    wall[3] - wall[1],
                    facecolor="0.35",
                    edgecolor="0.2",
                    zorder=3,
                )
            )
        ax.set_xlim(self.low[0], self.high[0])
        ax.set_ylim(self.low[1], self.high[1])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    def draw_state(self, ax: Any, q: State, **kwargs: Any) -> None:
        ax.plot(q[0], q[1], "o", zorder=6, **kwargs)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "env_id": self.env_id,
            "seed": self.seed,
            "radius": self.radius,
            "maze": self.maze.tolist(),
            "goal": None if self.goal_position is None else self.goal_position.tolist(),
        }


def make_point_maze_task(
    env_id: str = "PointMaze_UMaze-v3",
    *,
    seed: int = 0,
    name: str | None = None,
) -> Task:
    """Build a fixed-seed PointMaze planning task.

    Requires the optional ``gym`` extra (``uv sync --extra gym``). The MuJoCo
    model is only used to place the point mass and to read the maze; ``step`` is
    never called, so this is a kinematic planning problem on the maze geometry.
    """
    try:
        import gymnasium as gym
        import gymnasium_robotics
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "PointMaze requires the optional gym extra: `uv sync --extra gym`"
        ) from exc

    gym.register_envs(gymnasium_robotics)
    env = gym.make(env_id)
    obs, _ = env.reset(seed=seed)
    unwrapped: Any = env.unwrapped
    start = np.asarray(obs["observation"][:2], dtype=float)
    goal = np.asarray(unwrapped.goal, dtype=float)
    maze_map = np.asarray(unwrapped.maze.maze_map, dtype=int)

    # The point mass is the "particle_geom" sphere in the MuJoCo model; its
    # radius is the robot radius used to inflate the wall cells.
    radius = 0.1
    point_env = unwrapped.point_env
    for i in range(point_env.model.ngeom):
        if point_env.model.geom(i).name == "particle_geom":
            radius = float(point_env.model.geom_size[i][0])
            break
    env.close()

    space = MazeSpace(maze_map, radius=radius, env_id=env_id, seed=seed, goal=goal)
    task = Task(
        name=name or f"maze-{env_id.split('_')[1].lower()}-seed{seed}",
        space=space,
        objective=PathLengthObjective(space),
        start=start,
        goal=goal,
        meta={"env_id": env_id, "seed": seed, "note": "kinematic map; dynamics ignored"},
    )
    return task
