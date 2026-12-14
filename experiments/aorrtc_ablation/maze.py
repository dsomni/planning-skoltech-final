"""The maze of Notebooks 1 and 2: a ball between walls.

Layout, start and goal are those of `PointMaze_UMaze-v3` (Gymnasium-Robotics) with seed 11, written down as numbers
so that the package is not needed. The space is the team's former `planbench.envs.maze`.
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from planbench.core.objective import PathLengthObjective
from planbench.core.space import EuclideanSpace
from planbench.core.task import Task

LAYOUT = np.array([[1, 1, 1, 1, 1], [1, 0, 0, 0, 1], [1, 1, 1, 0, 1], [1, 0, 0, 0, 1], [1, 1, 1, 1, 1]])  # 1 is a wall
START = (-1.176036957711272, -0.7858944885198152)
GOAL = (-1.0003610687799425, 1.0507491788116787)


class MazeSpace(EuclideanSpace):
    """Planar maze. Every wall cell is a 1 x 1 square, and the ball must keep its radius away from it."""

    name = "maze-point"

    def __init__(self, layout, radius=0.1):
        """
        Args:
            layout (np.ndarray): 1 for a wall and 0 for a free cell, shape (rows, columns).
            radius (float, optional): Radius of the ball. Defaults to 0.1.
        """
        rows, columns = layout.shape
        super().__init__(np.array([-columns / 2, -rows / 2]), np.array([columns / 2, rows / 2]))
        self.radius, self.motion_resolution = radius, 0.05
        centres = [(column - (columns - 1) / 2, (rows - 1) / 2 - row) for row, column in np.argwhere(layout)]
        self.walls = np.array([[x - 0.5, y - 0.5, x + 0.5, y + 0.5] for x, y in centres])

    def is_valid(self, q):
        """Inside the map and at least `radius` away from every wall."""
        return self.contains(q) and all(
            np.hypot(max(x0 - q[0], 0.0, q[0] - x1), max(y0 - q[1], 0.0, q[1] - y1)) >= self.radius for x0, y0, x1, y1 in self.walls)

    def draw_background(self, ax):
        """Called by the team's `plot_task`."""
        for x0, y0, x1, y1 in self.walls:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="0.35", edgecolor="0.2", zorder=3))
        ax.set(xlim=(self.low[0], self.high[0]), ylim=(self.low[1], self.high[1]), aspect="equal", xlabel="x", ylabel="y")

    def draw_state(self, ax, q, **kwargs):
        """Called by the team's `plot_task`."""
        ax.plot(q[0], q[1], "o", zorder=6, **kwargs)


def make_maze_task():
    """The maze as a planning task with path length as cost."""
    space = MazeSpace(LAYOUT)
    return Task(name="maze-umaze-v3-seed11", space=space, objective=PathLengthObjective(space), start=np.array(START), goal=np.array(GOAL))
