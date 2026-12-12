"""Fixed, predeclared development and held-out queries for cost-bound experiments.

Each split contains three distinct queries per environment. Planner seeds never
affect the query. The two optional backends only load their inputs on demand.
"""

from __future__ import annotations

from copy import deepcopy
from functools import cache

from planbench.core.task import Task
from planbench.envs.maze import make_point_maze_task
from planbench.envs.moonwalker import make_moonwalker_task
from planbench.envs.se2_piano import make_se2_task

# Keep the Gaussian surface and endpoints constant. Vary circular obstructions
# on the flanks to change the cost of going around the hill in each direction.
_HILL = {
    "dev": ((), ((-1.6, 0.9, 0.65),), ((-1.7, -0.8, 0.65), (1.7, 0.8, 0.65))),
    "test": (
        ((1.2, -1.0, 0.75),),
        ((-1.4, 1.15, 0.8), (1.5, 1.0, 0.55)),
        ((-1.1, -1.2, 0.7), (0.9, 1.1, 0.8)),
    ),
}

# (rectangle width, height, inner-corner x, inner-corner y, initial angle,
# final angle). Angles in radians. The third pair crosses the angular seam.
_PIANO = {
    "dev": (
        (1.2, 0.6, 0.0, 0.0, 0.0, 0.0),
        (1.5, 0.6, -0.3, 0.2, 1.2, 0.0),
        (1.3, 0.7, -0.1, 0.4, 3.0, -3.0),
    ),
    "test": (
        (1.4, 0.5, -0.2, 0.3, 0.3, -0.4),
        (1.6, 0.65, -0.4, 0.1, 1.4, -0.2),
        (1.5, 0.7, -0.25, 0.45, -2.9, 3.05),
    ),
}

# These fixed U-maze resets require a detour around a wall. The development
# set includes reset 13 from the team's original PointMaze notebook.
_MAZE = {"dev": (13, 3, 11), "test": (14, 12, 23)}

# Restrict this study to scenes whose endpoints pass the local sphere model.
# The two splits share scene families but have disjoint request and scene IDs.
_PANDA = {
    "dev": (("box", 1), ("cage", 1), ("cage", 2)),
    "test": (("box", 2), ("cage", 3), ("cage", 4)),
}


@cache
def _template(environment: str, split: str, index: int) -> Task:
    name = f"relaxation-{environment}-{split}-{index}"
    if environment == "moonwalker":
        task = make_moonwalker_task(obstacles=_HILL[split][index], name=name)
    elif environment == "se2":
        width, height, x, y, start_angle, goal_angle = _PIANO[split][index]
        task = make_se2_task(
            name=name,
            width=width,
            height=height,
            obstacles=((x, -4.0, 4.0, y),),
            start=(-2.5, -2.5, start_angle),
            goal=(2.5, 2.5, goal_angle),
        )
    elif environment == "maze":
        task = make_point_maze_task(seed=_MAZE[split][index], name=name)
    elif environment == "panda":
        from planbench.envs.mbm import make_mbm_task

        problem, request = _PANDA[split][index]
        task = make_mbm_task(problem, request, name=name)
    else:
        raise ValueError(f"unknown environment {environment!r}")
    task.meta.update(environment=environment, split=split, query_index=index)
    return task


def make_query(environment: str, split: str, index: int) -> Task:
    """Return a fresh task for moonwalker, se2, maze or panda, split dev/test, index 0–2."""
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    if type(index) is not int or not 0 <= index < 3:
        raise ValueError("query index must be an integer from 0 to 2")
    # Cache Gym and URDF parsing, but isolate mutable counters and endpoint
    # arrays between runs. deepcopy preserves the shared space/objective link.
    return deepcopy(_template(environment, split, index))
