"""7-DoF Panda task on a MotionBenchMaker scene.

The smoke test deliberately uses the same `Space`/`Objective`/`Task` interface
as the 2-D tasks. The only difference is the backend: joint-space Euclidean
metric, linear interpolation, and sphere-vs-primitive collision from the
spherized URDF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from planbench.core.objective import PathLengthObjective
from planbench.core.space import EuclideanSpace, State
from planbench.core.task import Task
from planbench.envs.mbm.primitives import Primitive, load_request, load_scene, problem_paths
from planbench.envs.mbm.urdf import PandaModel, load_panda_urdf

DATA_DIR = Path(__file__).resolve().parents[4] / "data" / "mbm" / "panda"
PROBLEMS = (
    "table_pick",
    "table_under_pick",
    "box",
    "bookshelf_small",
    "bookshelf_tall",
    "bookshelf_thin",
    "cage",
)


class MBMSpace(EuclideanSpace):
    """Panda joint space (7 DoF) with primitive-obstacle collision checking."""

    name = "mbm-panda"

    def __init__(
        self,
        model: PandaModel,
        primitives: list[Primitive],
        *,
        problem: str = "",
        index: int = 0,
        motion_resolution: float = 0.06,
    ) -> None:
        super().__init__(model.low, model.high)
        self.model = model
        self.primitives = primitives
        self.problem = problem
        self.index = int(index)
        self.motion_resolution = float(motion_resolution)

    def is_valid(self, q: State) -> bool:
        if not self.contains(q):
            return False
        centers, radii = self.model.spheres(q)
        for primitive in self.primitives:
            # A sphere collides when its centre is closer to the primitive than
            # its radius. All spheres of the robot are checked at once.
            if np.any(primitive.signed_distance(centers) < radii - 1e-9):
                return False
        return True

    def clearance(self, q: State) -> float:
        centers, radii = self.model.spheres(q)
        best = np.inf
        for primitive in self.primitives:
            best = min(best, float(np.min(primitive.signed_distance(centers) - radii)))
        return best

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "problem": self.problem,
            "index": self.index,
            "joint_names": self.model.joint_names,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "motion_resolution": self.motion_resolution,
            "primitives": [p.config() for p in self.primitives],
        }


def make_mbm_task(
    problem: str = "table_pick",
    index: int = 1,
    *,
    data_dir: str | Path = DATA_DIR,
    name: str | None = None,
) -> Task:
    """Build one MotionBenchMaker planning task (single query).

    Run ``uv run python scripts/fetch_mbm.py`` first. The task is a 7-DoF
    joint-space problem with a path-length objective; start/goal come from the
    request YAML, obstacles from the scene YAML.
    """
    root = Path(data_dir)
    urdf = root / "panda_spherized.urdf"
    if not urdf.exists():
        raise FileNotFoundError(f"missing {urdf}; run `uv run python scripts/fetch_mbm.py` first")
    model = load_panda_urdf(urdf)
    scene_path, request_path = problem_paths(root / "problems", problem, index)
    primitives = load_scene(scene_path)
    start, goal = load_request(request_path, model.joint_names)
    space = MBMSpace(model, primitives, problem=problem, index=index)
    return Task(
        name=name or f"mbm-{problem}-{index}",
        space=space,
        objective=PathLengthObjective(space),
        start=start,
        goal=goal,
        meta={
            "dataset": "MotionBenchMaker",
            "robot": "panda",
            "problem": problem,
            "index": int(index),
            "scene": scene_path.name,
            "request": request_path.name,
        },
    )
