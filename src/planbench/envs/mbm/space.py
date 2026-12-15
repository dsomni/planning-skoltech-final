"""7-DoF Panda task on a MotionBenchMaker scene.

The Panda task deliberately uses the same `Space`/`Objective`/`Task` interface
as the 2-D tasks. The backend is joint-space Euclidean geometry, linear
interpolation, and sphere-vs-primitive collision from the spherized URDF.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.space import EuclideanSpace, State
from planbench.core.task import Task
from planbench.envs.mbm.objective import make_mbm_objective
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


@dataclass
class MBMTask(Task):
    """Panda task whose 3-D path view is owned by the task interface."""

    def plot_path_3d(
        self,
        path: NDArray[np.float64],
        *,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any | None:
        from planbench.viz.scene3d import plot_mbm_task

        return plot_mbm_task(self, path, title=title, **kwargs)


def make_mbm_task(
    problem: str = "table_pick",
    index: int = 1,
    *,
    data_dir: str | Path = DATA_DIR,
    name: str | None = None,
    true_cost: str = "path_length",
    estimator: str | None = None,
    rotation_weight: float = 1.0,
    joint_weights: Any = None,
    quadrature_nodes: int = 16,
    link: str = "panda_link8",
) -> MBMTask:
    """Build one MotionBenchMaker planning task (single query).

    Run ``uv run python scripts/fetch_mbm.py`` first. Start/goal come from the
    request YAML and obstacles from the scene YAML. The default is the original
    joint-space path-length objective, matching the published MotionBenchMaker
    experiments. ``true_cost``, ``estimator``, and the weight parameters select
    the experimental Panda objectives described in
    :func:`planbench.envs.mbm.objective.make_mbm_objective`.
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
    return MBMTask(
        name=name or f"mbm-{problem}-{index}",
        space=space,
        objective=make_mbm_objective(
            space,
            true_cost=true_cost,
            estimator=estimator,
            rotation_weight=rotation_weight,
            joint_weights=joint_weights,
            quadrature_nodes=quadrature_nodes,
            link=link,
        ),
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
