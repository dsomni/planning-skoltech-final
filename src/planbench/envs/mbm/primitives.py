"""Primitive geometry and scene/request loading for the Panda benchmark.

The MotionBenchMaker scenes describe their obstacles as boxes, cylinders, and
spheres with a pose each. For a sphere-collision robot the exact collision test
is therefore a point-to-primitive signed distance, which we implement
analytically. Meshes are rejected explicitly: the Panda backend uses only the
primitive obstacle scenes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class Primitive:
    kind: str
    dimensions: tuple[float, ...]
    rotation: NDArray[np.float64]  # world <- local
    translation: NDArray[np.float64]

    def signed_distance(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Signed distance from world points to the primitive surface.

        Positive outside, negative inside. For a sphere robot of radius r the
        pair collides iff ``signed_distance < r``.
        """
        # world = R @ local + t  =>  local = R.T @ (world - t)
        local = (points - self.translation) @ self.rotation
        if self.kind == "box":
            half = 0.5 * np.asarray(self.dimensions, dtype=float)
            q = np.abs(local) - half
            outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
            inside = np.minimum(np.max(q, axis=1), 0.0)
            return outside + inside
        if self.kind == "cylinder":
            # MotionBenchMaker stores cylinders as [length, radius], axis along local z.
            length, radius = (float(v) for v in self.dimensions[:2])
            radial = np.hypot(local[:, 0], local[:, 1]) - radius
            axial = np.abs(local[:, 2]) - 0.5 * length
            outside = np.hypot(np.maximum(radial, 0.0), np.maximum(axial, 0.0))
            inside = np.minimum(np.maximum(radial, axial), 0.0)
            return outside + inside
        if self.kind == "sphere":
            return np.linalg.norm(local, axis=1) - float(self.dimensions[0])
        raise ValueError(f"unsupported primitive {self.kind!r}")

    def config(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dimensions": [float(v) for v in self.dimensions],
            "translation": self.translation.tolist(),
            "rotation": self.rotation.tolist(),
        }


def load_scene(path: str | Path) -> list[Primitive]:
    """Load the primitive obstacles from a MoveIt scene YAML."""
    data = yaml.safe_load(Path(path).read_text())
    objects = (data or {}).get("world", {}).get("collision_objects", []) or []
    primitives: list[Primitive] = []
    for obj in objects:
        shapes = obj.get("primitives", []) or []
        poses = obj.get("primitive_poses", []) or []
        if len(shapes) != len(poses):
            raise ValueError(f"{path}: object {obj.get('id')} has mismatched shapes/poses")
        for shape, pose in zip(shapes, poses, strict=True):
            kind = shape["type"]
            if kind == "mesh":
                raise ValueError(f"{path}: mesh obstacles are not supported by the Panda backend")
            position = np.asarray(pose["position"], dtype=float)
            # MoveIt quaternions are [x, y, z, w].
            rotation = Rotation.from_quat(np.asarray(pose["orientation"], dtype=float)).as_matrix()
            primitives.append(
                Primitive(
                    kind=kind,
                    dimensions=tuple(float(v) for v in shape["dimensions"]),
                    rotation=rotation,
                    translation=position,
                )
            )
    return primitives


def load_request(
    path: str | Path, joint_names: list[str]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Extract start and first goal joint configuration, ordered by ``joint_names``."""
    data = yaml.safe_load(Path(path).read_text())
    start_state = data["start_state"]["joint_state"]
    start_lookup = dict(zip(start_state["name"], start_state["position"], strict=True))
    start = np.array([float(start_lookup[name]) for name in joint_names])

    constraints = data["goal_constraints"][0]["joint_constraints"]
    goal_lookup = {item["joint_name"]: item["position"] for item in constraints}
    goal = np.array([float(goal_lookup[name]) for name in joint_names])
    return start, goal


def problem_paths(problems_dir: str | Path, problem: str, index: int) -> tuple[Path, Path]:
    """Return ``(scene, request)`` files for a MotionBenchMaker problem index."""
    root = Path(problems_dir) / f"{problem}_panda"
    scene = root / f"scene{index:04d}.yaml"
    request = root / f"request{index:04d}.yaml"
    if not scene.exists() or not request.exists():
        raise FileNotFoundError(
            f"missing MBM files for {problem} index {index}: {scene}, {request}"
        )
    return scene, request
