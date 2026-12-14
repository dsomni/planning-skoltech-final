"""Minimal URDF parser and forward kinematics for the spherized Panda.

VAMP ships ``panda_spherized.urdf``, whose collision geometry is a set of
spheres -- one sphere per collision element. That makes the 7-DoF collision
check a pure sphere-vs-primitive test, so no mesh or FCL dependency is needed.
Only what the benchmark uses is parsed: revolute/fixed joints and sphere
collisions.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation


def _floats(text: str | None) -> NDArray[np.float64]:
    return np.zeros(3) if text is None else np.array([float(v) for v in text.split()])


def _origin(element: ET.Element | None) -> NDArray[np.float64]:
    """4x4 homogeneous transform from a URDF ``origin`` element."""
    transform = np.eye(4)
    if element is None:
        return transform
    xyz = _floats(element.get("xyz"))
    rpy = _floats(element.get("rpy"))
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def _axis_rotation(axis: NDArray[np.float64], angle: float) -> NDArray[np.float64]:
    rotation = np.eye(4)
    norm = float(np.linalg.norm(axis))
    if norm > 0:
        rotation[:3, :3] = Rotation.from_rotvec(axis / norm * angle).as_matrix()
    return rotation


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: NDArray[np.float64]
    axis: NDArray[np.float64]
    lower: float
    upper: float


@dataclass
class PandaModel:
    """Serial-chain manipulator with sphere collision geometry."""

    joints: list[Joint]
    root: str
    children: dict[str, list[Joint]] = field(default_factory=dict)
    sphere_links: list[str] = field(default_factory=list)
    sphere_centers: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 3)))
    sphere_radii: NDArray[np.float64] = field(default_factory=lambda: np.zeros(0))
    joint_names: list[str] = field(default_factory=list)

    @property
    def dim(self) -> int:
        return len(self.joint_names)

    @property
    def low(self) -> NDArray[np.float64]:
        table = {joint.name: joint for joint in self.joints}
        return np.array([table[name].lower for name in self.joint_names])

    @property
    def high(self) -> NDArray[np.float64]:
        table = {joint.name: joint for joint in self.joints}
        return np.array([table[name].upper for name in self.joint_names])

    def forward_kinematics(self, q: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """World transform of every link for configuration ``q``."""
        if len(q) != self.dim:
            raise ValueError(f"expected {self.dim} joint values, got {len(q)}")
        angles = {name: float(value) for name, value in zip(self.joint_names, q, strict=True)}
        poses = {self.root: np.eye(4)}
        queue = [self.root]
        while queue:
            link = queue.pop()
            for joint in self.children.get(link, []):
                motion = np.eye(4)
                if joint.kind in {"revolute", "continuous"}:
                    motion = _axis_rotation(joint.axis, angles.get(joint.name, 0.0))
                elif joint.kind == "prismatic":
                    motion = np.eye(4)
                    motion[:3, 3] = joint.axis * angles.get(joint.name, 0.0)
                poses[joint.child] = poses[link] @ joint.origin @ motion
                queue.append(joint.child)
        return poses

    def jacobian(self, q: NDArray[np.float64], link: str = "panda_link8") -> NDArray[np.float64]:
        """Geometric Jacobian of ``link`` in world coordinates, shape ``(6, dim)``.

        Rows 0-2 map joint rates to the world linear velocity of the link origin
        and rows 3-5 to its angular velocity. For a revolute joint the linear
        column is ``axis x (p_link - p_joint)`` and the angular column is
        ``axis``; prismatic joints contribute only a linear column along their
        axis. All transforms use the same forward-kinematics convention as
        :meth:`forward_kinematics`.
        """
        poses = self.forward_kinematics(q)
        if link not in poses:
            raise ValueError(f"unknown link {link!r}")
        endpoint = poses[link][:3, 3]
        joints = {joint.name: joint for joint in self.joints}
        result = np.zeros((6, self.dim), dtype=float)
        for column, name in enumerate(self.joint_names):
            joint = joints[name]
            parent = poses[joint.parent]
            # Joint frame in the world: parent pose times the fixed URDF origin.
            joint_pose = parent @ joint.origin
            axis = parent[:3, :3] @ joint.origin[:3, :3] @ joint.axis
            norm = float(np.linalg.norm(axis))
            if norm <= 0.0:
                continue
            axis = axis / norm
            if joint.kind in {"revolute", "continuous"}:
                result[:3, column] = np.cross(axis, endpoint - joint_pose[:3, 3])
                result[3:, column] = axis
            elif joint.kind == "prismatic":
                result[:3, column] = axis
        return result

    def spheres(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """World-frame sphere centres and radii for configuration ``q``."""
        poses = self.forward_kinematics(q)
        centers = np.empty_like(self.sphere_centers)
        for i, link in enumerate(self.sphere_links):
            transform = poses[link]
            centers[i] = transform[:3, :3] @ self.sphere_centers[i] + transform[:3, 3]
        return centers, self.sphere_radii


def load_panda_urdf(path: str | Path) -> PandaModel:
    """Parse the spherized Panda URDF."""
    root = ET.parse(path).getroot()
    joints: list[Joint] = []
    children: dict[str, list[Joint]] = {}
    parent_links = set()
    child_links = set()

    for element in root.findall("joint"):
        name = element.get("name", "")
        kind = element.get("type", "fixed")
        parent_element = element.find("parent")
        child_element = element.find("child")
        if parent_element is None or child_element is None:
            raise ValueError(f"joint {name!r} is missing a parent or child link")
        parent = parent_element.get("link")
        child = child_element.get("link")
        if parent is None or child is None:
            raise ValueError(f"joint {name!r} has an empty parent or child link")
        limit = element.find("limit")
        if limit is not None and kind in {"revolute", "prismatic"}:
            lower = float(limit.get("lower", 0.0))
            upper = float(limit.get("upper", 0.0))
        elif kind == "continuous":
            lower, upper = -np.pi, np.pi
        else:
            lower, upper = 0.0, 0.0
        axis_element = element.find("axis")
        axis = _floats(axis_element.get("xyz") if axis_element is not None else None)
        joint = Joint(
            name=name,
            kind=kind,
            parent=parent,
            child=child,
            origin=_origin(element.find("origin")),
            axis=axis,
            lower=lower,
            upper=upper,
        )
        joints.append(joint)
        children.setdefault(parent, []).append(joint)
        parent_links.add(parent)
        child_links.add(child)

    roots = parent_links - child_links
    if len(roots) != 1:
        raise ValueError(f"expected one URDF root link, found {sorted(roots)}")
    model = PandaModel(joints=joints, root=roots.pop(), children=children)

    # Arm joints are the revolute joints named panda_joint1..7; the order is the
    # order used by the MotionBenchMaker request files.
    model.joint_names = [
        joint.name
        for joint in sorted(joints, key=lambda j: j.name)
        if joint.kind == "revolute" and joint.name.startswith("panda_joint")
    ]
    if len(model.joint_names) != 7:
        raise ValueError(f"expected 7 arm joints, found {model.joint_names}")

    sphere_links, centers, radii = [], [], []
    for link in root.findall("link"):
        link_name = link.get("name", "")
        for collision in link.findall("collision"):
            geometry = collision.find("geometry")
            if geometry is None or len(geometry) == 0:
                continue
            shape = geometry[0]
            if shape.tag != "sphere":
                raise ValueError(f"unsupported collision geometry {shape.tag!r} on {link_name}")
            origin = _origin(collision.find("origin"))
            sphere_links.append(link_name)
            centers.append(origin[:3, 3])
            radii.append(float(shape.get("radius", 0.0)))
    model.sphere_links = sphere_links
    model.sphere_centers = np.asarray(centers, dtype=float)
    model.sphere_radii = np.asarray(radii, dtype=float)
    return model
