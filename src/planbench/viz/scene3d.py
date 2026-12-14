"""3-D visualisation of MotionBenchMaker scenes (plotly).

The robot is drawn as its collision spheres (the same spheres used by the
planner), the scene as its primitives, and the path as a polyline. Plotly keeps
the notebook self-contained and avoids a headless OpenGL dependency.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from planbench.core.task import Task
from planbench.envs.mbm.primitives import Primitive


def _box_mesh(primitive: Primitive) -> tuple[np.ndarray, np.ndarray]:
    dx, dy, dz = (0.5 * float(v) for v in primitive.dimensions)
    vertices = np.array(
        [
            [-dx, -dy, -dz],
            [dx, -dy, -dz],
            [dx, dy, -dz],
            [-dx, dy, -dz],
            [-dx, -dy, dz],
            [dx, -dy, dz],
            [dx, dy, dz],
            [-dx, dy, dz],
        ]
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [1, 5, 6],
            [1, 6, 2],
            [2, 6, 7],
            [2, 7, 3],
            [3, 7, 4],
            [3, 4, 0],
        ]
    )
    return vertices, faces


def _cylinder_mesh(primitive: Primitive, segments: int = 24) -> tuple[np.ndarray, np.ndarray]:
    length, radius = (float(v) for v in primitive.dimensions[:2])
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    bottom = np.column_stack([ring, np.full(segments, -length / 2)])
    top = np.column_stack([ring, np.full(segments, length / 2)])
    vertices = np.vstack([bottom, top, [[0, 0, -length / 2], [0, 0, length / 2]]])
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces += [[i, j, segments + j], [i, segments + j, segments + i]]
        faces.append([2 * segments, j, i])
        faces.append([2 * segments + 1, segments + i, segments + j])
    return vertices, np.asarray(faces, dtype=int)


def _sphere_mesh(
    primitive: Primitive, n_theta: int = 16, n_phi: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    radius = float(primitive.dimensions[0])
    theta = np.linspace(0.0, np.pi, n_phi)
    phi = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    vertices = np.column_stack(
        [
            (radius * np.sin(tt) * np.cos(pp)).ravel(),
            (radius * np.sin(tt) * np.sin(pp)).ravel(),
            (radius * np.cos(tt)).ravel(),
        ]
    )
    faces = []
    for i in range(n_phi - 1):
        for j in range(n_theta):
            jj = (j + 1) % n_theta
            a, b = i * n_theta + j, i * n_theta + jj
            c, d = (i + 1) * n_theta + j, (i + 1) * n_theta + jj
            faces += [[a, b, d], [a, d, c]]
    return vertices, np.asarray(faces, dtype=int)


def _mesh(primitive: Primitive) -> tuple[np.ndarray, np.ndarray] | None:
    if primitive.kind == "box":
        local, faces = _box_mesh(primitive)
    elif primitive.kind == "cylinder":
        local, faces = _cylinder_mesh(primitive)
    elif primitive.kind == "sphere":
        local, faces = _sphere_mesh(primitive)
    else:
        return None
    world = local @ primitive.rotation.T + primitive.translation
    return world, faces


def plot_mbm_task(
    task: Task,
    path: np.ndarray | None = None,
    *,
    title: str | None = None,
    max_snapshots: int = 8,
) -> Any:
    """Build an interactive plotly figure of the scene, start/goal, and path."""
    import plotly.graph_objects as go

    space: Any = task.space
    figure = go.Figure()

    for index, primitive in enumerate(space.primitives):
        mesh = _mesh(primitive)
        if mesh is None:
            continue
        vertices, faces = mesh
        figure.add_trace(
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                color="rgb(140,140,140)",
                opacity=0.55,
                flatshading=True,
                name=f"object {index}",
                showlegend=False,
            )
        )

    def robot_trace(q: np.ndarray, name: str, color: str, opacity: float = 1.0) -> Any:
        centers, _ = space.model.spheres(q)
        return go.Scatter3d(
            x=centers[:, 0],
            y=centers[:, 1],
            z=centers[:, 2],
            mode="markers",
            marker=dict(size=4.5, color=color, opacity=opacity),
            name=name,
            showlegend=True,
        )

    figure.add_trace(robot_trace(task.start, "start", "green"))
    figure.add_trace(robot_trace(task.goal, "goal", "red"))

    if path is not None and len(path) >= 2:
        figure.add_trace(
            go.Scatter3d(
                x=path[:, 0],
                y=path[:, 1],
                z=path[:, 2],
                mode="lines",
                line=dict(color="royalblue", width=5),
                name="path",
            )
        )
        stride = max(1, len(path) // max_snapshots)
        for idx in range(0, len(path), stride):
            if idx in {0, len(path) - 1}:
                continue
            figure.add_trace(robot_trace(path[idx], f"path {idx}", "orange", opacity=0.25))

    figure.update_layout(
        title=title or task.name,
        scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=True,
        legend=dict(font=dict(size=9)),
    )
    return figure
