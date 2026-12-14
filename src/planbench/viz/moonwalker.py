"""Visualisation of editable Moonwalker maps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle

from planbench.core.path import densify_path
from planbench.envs.moonwalker import MoonwalkerMap
from planbench.viz.legend import place_legend_below


def plot_moonwalker_map(
    map_config: MoonwalkerMap,
    *,
    path: Any = None,
    path_label: str = "path",
    title: str | None = None,
    resolution: int = 400,
    cmap: str = "viridis",
    ax: Any = None,
    figsize: tuple[float, float] = (6.8, 5.6),
) -> Any:
    """Draw the height field as a heatmap, optionally over an explicit path.

    The heatmap evaluates the analytic height field on a dense grid; no contour
    lines are drawn. The colourbar reports height, and the legend is placed
    below the plotting area. ``path`` is an optional ``(n, 2)`` configuration
    path drawn above the heatmap and obstacles.
    """
    space = map_config.make_space()
    x = np.linspace(map_config.low[0], map_config.high[0], resolution)
    y = np.linspace(map_config.low[1], map_config.high[1], resolution)
    xx, yy = np.meshgrid(x, y)
    zz = space.height(xx, yy)

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    image = ax.imshow(
        zz,
        origin="lower",
        extent=(map_config.low[0], map_config.high[0], map_config.low[1], map_config.high[1]),
        cmap=cmap,
        aspect="equal",
        interpolation="nearest",
    )
    fig.colorbar(image, ax=ax, label="height")

    for index, (cx, cy, radius) in enumerate(map_config.obstacles):
        ax.add_patch(
            Circle(
                (cx, cy),
                radius,
                # facecolor="0.15",
                facecolor="gray",
                # edgecolor="white",
                alpha=0.9,
                linewidth=1.2,
                zorder=4,
                label="obstacle" if index == 0 else None,
            )
        )
    # for index, hill in enumerate(map_config.hills):
    #     ax.plot(
    #         [hill.center[0]],
    #         [hill.center[1]],
    #         "x",
    #         color="black",
    #         markersize=7,
    #         markeredgewidth=1.5,
    #         zorder=5,
    #         # label="hill peak" if index == 0 else None,
    #     )

    if path is not None and len(path) >= 2:
        ax.plot(
            path[:, 0],
            path[:, 1],
            "-",
            color="tab:blue",
            linewidth=2.0,
            zorder=5,
            label=path_label,
        )
    ax.plot(*map_config.start, "o", color="tab:green", markersize=9, zorder=6, label="start")
    ax.plot(*map_config.goal, "*", color="tab:red", markersize=14, zorder=6, label="goal")
    ax.set_title(title or f"{map_config.name}: height heatmap")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(map_config.low[0], map_config.high[0])
    ax.set_ylim(map_config.low[1], map_config.high[1])
    place_legend_below(fig, ax, ncol=4, bottom=0.08)
    return fig


def plot_moonwalker_3d(
    map_config: MoonwalkerMap,
    *,
    path: Any = None,
    path_label: str = "path",
    resolution: int = 120,
    colorscale: str = "Viridis",
    title: str | None = None,
) -> Any:
    """Build a Plotly 3-D surface with endpoints and gray filled obstacles.

    ``path`` is an optional ``(n, 2)`` configuration path lifted onto the
    surface as a 3-D line.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover - optional extra
        raise ImportError(
            "3-D Moonwalker plots require the optional viz3d extra: `uv sync --extra viz3d`"
        ) from exc

    space = map_config.make_space()
    x = np.linspace(map_config.low[0], map_config.high[0], resolution)
    y = np.linspace(map_config.low[1], map_config.high[1], resolution)
    xx, yy = np.meshgrid(x, y)
    zz = space.height(xx, yy)

    traces: list[Any] = [
        go.Surface(
            x=xx,
            y=yy,
            z=zz,
            colorscale=colorscale,
            colorbar={"title": "height"},
            name="height",
            showscale=True,
        )
    ]
    for index, (cx, cy, radius) in enumerate(map_config.obstacles):
        # Fill each plan-view obstacle as a gray surface-following disk. A
        # polar mesh keeps the obstacle visible against the terrain without
        # hiding the surrounding height field behind a vertical pillar.
        angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        radial_steps = 8
        radii = np.linspace(0.0, radius, radial_steps + 1)
        xs = [cx]
        ys = [cy]
        for current_radius in radii[1:]:
            xs.extend(cx + current_radius * np.cos(angles))
            ys.extend(cy + current_radius * np.sin(angles))
        ox = np.asarray(xs)
        oy = np.asarray(ys)
        oz = space.height(ox, oy) + 0.02
        faces_i: list[int] = []
        faces_j: list[int] = []
        faces_k: list[int] = []
        ring_size = len(angles)
        for j in range(ring_size):
            faces_i.append(0)
            faces_j.append(1 + j)
            faces_k.append(1 + (j + 1) % ring_size)
        for ring_index in range(radial_steps - 1):
            inner = 1 + ring_index * ring_size
            outer = inner + ring_size
            for j in range(ring_size):
                next_j = (j + 1) % ring_size
                faces_i.extend([inner + j, inner + j])
                faces_j.extend([inner + next_j, outer + next_j])
                faces_k.extend([outer + j, outer + j])
        traces.append(
            go.Mesh3d(
                x=ox,
                y=oy,
                z=oz,
                i=faces_i,
                j=faces_j,
                k=faces_k,
                color="gray",
                opacity=1,
                name="obstacle" if index == 0 else None,
                showlegend=index == 0,
                showscale=False,
                hoverinfo="skip",
            )
        )
    if path is not None and len(path) >= 2:
        path_array = np.asarray(path, dtype=float)
        # A sparse planner path is a sequence of planar chords. Lifting only its
        # vertices makes the 3-D polyline cut through the air above a curved
        # hill, so resample each chord before projecting it onto the surface.
        dense_path = densify_path(
            space=space,
            path=path_array,
            resolution=space.motion_resolution,
            max_frames=400,
        )
        traces.append(
            go.Scatter3d(
                x=dense_path[:, 0],
                y=dense_path[:, 1],
                z=space.height(dense_path[:, 0], dense_path[:, 1]) + 0.04,
                mode="lines",
                line={"color": "blue", "width": 5},
                name=path_label,
            )
        )
    for label, point, color in (
        ("start", map_config.start, "green"),
        ("goal", map_config.goal, "red"),
    ):
        z_value = float(space.height(np.array([point[0]]), np.array([point[1]]))[0]) + 0.04
        traces.append(
            go.Scatter3d(
                x=[point[0]],
                y=[point[1]],
                z=[z_value],
                mode="markers",
                marker={"size": 6, "color": color},
                name=label,
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title or f"{map_config.name}: height surface",
        scene={
            "xaxis_title": "x",
            "yaxis_title": "y",
            "zaxis_title": "height",
            "aspectmode": "data",
        },
        legend={"x": 0.0, "y": 1.0},
        margin={"l": 0, "r": 0, "t": 55, "b": 0},
    )
    return fig


def animate_moonwalker_path(
    map_config: MoonwalkerMap,
    path: Any,
    filename: str | Path | None = None,
    *,
    fps: int = 8,
    title: str | None = None,
    resolution: int = 300,
    dpi: int = 75,
    max_frames: int | None = 36,
) -> FuncAnimation:
    """Animate a path over the Moonwalker heatmap.

    The background is the same heatmap used by :func:`plot_moonwalker_map`;
    the moving marker and growing trail are drawn above it. The optional frame
    limit keeps notebook-embedded GIFs small.
    """
    path_array = np.asarray(path, dtype=float)
    dense = densify_path(
        space=map_config.make_space(),
        path=path_array,
        resolution=map_config.make_space().motion_resolution * 2.0,
    )
    if max_frames is not None and max_frames > 1 and len(dense) > max_frames:
        indices = np.linspace(0, len(dense) - 1, max_frames).astype(int)
        dense = dense[np.unique(indices)]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    plot_moonwalker_map(map_config, ax=ax, title=title, resolution=resolution)
    (trail,) = ax.plot([], [], "-", color="tab:blue", linewidth=2.0, zorder=5)
    (robot,) = ax.plot([], [], "o", color="tab:orange", markersize=8, zorder=7)
    ax.plot(dense[:, 0], dense[:, 1], "--", color="0.65", linewidth=1.0, zorder=4)

    def update(frame: int) -> list[Any]:
        trail.set_data(dense[: frame + 1, 0], dense[: frame + 1, 1])
        robot.set_data([dense[frame, 0]], [dense[frame, 1]])
        return [trail, robot]

    animation = FuncAnimation(fig, update, frames=len(dense), interval=1000 / fps, blit=False)
    if filename is not None:
        suffix = Path(filename).suffix.lower()
        writer = "pillow" if suffix == ".gif" else None
        animation.save(filename, writer=writer, fps=fps, dpi=dpi)
    return animation
