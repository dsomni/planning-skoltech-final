"""2-D visualisation: environment, path, and path animation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure

from planbench.core.path import densify_path
from planbench.core.task import Task
from planbench.viz.legend import place_legend_below


def plot_task(
    task: Task,
    path: np.ndarray | None = None,
    *,
    ax: Any = None,
    title: str | None = None,
    figsize: tuple[float, float] = (6.5, 5.5),
    show_goal: bool = True,
) -> Figure:
    """Draw the environment, start/goal, and (optionally) a path.

    The legend is placed below the axes so it does not cover the path.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    space = task.space
    draw_background = getattr(space, "draw_background", None)
    if callable(draw_background):
        draw_background(ax)

    if path is not None and len(path) >= 2:
        ax.plot(
            path[:, 0], path[:, 1], "-", color="tab:blue", linewidth=2.0, zorder=5, label="solution"
        )
        ax.plot(path[:, 0], path[:, 1], ".", color="tab:blue", markersize=3, zorder=5)

    # Draw the full robot pose where the space knows how (SE(2)); for point
    # robots this is just a marker and the labelled dots below are enough.
    draw_state = getattr(space, "draw_state", None)
    if callable(draw_state):
        draw_state(ax, task.start, color="tab:green", alpha=0.45)
        if show_goal:
            draw_state(ax, task.goal, color="tab:red", alpha=0.45)

    ax.plot(*task.start[:2], "o", color="tab:green", markersize=9, zorder=7, label="start")
    if show_goal:
        ax.plot(*task.goal[:2], "*", color="tab:red", markersize=14, zorder=7, label="goal")
    ax.set_title(title or task.name)
    place_legend_below(fig, ax, bottom=0.08)
    return fig


def animate_path(
    task: Task,
    path: np.ndarray,
    filename: str | Path | None = None,
    *,
    fps: int = 10,
    title: str | None = None,
    dpi: int = 110,
    max_frames: int | None = None,
) -> FuncAnimation:
    """Animate a path in 2-D (GIF when ``filename`` ends with ``.gif``).

    ``max_frames`` uniformly decimates a long densified path while keeping its
    endpoints; it is useful for keeping embedded notebook animations small.
    """
    path = densify_path(space=task.space, path=path, resolution=task.space.motion_resolution * 2.0)
    if max_frames is not None and max_frames > 1 and len(path) > max_frames:
        # Include both endpoints and distribute the remaining frames evenly.
        indices = np.linspace(0, len(path) - 1, max_frames).astype(int)
        path = path[np.unique(indices)]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    space = task.space
    draw_background = getattr(space, "draw_background", None)
    if callable(draw_background):
        draw_background(ax)
    background_patches = len(ax.patches)
    ax.plot(path[:, 0], path[:, 1], "--", color="0.65", linewidth=1.0, zorder=4)
    (trail,) = ax.plot([], [], "-", color="tab:blue", linewidth=2.0, zorder=5)
    ax.set_title(title or task.name)

    def update(frame: int) -> list[Any]:
        trail.set_data(path[: frame + 1, 0], path[: frame + 1, 1])
        # Remove the previous robot glyph; the environment patches were drawn
        # once before the animation and must stay.
        for patch in list(ax.patches[background_patches:]):
            patch.remove()
        draw_state = getattr(space, "draw_state", None)
        if callable(draw_state):
            draw_state(ax, path[frame], color="tab:orange", alpha=0.9)
        return [trail]

    animation = FuncAnimation(fig, update, frames=len(path), interval=1000 / fps, blit=False)
    if filename is not None:
        suffix = Path(filename).suffix.lower()
        writer = "pillow" if suffix == ".gif" else None
        animation.save(filename, writer=writer, fps=fps, dpi=dpi)
    return animation


def plot_cost_history(event_costs: list[float]) -> Figure:
    """Small diagnostic: incumbent cost after each accepted solution."""
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    ax.plot(range(len(event_costs)), event_costs, "o-", color="tab:blue")
    ax.set_xlabel("accepted solution index")
    ax.set_ylabel("cost")
    ax.set_title("incumbent improvements")
    return fig
