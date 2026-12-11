"""Render a PointMaze path with Gymnasium's own MuJoCo renderer.

Gymnasium-Robotics ships a complete MuJoCo scene for PointMaze. Rather than
drawing the maze ourselves, we drive the environment's point mass along the
planned path and capture ``env.render()`` frames. This is the environment's
official visualisation, including its camera and walls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.path import densify_path
from planbench.core.task import Task


def render_pointmaze_gif(
    task: Task,
    path: NDArray[np.float64],
    filename: str | Path,
    *,
    fps: int = 10,
    max_frames: int = 120,
) -> Path:
    """Capture the planned path in the PointMaze MuJoCo renderer as a GIF."""
    try:
        import gymnasium as gym
        import gymnasium_robotics
        import mujoco
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "PointMaze rendering requires the optional gym extra: `uv sync --extra gym`"
        ) from exc

    env_id = str(task.meta.get("env_id", "PointMaze_UMaze-v3"))
    seed = int(task.meta.get("seed", 0))
    gym.register_envs(gymnasium_robotics)
    env = gym.make(env_id, render_mode="rgb_array")
    env.reset(seed=seed)
    unwrapped: Any = env.unwrapped
    point_env = unwrapped.point_env

    # Densify in the task's own metric; for PointMaze this is the 2-D path.
    frames = []
    dense = densify_path(task.space, path, resolution=0.05, max_frames=max_frames)
    for state in dense:
        point_env.data.qpos[:2] = state[:2]
        point_env.data.qvel[:] = 0.0
        # The renderer reads the scene from MuJoCo's data, so forward
        # kinematics must run after moving the point mass.
        # ty does not see MuJoCo's dynamically exported function; B009 is
        # irrelevant because the name is resolved at runtime.
        getattr(mujoco, "mj_forward")(point_env.model, point_env.data)  # noqa: B009
        frames.append(np.asarray(env.render()))
    env.close()

    output = Path(filename)
    output.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(frame, dtype=np.uint8)) for frame in frames]
    images[0].save(
        output,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / fps),
        loop=0,
    )
    return output
