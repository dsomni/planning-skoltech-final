"""A planning task: space + objective + one start/goal query."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from planbench.core.objective import Objective
from planbench.core.space import Space, State


@dataclass
class Task:
    """One start/goal motion-planning problem.

    A task is the only object a planner receives besides its budget and seed.
    Keeping the query fixed while varying the seed is what makes comparisons
    paired: seed only controls the planner's random stream.  The task also
    exposes generic path-rendering methods that environments may override.
    """

    name: str
    space: Space
    objective: Objective
    start: State
    goal: State
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.start = np.asarray(self.start, dtype=float).reshape(self.space.dim)
        self.goal = np.asarray(self.goal, dtype=float).reshape(self.space.dim)
        if not self.space.is_valid(self.start):
            raise ValueError(f"{self.name}: start state is not valid")
        if not self.space.is_valid(self.goal):
            raise ValueError(f"{self.name}: goal state is not valid")

    @property
    def dim(self) -> int:
        return self.space.dim

    # --------------------------------------------------------------- rendering
    def plot_path(self, path: np.ndarray, *, title: str | None = None, **kwargs: Any) -> Any:
        """Draw the environment, start/goal, and an optional path.

        Environments with a specialised renderer override this method. The
        default uses the generic 2-D task renderer, which delegates background
        and robot drawing to the environment's ``Space`` hooks.
        """
        from planbench.viz.planar import plot_task

        return plot_task(self, path, title=title, **kwargs)

    def animate_path(
        self,
        path: np.ndarray,
        filename: str | Path | None = None,
        *,
        title: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Animate a path; environments may override the generic 2-D renderer."""
        from planbench.viz.planar import animate_path

        return animate_path(self, path, filename, title=title, **kwargs)

    def plot_path_3d(
        self, path: np.ndarray, *, title: str | None = None, **kwargs: Any
    ) -> Any | None:
        """Optional 3-D path scene; environments without one return ``None``."""
        return None

    def config(self) -> dict[str, Any]:
        """Deterministic, JSON-serialisable description for the run store."""
        return {
            "task": self.name,
            "space": self.space.config(),
            "objective": self.objective.config(),
            "start": self.start.tolist(),
            "goal": self.goal.tolist(),
            "meta": self.meta,
        }

    def __repr__(self) -> str:
        return f"Task({self.name!r}, space={self.space.name}, objective={self.objective.name})"
