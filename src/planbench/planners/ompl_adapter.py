"""OMPL reference oracle.

This adapter exists for parity checks, not for the main comparison: the stock
OMPL planners are C++ and cannot be compared on wall-clock time with the Python
implementations. It wraps ``RRTConnect``, ``RRTstar``, and ``AORRTC`` from the
optional ``ompl`` package behind the same `Planner` interface, using our
`Space.is_valid` as the state validity checker.

OMPL's AORRTC computes ``path->length()`` and has no callback hook exposed in the
Python bindings, so this adapter records only the final solution. That is enough
for cost/solve-rate parity at a fixed budget.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.planner import Capabilities, Planner
from planbench.core.task import Task

_PLANNERS = {
    "rrtconnect": "RRTConnect",
    "rrtstar": "RRTstar",
    "aorttc": "AORRTC",
}


class OMPLPlanner(Planner):
    """Thin wrapper around one OMPL planner on the current task."""

    name = "ompl"
    capabilities = Capabilities(anytime=True, optimal=True, bidirectional=True)

    def __init__(
        self,
        task: Task,
        seed: int = 0,
        *,
        planner: str = "rrtconnect",
        range: float = 0.5,
        validity_resolution: float = 1e-4,
    ) -> None:
        if planner not in _PLANNERS:
            raise ValueError(f"unknown OMPL planner {planner!r}; choose from {sorted(_PLANNERS)}")
        super().__init__(
            task,
            seed=seed,
            planner=planner,
            range=range,
            validity_resolution=validity_resolution,
        )
        self.planner = planner
        self.range = float(range)
        self.validity_resolution = float(validity_resolution)
        self.name = f"ompl-{planner}"

    def _make_setup(self, ompl_base: Any, ompl_geometric: Any) -> tuple[Any, Any]:
        space = self.task.space
        if space.dim == 3 and space.name == "se2-piano":
            ss_space = ompl_base.SE2StateSpace()
            bounds = ompl_base.RealVectorBounds(2)
            for i in range(2):
                bounds.setLow(i, float(space.low[i]))
                bounds.setHigh(i, float(space.high[i]))
            ss_space.setBounds(bounds)
        else:
            ss_space = ompl_base.RealVectorStateSpace(int(space.dim))
            bounds = ompl_base.RealVectorBounds(int(space.dim))
            for i in range(int(space.dim)):
                bounds.setLow(i, float(space.low[i]))
                bounds.setHigh(i, float(space.high[i]))
            ss_space.setBounds(bounds)
        ss_space.setup()

        setup = ompl_geometric.SimpleSetup(ss_space)
        planner_ref = self

        class Checker(ompl_base.StateValidityChecker):
            def __init__(self, si: Any) -> None:
                super().__init__(si)

            def isValid(self, state: Any) -> bool:
                planner_ref._collision_checks += 1
                return space.is_valid(planner_ref._to_array(state))

        # OMPL's default state-validity-checking resolution can miss a path
        # that grazes a curved obstacle between samples. A finer check keeps
        # the planner from returning a path that our independent exact
        # validator rejects.
        if self.validity_resolution > 0.0:
            setup.getSpaceInformation().setStateValidityCheckingResolution(self.validity_resolution)
        checker = Checker(setup.getSpaceInformation())
        setup.setStateValidityChecker(checker)
        return setup, ss_space

    def _to_array(self, state: Any) -> NDArray[np.float64]:
        """Convert an OMPL state to our numpy representation."""
        if hasattr(state, "getX"):  # SE2StateType
            return np.array([state.getX(), state.getY(), state.getYaw()], dtype=float)
        return np.array([state[i] for i in range(int(self.task.space.dim))], dtype=float)

    def _apply_budget(self, setup: Any, planner: Any, ss_space: Any) -> None:
        start = setup.getSpaceInformation().allocState()
        goal = setup.getSpaceInformation().allocState()
        start_values = self.task.start
        goal_values = self.task.goal
        if hasattr(start, "setYaw"):  # SE2StateType
            start.setX(float(start_values[0]))
            start.setY(float(start_values[1]))
            start.setYaw(float(start_values[2]))
            goal.setX(float(goal_values[0]))
            goal.setY(float(goal_values[1]))
            goal.setYaw(float(goal_values[2]))
        else:
            for i in range(int(self.task.space.dim)):
                start[i] = float(start_values[i])
                goal[i] = float(goal_values[i])
        setup.setStartAndGoalStates(start, goal)
        if hasattr(planner, "setRange"):
            planner.setRange(self.range)
        setup.setPlanner(planner)

    def _solve(self) -> str:
        try:
            import ompl.base as ompl_base
            import ompl.geometric as ompl_geometric
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "OMPL oracle requires the optional extra: `uv sync --extra ompl`"
            ) from exc

        assert self.tracker is not None
        max_time = self.tracker.budget.max_time
        if max_time is None:
            # OMPL's Python API exposes time-based termination only; use a
            # one-second oracle budget when the caller asked for work only.
            max_time = 1.0
        setup, ss_space = self._make_setup(ompl_base, ompl_geometric)
        cls = getattr(ompl_geometric, _PLANNERS[self.planner])
        planner = cls(setup.getSpaceInformation())
        self._apply_budget(setup, planner, ss_space)
        setup.solve(float(max_time))

        if setup.haveSolutionPath():
            path = setup.getSolutionPath()
            states = path.getStates()
            array = np.asarray([self._to_array(state) for state in states], dtype=float)
            # OMPL's RRTConnect reports an approximate solution on timeout:
            # the start-tree path to the state closest to the goal, which is
            # not a complete path. Only emit when the returned polyline really
            # reaches the task query; an approximate prefix would fail the
            # independent validator and must not be counted as a solution.
            space = self.task.space
            if (
                len(array) == 0
                or space.distance(array[0], self.task.start) > 1e-6
                or space.distance(array[-1], self.task.goal) > 1e-6
            ):
                return "timeout"
            self._emit(array)
            return "solved" if self.planner == "rrtconnect" else "timeout"
        return "timeout"


class AORRTCI(OMPLPlanner):
    """AORRTC-i: stock OMPL AORRTC as the path-length reference.

    No OMPL source is modified. The adapter can only expose the final solution,
    so this variant records one event when OMPL returns, not an anytime trace.
    """

    name = "aorttc-i"

    def __init__(
        self,
        task: Task,
        seed: int = 0,
        *,
        range: float = 0.5,
        validity_resolution: float = 1e-4,
    ) -> None:
        super().__init__(
            task,
            seed=seed,
            planner="aorttc",
            range=range,
            validity_resolution=validity_resolution,
        )
        self.name = "aorttc-i"


class RRTConnectI(OMPLPlanner):
    """RRT-Connect-i: stock OMPL RRT-Connect as the path-length reference.

    The adapter exposes only the final path, so this satisficing reference
    records one solution event when OMPL returns.
    """

    name = "rrt-connect-i"

    def __init__(
        self,
        task: Task,
        seed: int = 0,
        *,
        range: float = 0.5,
        validity_resolution: float = 1e-4,
    ) -> None:
        super().__init__(
            task,
            seed=seed,
            planner="rrtconnect",
            range=range,
            validity_resolution=validity_resolution,
        )
        self.name = "rrt-connect-i"
