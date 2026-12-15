"""Planner interface, budgets, and run records.

All planners share this contract:

* they are constructed with a `Task` and an explicit seed;
* `solve(Budget)` runs until the budget is exhausted (or the planner is
  satisficing and stops at its first solution) and returns a `RunResult`;
* every accepted solution emits a `SolutionEvent`, so anytime behaviour is
  recorded uniformly for RRT-Connect, AORRTC, and the OMPL adapter.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.space import State
from planbench.core.task import Task


@dataclass(frozen=True)
class Capabilities:
    """What a planner claims about itself; used by the harness and plots."""

    anytime: bool = False
    optimal: bool = False
    bidirectional: bool = False
    uses_cost_bound: bool = False


@dataclass(frozen=True)
class Budget:
    """Stop after a wall-clock time, a work count, or whichever comes first.

    ``max_work`` counts extension attempts (planner iterations). Wall-clock time
    is convenient for paper-style comparisons but not reproducible; work budgets
    are deterministic given seed and code version and are used for ablations and
    parity checks.
    """

    max_time: float | None = None
    max_work: int | None = None

    def __post_init__(self) -> None:
        if self.max_time is None and self.max_work is None:
            raise ValueError("a budget needs max_time, max_work, or both")

    def to_dict(self) -> dict[str, float | int | None]:
        return {"max_time": self.max_time, "max_work": self.max_work}


class BudgetTracker:
    """Wall-clock and work accounting for one planning run."""

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self.start = time.perf_counter()
        self.work = 0

    def elapsed(self) -> float:
        return time.perf_counter() - self.start

    def tick(self, count: int = 1) -> None:
        self.work += int(count)

    def exhausted(self) -> bool:
        if self.budget.max_work is not None and self.work >= self.budget.max_work:
            return True
        return bool(self.budget.max_time is not None and self.elapsed() >= self.budget.max_time)

    def remaining_time(self) -> float | None:
        if self.budget.max_time is None:
            return None
        return max(0.0, self.budget.max_time - self.elapsed())


@dataclass
class SolutionEvent:
    """One accepted solution along the anytime trace."""

    time: float
    work: int
    cost: float
    path: NDArray[np.float64]
    kind: str = "improved"
    # Cumulative cost-accounting snapshots at the moment this solution is
    # emitted. They allow the notebook to separate the work spent up to the
    # final best solution from the work spent over the whole budget.
    edge_cost_calls: int = 0
    edge_bound_calls: int = 0
    integral_evals: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "time": float(self.time),
            "work": int(self.work),
            "cost": float(self.cost),
            "kind": self.kind,
            "edge_cost_calls": int(self.edge_cost_calls),
            "edge_bound_calls": int(self.edge_bound_calls),
            "integral_evals": int(self.integral_evals),
            "path": self.path.tolist(),
        }


@dataclass
class RunStats:
    iterations: int = 0
    edge_evals: int = 0
    edge_cost_calls: int = 0
    edge_bound_calls: int = 0
    collision_checks: int = 0
    integral_evals: int = 0
    nodes_start: int = 0
    nodes_goal: int = 0
    first_solution_time: float | None = None
    first_solution_work: int | None = None
    final_cost: float | None = None
    solved: bool = False
    valid_path: bool = True
    validation_reason: str = ""
    batches: int = 0
    relaxation_activations: int = 0
    relaxed_candidates: int = 0
    relaxed_improvements: int = 0
    shortcut_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    task: Task
    planner_name: str
    seed: int
    budget: Budget
    events: list[SolutionEvent] = field(default_factory=list)
    stats: RunStats = field(default_factory=RunStats)
    status: str = "timeout"
    wall_time: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def solved(self) -> bool:
        return bool(self.events)

    @property
    def best_event(self) -> SolutionEvent | None:
        return self.events[-1] if self.events else None

    @property
    def best_path(self) -> NDArray[np.float64] | None:
        event = self.best_event
        return None if event is None else event.path

    @property
    def best_cost(self) -> float | None:
        event = self.best_event
        return None if event is None else event.cost

    def record(self) -> dict[str, Any]:
        """Flat row for the run index."""
        return {
            "task": self.task.name,
            "space": self.task.space.name,
            "objective": self.task.objective.name,
            "planner": self.planner_name,
            "seed": self.seed,
            "budget_time": self.budget.max_time,
            "budget_work": self.budget.max_work,
            "status": self.status,
            "solved": self.solved,
            "valid_path": self.stats.valid_path,
            "validation_reason": self.stats.validation_reason,
            "first_solution_time": self.stats.first_solution_time,
            "first_solution_work": self.stats.first_solution_work,
            "final_cost": self.stats.final_cost,
            "iterations": self.stats.iterations,
            "edge_evals": self.stats.edge_evals,
            "edge_cost_calls": self.stats.edge_cost_calls,
            "edge_bound_calls": self.stats.edge_bound_calls,
            "collision_checks": self.stats.collision_checks,
            "integral_evals": self.stats.integral_evals,
            "nodes_start": self.stats.nodes_start,
            "nodes_goal": self.stats.nodes_goal,
            "batches": self.stats.batches,
            "relaxation_activations": self.stats.relaxation_activations,
            "relaxed_candidates": self.stats.relaxed_candidates,
            "relaxed_improvements": self.stats.relaxed_improvements,
            "shortcut_time": self.stats.shortcut_time,
            "wall_time": self.wall_time,
        }


class Planner(ABC):
    """Base class for all planners."""

    name: str = "planner"
    capabilities: Capabilities = Capabilities()

    def __init__(self, task: Task, seed: int = 0, **params: Any) -> None:
        self.task = task
        self.seed = int(seed)
        self.params = params
        self.rng = np.random.default_rng(self.seed)
        self.tracker: BudgetTracker | None = None
        self.events: list[SolutionEvent] = []
        self._edge_evals = 0
        self._collision_checks = 0

    # ---------------------------------------------------------------- template
    def solve(self, budget: Budget) -> RunResult:
        self.tracker = BudgetTracker(budget)
        self.task.objective.reset_counters()
        status = self._solve()
        return self._finalize(status)

    @abstractmethod
    def _solve(self) -> str:
        """Run the search and return a status string (``solved``/``timeout``)."""

    # ------------------------------------------------------------- instrumentation
    def _tick(self, count: int = 1) -> None:
        assert self.tracker is not None
        self.tracker.tick(count)

    def _exhausted(self) -> bool:
        assert self.tracker is not None
        return self.tracker.exhausted()

    def _edge_cost(self, a: State, b: State) -> float:
        self._edge_evals += 1
        return self.task.objective.edge_cost(a, b)

    def _edge_bound(self, a: State, b: State) -> float:
        return self.task.objective.edge_cost_bound(a, b)

    def _motion_valid(self, a: State, b: State) -> bool:
        self._collision_checks += 1
        return self.task.space.is_motion_valid(a, b)

    def _emit(
        self,
        path: NDArray[np.float64],
        kind: str = "improved",
        *,
        verified_cost: float | None = None,
    ) -> None:
        """Record a solution if it is the first or a strict improvement."""
        cost = self.task.objective.path_cost(path) if verified_cost is None else verified_cost
        if not np.isfinite(cost):
            return
        if self.events:
            best = self.events[-1].cost
            if cost >= best - 1e-12:
                return
            kind = "improved"
        else:
            kind = "initial"
        assert self.tracker is not None
        elapsed = self.tracker.elapsed()
        # A verified path completed after a deadline cannot improve cost@deadline.
        deadline = self.tracker.budget.max_time
        if verified_cost is not None and deadline is not None and elapsed > deadline:
            return
        # Snapshot after scoring this path: the event's counters include the
        # true-cost calls used to evaluate the solution itself.
        counters = self.task.objective.counters()
        self.events.append(
            SolutionEvent(
                time=elapsed,
                work=self.tracker.work,
                cost=float(cost),
                path=np.asarray(path, dtype=float),
                kind=kind,
                edge_cost_calls=int(counters.get("edge_calls", 0)),
                edge_bound_calls=int(counters.get("bound_calls", 0)),
                integral_evals=int(counters.get("integral_evals", 0)),
            )
        )

    # ---------------------------------------------------------------- finalise
    def _finalize(self, status: str) -> RunResult:
        assert self.tracker is not None
        counters = self.task.objective.counters()
        stats = RunStats(
            iterations=self.tracker.work,
            edge_evals=self._edge_evals,
            edge_cost_calls=int(counters.get("edge_calls", self._edge_evals)),
            edge_bound_calls=int(counters.get("bound_calls", 0)),
            collision_checks=self._collision_checks,
            integral_evals=int(counters.get("integral_evals", 0)),
            nodes_start=int(getattr(self, "_nodes_start", 0)),
            nodes_goal=int(getattr(self, "_nodes_goal", 0)),
        )
        if self.events:
            stats.solved = True
            stats.first_solution_time = self.events[0].time
            stats.first_solution_work = self.events[0].work
            stats.final_cost = self.events[-1].cost
        return RunResult(
            task=self.task,
            planner_name=self.name,
            seed=self.seed,
            budget=self.tracker.budget,
            events=self.events,
            stats=stats,
            status=status,
            wall_time=self.tracker.elapsed(),
            params=self.params,
        )
