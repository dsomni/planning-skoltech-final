"""Run execution and the independent validation step."""

from __future__ import annotations

from typing import Any

import pandas as pd

from planbench.core.planner import Budget, RunResult
from planbench.core.task import Task
from planbench.core.validate import validate_path
from planbench.eval.store import RunStore


def execute(
    planner_cls: type,
    task: Task,
    seed: int,
    budget: Budget,
    **params: Any,
) -> RunResult:
    """Instantiate, solve, and independently validate one run."""
    planner = planner_cls(task, seed=seed, **params)
    result = planner.solve(budget)
    if result.best_path is not None:
        validation = validate_path(
            task.space,
            task.objective,
            result.best_path,
            start=task.start,
            goal=task.goal,
        )
        result.stats.valid_path = validation.valid
        result.stats.validation_reason = validation.reason
        if not validation.valid:
            result.status = "invalid"
        elif result.best_event is not None:
            # Recomputing the cost catches a planner that mis-charges edges.
            expected = result.best_event.cost
            if abs(validation.cost - expected) > 1e-6 * max(1.0, abs(expected)):
                result.stats.valid_path = False
                result.status = "invalid"
                result.stats.validation_reason = (
                    f"cost mismatch: planner={expected:.6f}, validator={validation.cost:.6f}"
                )
    return result


def run_many(
    store: RunStore,
    planners: list[dict[str, Any]],
    task: Task,
    seeds: list[int],
    budget: Budget,
) -> pd.DataFrame:
    """Run a planner set over seeds through the cache and return the index rows.

    ``planners`` is a list of ``{"cls": PlannerClass, "params": {...}}``.
    """
    rows = []
    for spec in planners:
        cls = spec["cls"]
        params = spec.get("params", {})
        for seed in seeds:
            rows.append(store.run(cls, task, seed, budget, **params))
    return pd.DataFrame(rows)
