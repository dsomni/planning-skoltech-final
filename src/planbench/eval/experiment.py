"""Generic experiment execution and result tables.

Notebooks provide a :class:`Task` and a list of :class:`Setup` objects; this
module runs the setups through the shared ``RunStore`` and derives the generic
objective-cost and configuration-space-length tables. The visualisation
utilities consume the returned :class:`Experiment` object.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any

import numpy as np
import pandas as pd

from planbench.core.path import path_length
from planbench.core.planner import Budget
from planbench.core.task import Task
from planbench.eval.runner import run_many
from planbench.eval.store import RunStore


@dataclass(frozen=True)
class Setup:
    """One labeled planner configuration."""

    label: str
    planner: type
    params: Any = field(default_factory=dict)

    def kwargs(self) -> dict[str, Any]:
        """Return planner kwargs from a parameter dataclass or mapping."""
        if self.params is None:
            return {}
        if is_dataclass(self.params):
            return asdict(self.params)
        return dict(self.params)


@dataclass
class Experiment:
    """Result object shared by the generic reporting utilities."""

    name: str
    task: Task
    setups: tuple[Setup, ...]
    seeds: tuple[int, ...]
    budget: Budget
    frame: pd.DataFrame
    quality: pd.DataFrame
    total_counts: pd.DataFrame
    best_counts: pd.DataFrame


COUNT_COLUMNS = {
    "cheap": ("edge_bound_calls", "cheap_best"),
    "true": ("edge_cost_calls", "true_best"),
    "nodes": ("integral_evals", "nodes_best"),
}


def _last_event_stats(store: RunStore, run_id: str) -> pd.Series:
    events = store.events(run_id)
    if events.empty:
        return pd.Series(
            {
                "t_best": np.nan,
                "cheap_best": np.nan,
                "true_best": np.nan,
                "nodes_best": np.nan,
            }
        )
    last = events.iloc[-1]
    return pd.Series(
        {
            "t_best": float(last["time"]),
            "cheap_best": int(last["edge_bound_calls"]),
            "true_best": int(last["edge_cost_calls"]),
            "nodes_best": int(last["integral_evals"]),
        }
    )


def _count_summary(
    frame: pd.DataFrame,
    setups: Sequence[Setup],
    column_index: int,
) -> pd.DataFrame:
    rows = []
    for setup in setups:
        sub = frame[frame["label"] == setup.label]
        row: dict[str, Any] = {"label": setup.label}
        for metric, columns in COUNT_COLUMNS.items():
            values = sub[columns[column_index]].astype(float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def run_experiment(
    task: Task,
    setups: Sequence[Setup],
    name: str,
    *,
    store: RunStore,
    seeds: Sequence[int],
    budget: Budget,
) -> Experiment:
    """Run each labeled setup on ``task`` and derive generic result tables.

    Rows are grouped by setup label rather than planner name, so multiple
    configurations of the same planner class remain independent.
    """
    setup_tuple = tuple(setups)
    frames = []
    for setup in setup_tuple:
        part = run_many(
            store,
            [{"cls": setup.planner, "params": setup.kwargs()}],
            task,
            list(seeds),
            budget,
        )
        part["label"] = setup.label
        frames.append(part)
    frame = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if not frame.empty:
        frame["valid_solved"] = frame["solved"] & frame["valid_path"]
        objective_costs = []
        space_lengths = []
        for _, row in frame.iterrows():
            path = store.path(row["run_id"]) if row["valid_solved"] else None
            if path is None:
                objective_costs.append(np.nan)
                space_lengths.append(np.nan)
            else:
                objective_costs.append(task.objective.path_cost(path))
                space_lengths.append(path_length(task.space, path))
        frame["objective_cost"] = objective_costs
        frame["space_length"] = space_lengths
        frame = frame.join(
            pd.DataFrame(
                frame["run_id"].map(lambda run_id: _last_event_stats(store, run_id)).tolist(),
                index=frame.index,
            )
        )
        frame["valid_first_time"] = frame["first_solution_time"].where(frame["valid_solved"])
        frame["valid_best_time"] = frame["t_best"].where(frame["valid_solved"])

        quality = (
            frame.groupby("label", sort=False)
            .agg(
                runs=("run_id", "size"),
                solved=("solved", "sum"),
                valid=("valid_solved", "sum"),
                t_first_med=("valid_first_time", "median"),
                t_best_med=("valid_best_time", "median"),
                objective_cost_med=("objective_cost", "median"),
                best_objective_cost=("objective_cost", "min"),
                space_length_med=("space_length", "median"),
                best_space_length=("space_length", "min"),
            )
            .reset_index()
        )
    else:
        quality = pd.DataFrame()

    total_counts = _count_summary(frame, setup_tuple, 0)
    best_counts = _count_summary(frame, setup_tuple, 1)
    return Experiment(
        name=name,
        task=task,
        setups=setup_tuple,
        seeds=tuple(seeds),
        budget=budget,
        frame=frame,
        quality=quality,
        total_counts=total_counts,
        best_counts=best_counts,
    )


__all__ = ["Experiment", "Setup", "run_experiment"]
