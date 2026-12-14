"""Anytime metrics derived from stored solution events."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from planbench.core.path import path_length
from planbench.core.space import Space
from planbench.eval.store import RunStore


def best_cost_at(events: pd.DataFrame, times: np.ndarray) -> np.ndarray:
    """Best cost at each query time; ``inf`` before the first solution."""
    if events.empty:
        return np.full(len(times), np.inf)
    event_times = events["time"].to_numpy()
    costs = events["cost"].to_numpy()
    # Costs are recorded in increasing time; take the last event at or before
    # each query time and then a running minimum for safety.
    indices = np.searchsorted(event_times, times, side="right") - 1
    values = np.full(len(times), np.inf)
    mask = indices >= 0
    values[mask] = costs[indices[mask]]
    return np.minimum.accumulate(values)


def cost_curve(events: pd.DataFrame, grid: np.ndarray) -> np.ndarray:
    return best_cost_at(events, grid)


def anytime_curves(
    store: RunStore,
    frame: pd.DataFrame,
    grid: np.ndarray,
    *,
    valid_only: bool = True,
    group_column: str = "planner",
) -> dict[str, list[np.ndarray]]:
    """Per-group list of cost-vs-time curves, one per solved run."""
    curves: dict[str, list[np.ndarray]] = {}
    selected = frame[frame["solved"]] if valid_only else frame
    if valid_only and "valid_path" in selected:
        selected = selected[selected["valid_path"]]
    for run_id, group in zip(selected["run_id"], selected[group_column], strict=True):
        events = store.events(run_id)
        curves.setdefault(str(group), []).append(cost_curve(events, grid))
    return curves


def path_length_curves(
    store: RunStore,
    frame: pd.DataFrame,
    grid: np.ndarray,
    space: Space,
    *,
    valid_only: bool = True,
    group_column: str = "planner",
) -> dict[str, list[np.ndarray]]:
    """Best configuration-space path length over time per group.

    The solution events were accepted under the primary objective, so a run's
    accepted paths do not form a monotone sequence under a different metric.
    This function rescores every stored event path with ``space``'s metric and
    takes the running minimum: it answers "what is the shortest configuration-
    space path this run had found by time ``t``?", not "what is the length of
    the primary-objective incumbent?". Keeping that distinction explicit
    avoids silently plotting the wrong incumbent.
    """
    curves: dict[str, list[np.ndarray]] = {}
    selected = frame[frame["solved"]] if valid_only else frame
    if valid_only and "valid_path" in selected:
        selected = selected[selected["valid_path"]]
    for run_id, group in zip(selected["run_id"], selected[group_column], strict=True):
        events = store.events(run_id, include_path=True)
        if events.empty:
            continue
        lengths = np.asarray(
            [path_length(space, np.asarray(path, dtype=float)) for path in events["path"]],
            dtype=float,
        )
        history = pd.DataFrame({"time": events["time"].to_numpy(), "cost": lengths})
        curves.setdefault(str(group), []).append(best_cost_at(history, grid))
    return curves


def aggregate_curves(
    curves: dict[str, list[np.ndarray]], grid: np.ndarray
) -> dict[str, dict[str, np.ndarray]]:
    """Censored all-trial medians and quartiles per planner.

    This follows the convention used for the paper's convergence plots (PDT):
    a run that has not found a solution at time ``t`` is treated as having
    infinite cost and remains in the sample. Each run's best-so-far curve is
    non-increasing, so the all-trial median is non-increasing too. Dropping
    censored runs with ``nanmedian`` would instead produce a conditional median
    over whichever seeds happen to have solved, which can rise when a slower
    seed first finds a relatively poor solution.
    """
    aggregated: dict[str, dict[str, np.ndarray]] = {}
    for planner, runs in curves.items():
        if not runs:
            continue
        matrix = np.vstack(runs)
        # Keep ``inf`` in the sample; only then is the median finite once at
        # least half of the trials have found a solution.
        median = np.median(matrix, axis=0)
        # NumPy's linear quantile interpolation performs arithmetic on the
        # infinite censored entries and warns even though the finite band is
        # what the plot consumes. Keep the values and silence that warning.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            q25 = np.quantile(matrix, 0.25, axis=0)
            q75 = np.quantile(matrix, 0.75, axis=0)
        aggregated[planner] = {
            "median": median,
            "q25": q25,
            "q75": q75,
            "n": np.array([len(runs)]),
        }
    return aggregated


def summary_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-planner summary used in notebook tables."""
    rows = []
    for planner, group in frame.groupby("planner", sort=False):
        valid = group[group["valid_path"]] if "valid_path" in group.columns else group
        solved = group[group["solved"]]
        rows.append(
            {
                "planner": planner,
                "runs": len(group),
                "solved": int(group["solved"].sum()),
                "valid": int(valid["solved"].sum()),
                "t_first_med": float(solved["first_solution_time"].median())
                if len(solved)
                else np.nan,
                "w_first_med": float(solved["first_solution_work"].median())
                if len(solved)
                else np.nan,
                "final_cost_med": float(solved["final_cost"].median()) if len(solved) else np.nan,
                "iters_med": float(group["iterations"].median()),
                "edge_evals_med": float(group["edge_evals"].median()),
                "edge_cost_calls_med": float(group["edge_cost_calls"].median())
                if "edge_cost_calls" in group
                else np.nan,
                "edge_bound_calls_med": float(group["edge_bound_calls"].median())
                if "edge_bound_calls" in group
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Empirical CDF of finite values (use ``inf`` to count failures)."""
    values = np.sort(np.asarray(values, dtype=float))
    if len(values) == 0:
        return np.array([]), np.array([])
    return values, np.arange(1, len(values) + 1) / len(values)
