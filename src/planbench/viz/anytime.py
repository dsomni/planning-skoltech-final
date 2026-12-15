"""Anytime curves: median cost with interquartile bands over seeds."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from planbench.viz.legend import place_legend_below


def plot_anytime(
    aggregated: dict[str, dict[str, np.ndarray]],
    grid: np.ndarray,
    *,
    ax: Any = None,
    logx: bool = True,
    logy: bool = True,
    title: str = "best cost over time",
) -> Any:
    """Plot all-trial median and IQR bands for each planner.

    The inputs are the censored curves produced by :func:`aggregate_curves`:
    a run without a solution at time ``t`` is ``inf`` and stays in the sample.
    The finite part therefore starts once half of the trials have solved and is
    non-increasing, matching the convergence plots of the AORRTC paper. The
    infinite prefix is omitted from the drawn line rather than plotted as zero.
    The legend is placed below the axes in multiple columns.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 4.0))
    for name, stats in aggregated.items():
        median = stats["median"]
        mask = np.isfinite(median)
        if not mask.any():
            continue
        ax.plot(grid[mask], median[mask], label=name, linewidth=2.0)
        lower = np.where(np.isfinite(stats["q25"]), stats["q25"], np.nan)
        upper = np.where(np.isfinite(stats["q75"]), stats["q75"], np.nan)
        ax.fill_between(grid, lower, upper, alpha=0.18)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("best cost")
    ax.set_title(title)
    ax.grid(alpha=0.25, which="both")
    # All-trial medians (with censored runs kept as +inf) are plotted; the
    # legend is placed below so it does not cover the curves.
    place_legend_below(ax.figure, ax)
    return ax.figure


def plot_work_curves(
    aggregated: dict[str, dict[str, np.ndarray]],
    grid: np.ndarray,
    *,
    ax: Any = None,
    logx: bool = True,
    logy: bool = True,
) -> Any:
    """Same as :func:`plot_anytime` but with work on the x axis."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.0, 4.0))
    return plot_anytime(aggregated, grid, ax=ax, logx=logx, logy=logy, title="best cost over work")


def plot_solve_rate(
    rates: list[dict[str, Any]],
    *,
    ax: Any = None,
    title: str = "solve rate",
) -> Any:
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 3.2))
    names = [str(row["group"]) for row in rates]
    values = [float(row["rate"]) for row in rates]
    errors = [
        [float(row["rate"]) - float(row["low"]) for row in rates],
        [float(row["high"]) - float(row["rate"]) for row in rates],
    ]
    ax.bar(range(len(names)), values, yerr=errors, capsize=4, color="tab:blue", alpha=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("solve rate")
    ax.set_title(title)
    return ax.figure
