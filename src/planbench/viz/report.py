"""Reusable experiment-result tables and plots for notebooks.

The helpers in this module are independent of the concrete environment. They
operate on an experiment result object (see :class:`ExperimentLike`) and obtain
path rendering from the task interface. Notebooks only need to define how to
run their planners and pass the resulting object plus a ``RunStore``.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display

from planbench.core.planner import Budget
from planbench.core.task import Task
from planbench.eval import (
    RunStore,
    aggregate_curves,
    anytime_curves,
    path_length_curves,
)
from planbench.viz.anytime import plot_anytime
from planbench.viz.legend import place_legend_below


class ExperimentLike(Protocol):
    """Minimal result shape consumed by the report helpers."""

    name: str
    task: Task
    setups: tuple[Any, ...]
    seeds: tuple[int, ...]
    budget: Budget
    frame: pd.DataFrame
    quality: pd.DataFrame
    total_counts: pd.DataFrame
    best_counts: pd.DataFrame


def slugify(label: str) -> str:
    """Filesystem-safe setup label: lower case and '*' rendered as '_star'."""
    return label.lower().replace("*", "_star")


def _experiment_output_dir(
    experiment: ExperimentLike,
    output_dir: str | Path,
    result_prefix: str,
) -> Path:
    return Path(output_dir) / f"{result_prefix}{experiment.name}"


def _display_counter_table(table: pd.DataFrame, setup_labels: Iterable[str]) -> pd.DataFrame:
    chosen = table.set_index("label").loc[list(setup_labels)].reset_index()
    display_table = pd.DataFrame({"setup": chosen["label"]})
    for metric, label in (
        ("cheap", "cheap c_hat calls"),
        ("true", "true c / integral calls"),
        ("nodes", "integral node evals"),
    ):
        display_table[label] = [
            f"{mean:,.0f} ± {std:,.0f}"
            for mean, std in zip(chosen[f"{metric}_mean"], chosen[f"{metric}_std"], strict=True)
        ]
    return display_table


def _time_horizon(experiment: ExperimentLike) -> float:
    if experiment.budget.max_time is not None:
        return float(experiment.budget.max_time)
    times = experiment.frame.get("t_best")
    if times is not None:
        finite = np.asarray(times, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size:
            return float(finite.max())
    return 1.0


def _plot_curves(
    experiment: ExperimentLike,
    store: RunStore,
    grid: np.ndarray,
    kind: str,
    output_path: Path,
    *,
    title: str,
    curve_title: str,
    single_event_labels: Iterable[str],
) -> None:
    if kind == "objective":
        curves = anytime_curves(store, experiment.frame, grid, group_column="label")
    else:
        curves = path_length_curves(
            store,
            experiment.frame,
            grid,
            experiment.task.space,
            group_column="label",
        )
    labelled = aggregate_curves(curves, grid)
    for label, stats in labelled.items():
        median = stats["median"]
        finite = np.isfinite(median)
        assert np.all(np.diff(median[finite]) <= 1e-12), label

    single = set(single_event_labels)
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    plot_anytime(
        {label: stats for label, stats in labelled.items() if label not in single},
        grid,
        ax=ax,
        title=f"{title}: {curve_title}",
    )
    quality = experiment.quality.set_index("label")
    value_column = "objective_cost_med" if kind == "objective" else "space_length_med"
    for label in single:
        stats = labelled.get(label)
        finite = np.isfinite(stats["median"]) if stats is not None else np.array([], dtype=bool)
        if finite.any():
            index = np.flatnonzero(finite)[0]
            star_time = float(grid[index])
            star_value = float(stats["median"][index])
        elif label in quality.index:
            # A final-only reference can report its one event after the nominal
            # budget because the wrapped planner overruns in wall time. Keep the
            # reference visible by placing its median final value at the budget
            # line instead of dropping the star from the plot.
            star_value = float(quality.loc[label, value_column])
            if not np.isfinite(star_value):
                continue
            star_time = (
                float(experiment.budget.max_time)
                if experiment.budget.max_time is not None
                else float(grid[-1])
            )
        else:
            continue
        ax.plot(
            star_time,
            star_value,
            "*",
            color="tab:red",
            markersize=12,
            label=f"{label} (single event at budget end)",
        )
    if experiment.budget.max_time is not None:
        ax.axvline(
            experiment.budget.max_time,
            color="0.45",
            linestyle=":",
            linewidth=1.0,
        )
    place_legend_below(fig, ax, ncol=3, bottom=0.16)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def _plot_accounting_bars(
    experiment: ExperimentLike,
    setup_labels: Iterable[str],
    output_path: Path,
    *,
    title: str | None = None,
) -> None:
    labels = list(setup_labels)
    if not labels:
        return
    indexed_total = experiment.total_counts.set_index("label")
    indexed_best = experiment.best_counts.set_index("label")
    if experiment.budget.max_time is not None:
        total_setting = f"{experiment.budget.max_time:g} s total"
    else:
        total_setting = "whole budget"
    settings = (
        (total_setting, indexed_total),
        ("up to final best", indexed_best),
    )
    metrics = (
        ("cheap", "cheap c_hat calls"),
        ("true", "true c / integral calls"),
        ("nodes", "integral node evals"),
    )
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = [palette[index % len(palette)] for index in range(len(labels))]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6))
    for row_index, (setting, indexed) in enumerate(settings):
        for column_index, (metric, metric_title) in enumerate(metrics):
            ax = axes[row_index, column_index]
            means = np.asarray(
                [indexed.loc[label, f"{metric}_mean"] for label in labels],
                dtype=float,
            )
            stds = np.asarray(
                [indexed.loc[label, f"{metric}_std"] for label in labels],
                dtype=float,
            )
            x = np.arange(len(labels))
            positive = means > 0
            ax.bar(
                x[positive],
                means[positive],
                color=np.asarray(colors)[positive],
                width=0.62,
            )
            lower = np.minimum(stds[positive], 0.9 * means[positive])
            ax.errorbar(
                x[positive],
                means[positive],
                yerr=[lower, stds[positive]],
                fmt="none",
                ecolor="black",
                capsize=3,
                linewidth=1.0,
            )
            positive_values = means[positive] + stds[positive]
            if positive_values.size:
                y_min = float(positive_values.min() / 10.0)
                y_max = float(positive_values.max() * 3.0)
            else:
                y_min = 1.0
                y_max = 3.0
            ax.set_yscale("log")
            ax.set_ylim(y_min, y_max)
            for index, (mean, std) in enumerate(zip(means, stds, strict=True)):
                if mean > 0:
                    ax.text(
                        index,
                        (mean + std) * 1.12,
                        f"{mean:,.0f}",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
                else:
                    ax.text(
                        index,
                        y_min,
                        "0",
                        ha="center",
                        va="bottom",
                        fontsize=8,
                    )
            ax.set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
            # Keep a tick slot for a zero-height bar too; otherwise autoscaling
            # can clip or shift the label of the zero setup.
            ax.set_xlim(-0.55, len(labels) - 0.45)
            ax.set_title(f"{setting}: {metric_title}", fontsize=10)
            ax.set_ylabel("mean ± std")
            ax.grid(axis="y", which="both", alpha=0.25)
    fig.suptitle(
        f"{title or 'cost-accounting work'} (mean ± sample std over {len(experiment.seeds)} seeds)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_cost_time_results(
    experiment: ExperimentLike,
    *,
    store: RunStore,
    output_dir: str | Path = "results/frozen",
    result_prefix: str = "",
    title: str | None = None,
    single_event_labels: Iterable[str] = (),
    objective_curve_title: str = "objective: best cost over time",
    secondary_curve_title: str = "space length: best path length over time",
    objective_filename: str = "anytime_objective.png",
    secondary_filename: str = "anytime_space.png",
) -> Path:
    """Display quality tables and save the two cost-vs-time curves."""
    out_dir = _experiment_output_dir(experiment, output_dir, result_prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    experiment.quality.to_csv(out_dir / "quality.csv", index=False)

    display(experiment.quality)
    invalid = experiment.frame[~experiment.frame["valid_solved"]][
        [
            "label",
            "seed",
            "status",
            "solved",
            "valid_path",
            "validation_reason",
        ]
    ]
    if not invalid.empty:
        print("Runs without a valid solution:")
        display(invalid)

    max_time = _time_horizon(experiment)
    grid = np.geomspace(1e-3, max_time * 1.06, 200)
    _plot_curves(
        experiment,
        store,
        grid,
        "objective",
        out_dir / objective_filename,
        title=title or experiment.name,
        curve_title=objective_curve_title,
        single_event_labels=single_event_labels,
    )
    _plot_curves(
        experiment,
        store,
        grid,
        "space",
        out_dir / secondary_filename,
        title=title or experiment.name,
        curve_title=secondary_curve_title,
        single_event_labels=single_event_labels,
    )
    return out_dir


def plot_path_results(
    experiment: ExperimentLike,
    *,
    store: RunStore,
    output_dir: str | Path = "results/frozen",
    result_prefix: str = "",
    setup_labels: Iterable[str] | None = None,
    title: str | None = None,
    objective_column: str = "objective_cost",
    secondary_column: str = "space_length",
    objective_label: str = "objective",
    secondary_label: str = "space length",
    notebook_dir: str | Path | None = None,
) -> Path:
    """Save/display the best valid path for each setup.

    Rendering comes from the task interface: ``task.plot_path``,
    ``task.animate_path``, and the optional ``task.plot_path_3d``. The base
    Task supplies generic 2-D renderers; environments such as Moonwalker
    override them with their own heatmap/animation/3-D methods.
    """
    out_dir = _experiment_output_dir(experiment, output_dir, result_prefix)
    path_dir = out_dir / "paths"
    path_dir.mkdir(parents=True, exist_ok=True)
    selected = set(setup_labels) if setup_labels is not None else None
    prefix = f"{title}: " if title else ""

    for setup in experiment.setups:
        if selected is not None and setup.label not in selected:
            continue
        candidates = experiment.frame[
            (experiment.frame["label"] == setup.label) & experiment.frame["valid_solved"]
        ]
        if candidates.empty:
            continue
        best = candidates.sort_values(objective_column).iloc[0]
        path = store.path(best["run_id"])
        if path is None:
            continue
        slug = slugify(setup.label)
        path_title = (
            f"{prefix}{setup.label}: "
            f"{objective_label} {best[objective_column]:.3f}, "
            f"{secondary_label} {best[secondary_column]:.3f}"
        )

        fig = experiment.task.plot_path(path, title=path_title)
        fig.savefig(path_dir / f"{slug}_path.png", dpi=150, bbox_inches="tight")
        plt.show()
        plt.close(fig)

        gif = path_dir / f"{slug}.gif"
        experiment.task.animate_path(path, gif, title=path_title)
        plt.close("all")
        display(Image(filename=str(gif)))

        fig_3d = experiment.task.plot_path_3d(path, title=path_title)
        if fig_3d is not None:
            html_path = path_dir / f"{slug}_3d.html"
            fig_3d.write_html(html_path, include_plotlyjs="cdn")
            if notebook_dir is None:
                link = html_path.as_posix()
            else:
                link = os.path.relpath(html_path, notebook_dir).replace(os.sep, "/")
            display(HTML(f'<a href="{link}">3-D Plotly: {setup.label}</a>'))
    return out_dir


def plot_cost_accounting_results(
    experiment: ExperimentLike,
    setup_labels: Iterable[str],
    *,
    table_labels: Iterable[str] | None = None,
    output_dir: str | Path = "results/frozen",
    result_prefix: str = "",
    title: str | None = None,
) -> Path:
    """Display work tables and plot bars for the requested setup labels.

    The positional ``setup_labels`` list controls the bars. ``table_labels``
    controls the displayed count tables and defaults to the same list.
    """
    out_dir = _experiment_output_dir(experiment, output_dir, result_prefix)
    out_dir.mkdir(parents=True, exist_ok=True)
    experiment.total_counts.to_csv(out_dir / "total_counts.csv", index=False)
    experiment.best_counts.to_csv(out_dir / "best_counts.csv", index=False)
    setup_labels = list(setup_labels)
    table_labels = list(table_labels) if table_labels is not None else setup_labels

    print("Total within budget (mean ± sample std, Python implementations only)")
    display(_display_counter_table(experiment.total_counts, table_labels))
    print("Up to final best solution (mean ± sample std, Python implementations only)")
    display(_display_counter_table(experiment.best_counts, table_labels))
    _plot_accounting_bars(
        experiment,
        setup_labels,
        out_dir / "cost_accounting.png",
        title=title,
    )
    return out_dir


__all__ = [
    "ExperimentLike",
    "plot_cost_accounting_results",
    "plot_cost_time_results",
    "plot_path_results",
    "slugify",
]
