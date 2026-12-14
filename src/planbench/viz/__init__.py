"""Visualisation helpers."""

from planbench.viz.anytime import plot_anytime, plot_solve_rate, plot_work_curves
from planbench.viz.legend import place_legend_below
from planbench.viz.moonwalker import (
    animate_moonwalker_path,
    plot_moonwalker_3d,
    plot_moonwalker_map,
)
from planbench.viz.panda_video import plot_panda_path_results
from planbench.viz.planar import animate_path, plot_cost_history, plot_task
from planbench.viz.report import (
    ExperimentLike,
    plot_cost_accounting_results,
    plot_cost_time_results,
    plot_path_results,
    slugify,
)
from planbench.viz.scene3d import plot_mbm_task

__all__ = [
    "ExperimentLike",
    "animate_moonwalker_path",
    "animate_path",
    "place_legend_below",
    "plot_anytime",
    "plot_cost_accounting_results",
    "plot_cost_history",
    "plot_cost_time_results",
    "plot_mbm_task",
    "plot_moonwalker_3d",
    "plot_moonwalker_map",
    "plot_panda_path_results",
    "plot_path_results",
    "plot_solve_rate",
    "plot_task",
    "plot_work_curves",
    "slugify",
]
