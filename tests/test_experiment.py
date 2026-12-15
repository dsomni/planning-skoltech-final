"""Generic experiment runner and report-helper smoke tests."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import numpy as np

from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task
from planbench.eval import Experiment, RunStore, Setup, anytime_curves, run_experiment
from planbench.planners import RRTConnect
from planbench.viz import (
    plot_cost_accounting_results,
    plot_cost_time_results,
    slugify,
)


def test_generic_run_experiment_keeps_setup_labels_and_columns(tmp_path) -> None:
    task = make_moonwalker_task(flat=True)
    setups = (
        Setup("wide", RRTConnect, {"range": 0.5}),
        Setup("narrow", RRTConnect, {"range": 0.3}),
    )
    store = RunStore(tmp_path / "runs")
    experiment = run_experiment(
        task,
        setups,
        "generic",
        store=store,
        seeds=(0,),
        budget=Budget(max_work=5000),
    )
    assert isinstance(experiment, Experiment)
    assert set(experiment.frame["label"]) == {"wide", "narrow"}
    assert {"objective_cost", "space_length"} <= set(experiment.frame.columns)
    assert {"objective_cost_med", "space_length_med"} <= set(experiment.quality.columns)
    assert set(experiment.total_counts["label"]) == {"wide", "narrow"}

    # Grouping by setup label, not planner class name, must keep two setups
    # of the same RRTConnect class distinct in the anytime curves.
    grid = np.geomspace(1e-3, 1.0, 20)
    curves = anytime_curves(store, experiment.frame, grid, group_column="label")
    assert set(curves) == {"wide", "narrow"}


def test_report_helpers_use_generic_result_columns(tmp_path) -> None:
    task = make_moonwalker_task(flat=True)
    setups = (Setup("only", RRTConnect, {"range": 0.5}),)
    store = RunStore(tmp_path / "runs")
    experiment = run_experiment(
        task,
        setups,
        "report",
        store=store,
        seeds=(0,),
        budget=Budget(max_work=5000),
    )
    output_dir = tmp_path / "frozen"
    plot_cost_time_results(
        experiment,
        store=store,
        output_dir=output_dir,
    )
    plot_cost_accounting_results(
        experiment,
        ("only",),
        table_labels=("only",),
        output_dir=output_dir,
    )
    out = output_dir / "report"
    for name in (
        "quality.csv",
        "anytime_objective.png",
        "anytime_space.png",
        "total_counts.csv",
        "best_counts.csv",
        "cost_accounting.png",
    ):
        assert (out / name).is_file()


def test_slugify_maps_asterisk_to_star() -> None:
    assert slugify("AORRTC*") == "aorrtc_star"
    assert slugify("RRT-Connect-i") == "rrt-connect-i"
