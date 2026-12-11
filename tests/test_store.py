"""Tests for the run store and metrics."""

from __future__ import annotations

import numpy as np

from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task
from planbench.eval.metrics import best_cost_at, summary_table
from planbench.eval.runner import run_many
from planbench.eval.store import RunStore
from planbench.planners import RRTConnect


def test_store_roundtrip_and_cache(tmp_path) -> None:
    task = make_moonwalker_task(flat=True)
    store = RunStore(tmp_path)
    frame = run_many(
        store, [{"cls": RRTConnect, "params": {"range": 0.5}}], task, [0], Budget(max_work=200)
    )
    assert len(frame) == 1
    run_id = frame.iloc[0]["run_id"]
    assert store.exists(run_id)
    assert store.path(run_id) is not None
    events = store.events(run_id)
    assert not events.empty

    # A second identical request must hit the cache, not create a new run.
    again = run_many(
        store, [{"cls": RRTConnect, "params": {"range": 0.5}}], task, [0], Budget(max_work=200)
    )
    assert again.iloc[0]["run_id"] == run_id
    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_best_cost_at_step_function() -> None:
    import pandas as pd

    events = pd.DataFrame({"time": [0.1, 0.5], "work": [1, 2], "cost": [10.0, 8.0]})
    grid = np.array([0.0, 0.1, 0.3, 0.5, 1.0])
    curve = best_cost_at(events, grid)
    assert np.isinf(curve[0])
    assert curve[1] == 10.0
    assert curve[2] == 10.0
    assert curve[3] == 8.0


def test_summary_table_columns(tmp_path) -> None:
    task = make_moonwalker_task(flat=True)
    store = RunStore(tmp_path)
    frame = run_many(
        store, [{"cls": RRTConnect, "params": {"range": 0.5}}], task, [0], Budget(max_work=200)
    )
    table = summary_table(frame)
    assert {"planner", "runs", "solved", "final_cost_med"}.issubset(table.columns)
