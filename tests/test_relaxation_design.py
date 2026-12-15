"""Regression checks for the shared map study and its paired statistics."""

from collections import Counter

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.analyze_relaxation import convergence, summaries
from scripts.build_bound_report import sign_checks
from scripts.run_bound_relaxation import SPEC, build_jobs


def test_seven_settings_have_the_same_reference_grid():
    """Each reference comparison covers 20 seeds on five fixed task instances."""
    spec = yaml.safe_load(SPEC.read_text())
    jobs = build_jobs(spec, list(spec["stages"]))
    assert Counter(j.stage for j in jobs) == {
        "reference": 700,
        "work": 700,
        "short": 1400,
        "pilot": 252,
        "sensitivity": 90,
    }
    by_cell = Counter((j.environment, j.query, j.seed) for j in jobs if j.stage == "reference")
    assert len(by_cell) == 100 and set(by_cell.values()) == {7}
    for job in jobs:
        if job.stage == "reference":
            assert job.mode == "time"
            assert job.budget == (12 if job.environment == "panda" else 10)
            assert job.params["batch_size"] == (None if job.variant == "original" else 128)
    identities = {
        (j.environment, j.query, j.seed, j.mode, j.budget, tuple(sorted(j.params.items())))
        for j in jobs
    }
    assert len(identities) == 3136


def _observation(seed, policy, cost):
    return dict(
        stage="reference",
        split="test",
        environment="moonwalker",
        map="mountain",
        query=0,
        mode="time",
        budget=10,
        variant=policy,
        seed=seed,
        run_id=f"{policy}-{seed}",
        final_cost=cost,
        solved=np.isfinite(cost),
        relaxation_activations=0,
        relaxed_candidates=0,
        relaxed_improvements=0,
        first_solution_time=0.1,
        first_solution_work=1,
        shortcut_time=0,
        iterations=2,
        collision_checks=3,
    )


def test_partial_pairs_keep_failure_in_denominator():
    """A missing outcome cannot become a win or disappear from solve rates."""
    records = [_observation(i, "strict", 10.0) for i in range(3)]
    records.extend(_observation(i, "adaptive", c) for i, c in enumerate([8.0, np.nan, np.nan]))
    frame = summaries(pd.DataFrame(records))
    adaptive = frame[frame.variant == "adaptive"].iloc[0]
    assert (adaptive.wins, adaptive.pairs, adaptive.solved, adaptive.runs) == (1, 1, 1, 3)
    assert np.isinf(adaptive.all_trial_cost)
    assert adaptive.saving_pct == pytest.approx(20)


def test_configuration_length_does_not_skip_an_intermediate_record():
    """Two events in a single grid cell can have opposite rankings on cost and length."""
    frame = pd.DataFrame([_observation(0, "original", 8.0)])
    events = pd.DataFrame(
        {
            "run_id": ["original-0"] * 2,
            "time": [0.001, 0.002],
            "cost": [10.0, 8.0],
            "path_length": [4.0, 7.0],
        }
    )
    curves = convergence(frame, events)
    assert np.isinf(curves.iloc[0]["median"])
    assert curves.iloc[-1]["median"] == 8
    assert curves.iloc[-1].length_median == 4


def test_holm_counts_tied_tasks_without_claiming_an_effect():
    """The all-win sign test is two-sided and the two-task correction doubles it."""
    table = pd.DataFrame(
        [
            dict(
                map=name,
                variant="adaptive",
                pairs=10,
                wins=w,
                ties=10 - w,
                losses=0,
                saving_pct=0.0,
            )
            for name, w in [("slalom", 0), ("mountain", 10)]
        ]
    )
    checks = sign_checks(table).set_index("map")
    assert checks.loc["slalom", "p_holm"] == 1.0
    assert checks.loc["mountain", "p_holm"] == pytest.approx(4 / 1024)
