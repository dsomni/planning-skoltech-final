"""Audit the frozen study, optionally replaying deterministic trials or screening Panda scenes."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from planbench.core.planner import Budget
from planbench.core.validate import validate_path
from planbench.envs.relaxation_queries import make_query
from planbench.eval.store import RunStore, source_hash
from planbench.planners import AORRTC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/relaxation"
KEYS = ["stage", "environment", "query", "seed", "mode", "budget"]


def screen_panda() -> None:
    """Check all scene requests against the exact backend used by this study."""
    from planbench.envs.mbm import DATA_DIR, MBMSpace, load_panda_urdf
    from planbench.envs.mbm.primitives import load_request, load_scene, problem_paths

    model = load_panda_urdf(DATA_DIR / "panda_spherized.urdf")
    rows = []
    for family in ("bookshelf_small", "table_pick", "box", "cage"):
        folder = DATA_DIR / "problems" / f"{family}_panda"
        for file in sorted(folder.glob("request*.yaml")):
            index = int(file.stem.removeprefix("request"))
            scene, request = problem_paths(folder.parent, family, index)
            space = MBMSpace(model, load_scene(scene), problem=family, index=index)
            start, goal = load_request(request, model.joint_names)
            rows.append(
                dict(
                    family=family,
                    request=index,
                    valid_start=space.is_valid(start),
                    valid_goal=space.is_valid(goal),
                    goal_in_limits=space.contains(goal),
                    goal_clearance_m=space.clearance(goal),
                )
            )
    frame = pd.DataFrame(rows)
    if len(frame) != 400:
        raise ValueError(f"Expected 400 requests across four scene families, found {len(frame)}")
    OUT.mkdir(exist_ok=True, parents=True)
    frame["both_valid"] = frame.valid_start & frame.valid_goal
    frame.to_csv(OUT / "panda_endpoints.csv", index=False)
    print(
        frame.groupby("family")[["valid_start", "valid_goal", "goal_in_limits", "both_valid"]].sum()
    )


def check_frozen() -> dict:
    """Verify coverage, valid costs, paired first solutions and event monotonicity."""
    manifest = json.loads((OUT / "manifest.json").read_text())
    spec = yaml.safe_load((ROOT / "experiments/bound_relaxation.yaml").read_text())
    if not manifest["complete"] or spec != manifest["config"]:
        raise ValueError("Missing or stale full study export")
    # Parse costs identically in both exports, including nearly equal improvements.
    data = pd.read_csv(
        OUT / "runs.csv",
        dtype={"run_id": str},
        converters={"final_cost": lambda x: float(x or "nan")},
    )
    grid = pd.read_csv(OUT / "sensitivity.csv", dtype={"run_id": str})
    events = pd.read_csv(OUT / "events.csv.gz", dtype={"run_id": str}, converters={"cost": float})
    if set(data.source_hash) != {manifest["source_hash"]} or set(grid.source_hash) != {
        manifest["source_hash"]
    }:
        raise ValueError("Mixed source versions")
    variants = set(spec["variants"])
    if data.run_id.duplicated().any() or grid.run_id.duplicated().any():
        raise ValueError("Duplicate run ID within a table")
    if len(set(grid.run_id) & set(data.run_id)) != 10:
        raise ValueError("Expected ten reused development runs in the sensitivity grid")
    if (
        len(data) != 4830
        or len(grid) != 90
        or not data.groupby(KEYS).variant.agg(set).eq(variants).all()
    ):
        raise ValueError("Missing or unpaired main design points")
    if not grid.groupby(["environment", "seed"]).size().eq(9).all():
        raise ValueError("Incomplete adaptive grid")
    if not data.valid_path.all() or not grid.valid_path.all():
        raise ValueError("A path failed independent validation")
    strict = data.variant.isin(["original", "strict"])
    if data.loc[strict, "relaxation_activations"].any():
        raise ValueError("A strict policy activated slack")
    if not (data.relaxed_improvements <= data.relaxed_candidates).all():
        raise ValueError("More shortcut wins than candidates")
    if (
        not np.isfinite(data.loc[data.solved, "final_cost"]).all()
        or data.loc[~data.solved, "final_cost"].notna().any()
    ):
        raise ValueError("Success flag and cost disagree")
    by_run = events.groupby("run_id", sort=False)
    if (
        (by_run.cost.diff() >= 0).any()
        or (by_run.work.diff() < 0).any()
        or (by_run.time.diff() < 0).any()
    ):
        raise ValueError("Nonmonotone trace")
    last = by_run.last()
    solved = data[data.solved].set_index("run_id").sort_index()
    if set(last.index) != set(solved.index):
        raise ValueError("Missing or unexpected traces")
    np.testing.assert_array_equal(solved.final_cost, last.sort_index().cost)
    for mode in ("time", "work"):
        group = solved[solved["mode"] == mode]
        if (last.loc[group.index, mode] > group.budget).any():
            raise ValueError("Late solution")
    first = by_run.first()
    work = data[data["mode"] == "work"].copy()
    work["initial_cost"] = work.run_id.map(first.cost)
    # No policy choice is made before the first path, so work-limited rows
    # must share exactly the same initial result, including unsolved cases.
    if (
        work.groupby(KEYS)[["solved", "initial_cost", "first_solution_work"]]
        .nunique(dropna=False)
        .gt(1)
        .any()
        .any()
    ):
        raise ValueError("Methods diverged before their first feasible solution")
    paths = json.loads((OUT / "trajectories.json").read_text())
    for example in paths:
        job = solved.loc[example["run_id"]]
        task = make_query(job.environment, job.split, int(job["query"]))
        checked = validate_path(
            task.space,
            task.objective,
            np.asarray(example["path"]),
            start=task.start,
            goal=task.goal,
        )
        if not checked.valid or not np.isclose(checked.cost, job.final_cost):
            raise ValueError("Invalid plotted trajectory")
    return dict(
        source_hash=manifest["source_hash"],
        unique_runs=len(set(data.run_id) | set(grid.run_id)),
        main_rows=len(data),
        sensitivity_rows=len(grid),
        reused_rows=10,
        events=len(events),
        paired_work_groups=work.groupby(KEYS).ngroups,
        plotted_paths_verified=len(paths),
        invalid_paths=int((~data.valid_path).sum()),
        solved=int(data.solved.sum()),
    )


def check_panda_work() -> dict:
    """Audit the supplemental paired test separately from the original schedule."""
    directory = OUT / "panda_work"
    work = pd.read_csv(directory / "runs.csv", dtype={"run_id": str})
    events = pd.read_csv(
        directory / "events.csv.gz", dtype={"run_id": str}, converters={"cost": float}
    )
    manifest = json.loads((OUT / "manifest.json").read_text())
    variants = {"original", "strict", "adaptive"}
    if (
        len(work) != 180
        or work.run_id.duplicated().any()
        or set(work.source_hash) != {manifest["source_hash"]}
        or set(work.environment) != {"panda"}
        or set(work["query"]) != {0, 1, 2}
        or set(work.seed) != set(range(100, 120))
        or set(work.budget) != {1000}
        or set(work["mode"]) != {"work"}
        or not work.valid_path.all()
        or (work.iterations > work.budget).any()
    ):
        raise ValueError("Invalid Panda follow-up schedule or paths")
    trace = events.groupby("run_id")
    if (
        (trace.cost.diff() >= 0).any()
        or (trace.work.diff() < 0).any()
        or (events.work > 1000).any()
    ):
        raise ValueError("Invalid Panda follow-up trace")
    work["initial_cost"] = work.run_id.map(trace.first().cost)
    pairs = work.groupby(["query", "seed"])
    if (
        pairs.ngroups != 60
        or not pairs.variant.agg(set).eq(variants).all()
        or np.any(
            pairs[["solved", "initial_cost", "first_solution_work"]]
            .nunique(dropna=False)
            .to_numpy()
            > 1
        )
        or set(work.loc[work.solved, "run_id"]) != set(events.run_id)
    ):
        raise ValueError("Panda follow-up groups did not share the first solution")
    solved = work[work.solved].set_index("run_id")
    np.testing.assert_allclose(solved.final_cost, trace.last().loc[solved.index].cost, rtol=1e-12)
    return dict(
        unique_runs=len(work), paired_work_groups=pairs.ngroups, solved=int(work.solved.sum())
    )


def replay() -> int:
    """Re-run seed 100 on query 0 for each work-limited held-out environment and policy."""
    frame = pd.read_csv(OUT / "runs.csv", dtype={"run_id": str})
    subset = frame[(frame.stage == "heldout") & (frame.seed == 100) & (frame["query"] == 0)]
    events = pd.read_csv(OUT / "events.csv.gz", dtype={"run_id": str}, converters={"cost": float})
    spec = yaml.safe_load((ROOT / "experiments/bound_relaxation.yaml").read_text())
    if len(subset) != 14 or set(subset.source_hash) != {source_hash()}:
        raise ValueError("Expected 14 trials with matching planner implementation")
    with tempfile.TemporaryDirectory() as directory:
        store = RunStore(directory)
        for row in subset.itertuples():
            params = {
                **spec["common"],
                "batch_size": spec["batch_size"],
                **spec["variants"][row.variant],
            }
            rec = store.run(
                AORRTC,
                make_query(row.environment, row.split, row.query),
                row.seed,
                Budget(max_work=int(row.budget)),
                **params,
            )
            if rec["run_id"] != row.run_id:
                raise ValueError("Config fingerprint changed")
            for key in (
                "iterations",
                "batches",
                "relaxation_activations",
                "relaxed_candidates",
                "relaxed_improvements",
                "collision_checks",
            ):
                if rec[key] != getattr(row, key):
                    raise ValueError(f"Replay mismatch for {row.run_id}: {key}")
            expected = events[events.run_id == row.run_id]
            actual = store.events(row.run_id)
            np.testing.assert_array_equal(actual.work, expected.work)
            np.testing.assert_allclose(actual.cost, expected.cost, rtol=1e-12, atol=1e-12)
    return len(subset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-panda", action="store_true", help="Only audit MotionBenchMaker endpoints"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Also rerun representative work-limited trials"
    )
    args = parser.parse_args()
    if args.screen_panda:
        screen_panda()
    else:
        audit = check_frozen()
        if (OUT / "panda_work/runs.csv").exists():
            audit["panda_work_followup"] = check_panda_work()
        if args.replay:
            audit["work_traces_replayed"] = replay()
            (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
