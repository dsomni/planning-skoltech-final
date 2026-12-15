"""Audit the frozen study, optionally replaying deterministic trials or screening Panda scenes."""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from planbench.envs.relaxation_queries import QUERY_NAMES, make_query
from planbench.eval.store import RunStore, run_id, source_hash
from planbench.planners import AORRTCStar

if __package__:
    from .run_bound_relaxation import Job, build_jobs
else:
    from run_bound_relaxation import Job, build_jobs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/07_bound_relaxation"
KEYS = ["stage", "environment", "query", "seed", "mode", "budget"]


def screen_panda() -> None:
    """Check all scene requests against the exact backend used by this study."""
    from planbench.envs.mbm import DATA_DIR, PROBLEMS, MBMSpace, load_panda_urdf
    from planbench.envs.mbm.primitives import load_request, load_scene, problem_paths

    model = load_panda_urdf(DATA_DIR / "panda_spherized.urdf")
    rows = []
    for family in PROBLEMS:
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
    if len(frame) != 700 or not frame.groupby("family").size().eq(100).all():
        raise ValueError(f"Expected 700 requests across seven scene families, found {len(frame)}")
    OUT.mkdir(exist_ok=True, parents=True)
    frame["both_valid"] = frame.valid_start & frame.valid_goal
    frame.to_csv(OUT / "panda_endpoints.csv", index=False)
    print(
        frame.groupby("family")[["valid_start", "valid_goal", "goal_in_limits", "both_valid"]].sum()
    )


def _read(name: str) -> pd.DataFrame:
    # Preserve full precision in the final cost comparison across separate CSV files.
    converters = (
        {"cost": float}
        if name.startswith("events")
        else {"final_cost": lambda x: float(x or "nan")}
    )
    return pd.read_csv(OUT / name, dtype={"run_id": str, "source_hash": str}, converters=converters)


def _expected(job: Job, task: dict, fingerprint: str) -> str:
    """Rebuild the cache key from the declared task and planner settings."""
    return run_id(
        dict(
            task=task,
            planner=AORRTCStar.name,
            planner_class=AORRTCStar.__name__,
            seed=job.seed,
            budget=job.limit().to_dict(),
            params=job.params,
            source_hash=fingerprint,
        )
    )


def check_frozen() -> dict:
    """Verify every declared job, matched work starts, event trace and accepted deadline."""
    manifest = json.loads((OUT / "manifest.json").read_text())
    spec = yaml.safe_load((ROOT / "experiments/bound_relaxation.yaml").read_text())
    if not manifest["complete"] or spec != manifest["config"]:
        raise ValueError("Missing or stale full study export")
    queries = json.loads((OUT / "queries.json").read_text())
    data = _read("runs.csv")
    grid = _read("sensitivity.csv")
    trace = _read("events.csv.gz")
    fingerprint = manifest["source_hash"]
    jobs = build_jobs(spec, list(spec["stages"]))
    rows = pd.concat([data, grid], ignore_index=True)
    if len(jobs) != len(rows) or rows.run_id.nunique() != manifest["unique_runs"]:
        raise ValueError("Design and exported counts differ")
    indexed = rows.set_index(["stage", "run_id"])
    if not indexed.index.is_unique:
        raise ValueError("Duplicate run in one stage")
    for job in jobs:
        # A run ID must include the benchmark query, not just its display name.
        name = QUERY_NAMES[job.environment][job.query]
        task = queries["mbm-table_pick-2" if name == "table_pick" else name]
        rid = _expected(job, task, fingerprint)
        row = indexed.loc[(job.stage, rid)]
        if (
            row.variant,
            row["map"],
            row.seed,
            row.budget,
            row["mode"],
            row.task,
            row["query"],
            row.environment,
        ) != (
            job.variant,
            name,
            job.seed,
            job.budget,
            job.mode,
            task["task"],
            job.query,
            job.environment,
        ):
            raise ValueError(f"Mislabelled run {rid}")
    if set(rows.source_hash) != {fingerprint} or not rows.valid_path.all():
        raise ValueError("Mixed source hashes or invalid primary path")
    if (
        not np.isfinite(rows.loc[rows.solved, "final_cost"]).all()
        or rows.loc[~rows.solved, "final_cost"].notna().any()
    ):
        raise ValueError("Invalid solved flag or cost")
    if (rows.loc[rows.variant.isin(["original", "strict"]), "relaxation_activations"] != 0).any():
        raise ValueError("A control activated slack")
    if (rows.relaxed_improvements > rows.relaxed_candidates).any() or (
        rows.relaxation_activations > rows.batches
    ).any():
        raise ValueError("Inconsistent diagnostic counts")
    if (
        rows.loc[rows["mode"] == "work", "iterations"] > rows.loc[rows["mode"] == "work", "budget"]
    ).any():
        raise ValueError("Extension allowance exceeded")
    if not data.groupby(KEYS).variant.agg(set).eq(set(spec["variants"])).all():
        raise ValueError("Unpaired design")
    grouped = trace.groupby("run_id", sort=False)
    counters = ["work", "time", "edge_cost_calls", "edge_bound_calls", "integral_evals"]
    if (grouped.cost.diff() >= 0).any() or np.any(grouped[counters].diff().to_numpy() < 0):
        raise ValueError("Nonmonotone trace")
    first = grouped.first()
    last = grouped.last()
    solved = data[data.solved].set_index("run_id")
    if set(last.index) != set(solved.index):
        raise ValueError("Missing or unexpected traces")
    np.testing.assert_array_equal(solved.final_cost, last.loc[solved.index].cost)
    np.testing.assert_array_equal(solved.first_solution_work, first.loc[solved.index].work)
    np.testing.assert_allclose(solved.first_solution_time, first.loc[solved.index].time, atol=1e-12)
    for mode in ("time", "work"):
        group = solved[solved["mode"] == mode]
        if (last.loc[group.index, mode] > group.budget).any():
            raise ValueError("A solution arrived after the budget")
    work = data[data["mode"] == "work"].copy()
    work["initial_cost"] = work.run_id.map(first.cost)
    if np.any(
        work.groupby(KEYS)[["solved", "initial_cost", "first_solution_work"]]
        .nunique(dropna=False)
        .to_numpy()
        > 1
    ):
        raise ValueError("Methods diverged before the first solution")
    reference = data[data.stage == "reference"]
    paths = json.loads((OUT / "trajectories.json").read_text())
    if len(paths) != reference.solved.sum() or {p["run_id"] for p in paths} != set(
        reference.loc[reference.solved, "run_id"]
    ):
        raise ValueError("Missing reference trajectories")
    return dict(
        source_hash=fingerprint,
        unique_runs=rows.run_id.nunique(),
        design_rows=len(rows),
        main_rows=len(data),
        sensitivity_rows=len(grid),
        reused=len(rows) - rows.run_id.nunique(),
        stage_rows={s: len(g) for s, g in rows.groupby("stage")},
        events=len(trace),
        paired_work_groups=work.groupby(KEYS).ngroups,
        reference_paths=len(paths),
        invalid_primary_paths=int((~rows.valid_path).sum()),
        late_events=0,
    )


def _replay_one(job: Job) -> str:
    """Verify a full extension-limited trace in an empty temporary store."""
    with tempfile.TemporaryDirectory() as directory:
        store = RunStore(directory)
        rec = store.run(
            AORRTCStar,
            make_query(job.environment, job.split, job.query),
            job.seed,
            job.limit(),
            **job.params,
        )
        rid = rec["run_id"]
        frozen = _read("runs.csv").set_index("run_id").loc[rid]
        for key in [
            "iterations",
            "batches",
            "relaxation_activations",
            "relaxed_candidates",
            "relaxed_improvements",
            "collision_checks",
            "solved",
            "status",
        ]:
            if rec[key] != frozen[key]:
                raise ValueError(f"Replay mismatch for {rid}, {key}")
        actual = store.events(rid)
        trace = _read("events.csv.gz")
        expected = trace[trace.run_id == rid]
        if len(actual) != len(expected):
            raise ValueError(f"Different trace length for {rid}")
        if len(actual):
            for key in ["work", "edge_bound_calls", "edge_cost_calls", "integral_evals"]:
                np.testing.assert_array_equal(actual[key], expected[key])
            np.testing.assert_allclose(actual.cost, expected.cost, rtol=1e-12, atol=1e-12)
        return rid


def replay() -> int:
    """Replay seed 100 for all seven variants on every work-limited test task."""
    manifest = json.loads((OUT / "manifest.json").read_text())
    if manifest["source_hash"] != source_hash():
        raise ValueError("Source files differ from the measured implementation")
    subset = [job for job in build_jobs(manifest["config"], ["work"]) if job.seed == 100]
    with ProcessPoolExecutor(max_workers=7) as pool:
        return len(set(pool.map(_replay_one, subset)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-panda", action="store_true", help="Only screen all Panda scene endpoints"
    )
    parser.add_argument(
        "--replay", action="store_true", help="Also rerun the held-out work trials for seed 100"
    )
    args = parser.parse_args()
    if args.screen_panda:
        screen_panda()
    else:
        audit = check_frozen()
        if args.replay:
            audit["work_traces_replayed"] = replay()
            (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        print(json.dumps(audit, indent=2))
