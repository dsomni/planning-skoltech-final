"""Repeat the studies of the final report after the repeated-step fix in CONNECT.

Every study keeps the settings of its notebook or script. Only the two pilot
studies use 20 seeds instead of 3. The results go to
``results/frozen/connect_fix/``; the original results are not changed.

Usage: python scripts/rerun_connect_fix.py terrain pilots bound ablation --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "frozen" / "connect_fix"
sys.path.insert(0, str(ROOT / "scripts"))


def terrain(workers: int) -> None:
    """Notebook 06: ten planners, three maps, 20 seeds, 10 s."""
    from planbench.viz.aorrtc_ablation import moonwalker_runs as runs

    runs.FROZEN = OUT / "terrain"
    frame = runs.run_all(list(runs.PLANNERS), seeds=range(20), max_time=10, workers=workers)
    runs.save(frame, "runs")
    frame.to_pickle(ROOT / "results" / "runs" / "connect_fix_terrain.pkl")
    curves = [
        {"map": r["map"], "planner": r["planner"], "seed": r["seed"], "curve": r["curve"]}
        for r in frame.to_dict("records")
    ]
    (runs.FROZEN / "curves.json").write_text(json.dumps(curves))
    team = frame[frame.planner.isin(runs.TEAM)]
    runs.show_convergence(team, max_time=10, save="convergence.png")
    runs.show_paths(team, ["AORRTC*", "AORRTC-r", "AORRTC-i"], save="paths.png")
    runs.effort_table(team).to_csv(runs.FROZEN / "effort.csv")


PILOTS = ("AORRTC-i", "AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect")


@lru_cache(maxsize=4)
def _pilot_task(study: str):
    if study == "slalom":
        from planbench.envs import load_se2_map, make_se2_task_from_map

        return make_se2_task_from_map(
            load_se2_map(ROOT / "data" / "piano" / "slalom"),
            rotation_weight=6.0,
            estimator_rotation_weight=1.0,
        )
    from planbench.envs.mbm import make_mbm_task

    return make_mbm_task(
        "table_pick",
        2,
        true_cost="end_effector",
        estimator="end_effector_endpoint",
        rotation_weight=2.0,
        quadrature_nodes=16,
    )


def _pilot(job: tuple[str, str, int]) -> dict:
    from planbench.core.path import path_length
    from planbench.core.planner import Budget
    from planbench.core.validate import validate_path
    from planbench.planners import AORRTCI, AORRTCR, AORRTCRS, AORRTCStar, RRTConnect

    study, label, seed = job
    task = _pilot_task(study)
    classes = dict(zip(PILOTS, (AORRTCI, AORRTCR, AORRTCRS, AORRTCStar, RRTConnect), strict=True))
    params: dict = {"range": 0.5}
    if label == "RRT-Connect":
        params["simplify"] = True
    if label == "AORRTC-i" and study == "slalom":
        params["validity_resolution"] = 1e-3
    limit = 10.0 if study == "slalom" else 12.0
    result = classes[label](task, seed=seed, **params).solve(Budget(max_time=limit))
    path = result.best_path
    valid = (
        path is not None
        and validate_path(task.space, task.objective, path, start=task.start, goal=task.goal).valid
    )
    return {
        "study": study,
        "planner": label,
        "seed": seed,
        "valid": valid,
        "cost": task.objective.path_cost(path) if valid else np.inf,
        "length": path_length(task.space, path) if valid else np.inf,
        "first_time": result.events[0].time if valid else np.inf,
        "last_time": result.events[-1].time if valid else np.inf,
        "events": len(result.events),
    }


def pilots(workers: int) -> None:
    """Notebooks 02 and 03 with 20 seeds."""
    jobs = [
        (study, label, seed)
        for study in ("slalom", "table_pick")
        for label in PILOTS
        if study == "slalom" or label != "RRT-Connect"
        for seed in range(20)
    ]
    _save(_pool(_pilot, jobs, workers), "pilots")


def _parity(job: tuple[str, int]) -> dict:
    from planbench.core.planner import Budget
    from planbench.envs import make_moonwalker_task
    from planbench.planners import AORRTCI, AORRTCStar

    label, seed = job
    task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
    planner = {"AORRTC*": AORRTCStar, "AORRTC-i": AORRTCI}[label]
    cost = planner(task, seed=seed, range=0.5).solve(Budget(max_time=10.0)).best_cost
    return {"planner": label, "seed": seed, "cost": cost}


def parity(workers: int) -> None:
    """Our planner and OMPL on a flat map with one disc: 20 seeds, 10 s."""
    _save(
        _pool(_parity, [(p, s) for p in ("AORRTC*", "AORRTC-i") for s in range(20)], workers),
        "parity",
    )


def ablation(workers: int) -> None:
    """Notebook 05: seven variants, 15 problems, 10 seeds, 10 s."""
    from planbench.planners import AORRTCParams
    from planbench.viz.aorrtc_ablation import ablation as tables
    from planbench.viz.aorrtc_ablation import helpers

    helpers.CACHE = ROOT / "results" / "runs" / "connect_fix_ablation"
    helpers.CACHE.mkdir(parents=True, exist_ok=True)
    variants = {
        "full": AORRTCParams(sampler="direct"),
        "rejection sampling": AORRTCParams(sampler="rejection"),
        "alpha = 0.25": AORRTCParams(sampler="direct", metric_alpha=0.25),
        "alpha = 4": AORRTCParams(sampler="direct", metric_alpha=4.0),
        "no cheaper parent": AORRTCParams(sampler="direct", resample=False),
        "no shortcutting": AORRTCParams(sampler="direct", simplify=False),
    }
    problems = [
        f"{scene}/{i}" for scene in ("box", "bookshelf_small", "table_pick") for i in range(2, 7)
    ]
    frame = helpers.run_experiment(
        variants, problems, seeds=range(10), max_time=10, workers=workers
    )
    _save(tables.add_official_placement(frame, 10, workers).drop(columns="curve"), "ablation")


def bound(workers: int) -> None:
    """Notebook 07: the deadline, short-deadline and fixed-work stages."""
    import yaml
    from analyze_relaxation import accounting, load_events, load_runs, summaries
    from run_bound_relaxation import SPEC, _run, build_jobs, export

    spec, folder = yaml.safe_load(SPEC.read_text()), OUT / "bound"
    jobs = build_jobs(spec, ["reference", "short", "work"])
    order = np.random.default_rng(20261215).permutation(len(jobs))
    with ProcessPoolExecutor(workers) as pool:
        for k, _ in enumerate(pool.map(_run, [jobs[i] for i in order]), 1):
            if k % 200 == 0:
                print(f"bound {k}/{len(jobs)}", flush=True)
    export(jobs, workers, spec=spec, out=folder)
    data = load_runs(folder / "runs.csv")
    summaries(data).to_csv(folder / "summary.csv", index=False)
    summaries(data, "original").to_csv(folder / "vs_original.csv", index=False)
    accounting(data, load_events(folder / "events.csv.gz", data)).to_csv(
        folder / "accounting.csv", index=False
    )


@lru_cache(maxsize=16)
def _seeding_tasks() -> dict:
    import benchmark_dense_seed as bench

    from planbench.envs import load_se2_map, make_se2_task_from_map

    options = argparse.Namespace(
        env=["moonwalker", "panda"],
        panda_indices=[2],
        rotation_weight=1.0,
        extra_tasks=None,
        task_filter=None,
    )
    found = {label: factory for label, factory, _ in bench.tasks(options)}
    for name in ("easy", "medium", "hard"):
        # These maps were removed from data/piano after the original study.
        path = OUT / "se2_maps" / name / "map.json"
        found[f"se2/{name}"] = lambda p=path: make_se2_task_from_map(
            load_se2_map(p), rotation_weight=1.0
        )
    return found


def _seeding(job: tuple[str, str, int]) -> dict:
    import benchmark_dense_seed as bench

    from planbench.core.planner import Budget

    label, mode, seed = job
    limit = Budget(max_time=30.0, max_work=20000)
    row, _ = bench.trial(label, _seeding_tasks()[label], 0.5, mode, seed, limit)
    return row


def seeding(workers: int) -> None:
    """Path seeding: six variants and the unseeded planner, 13 tasks, seeds 20-49."""
    import benchmark_dense_seed as bench

    jobs = [(t, m, s) for t in _seeding_tasks() for m in bench.MODES for s in range(20, 50)]
    _save(_pool(_seeding, jobs, workers), "seeding")


def _pool(run, jobs: list, workers: int) -> pd.DataFrame:
    """Run the jobs in random order, so that no method gets a busier machine."""
    start, order = time.perf_counter(), np.random.default_rng(0).permutation(len(jobs))
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, row in zip(order, pool.map(run, [jobs[i] for i in order]), strict=True):
            rows[i] = row
            if len(rows) % 200 == 0:
                print(f"{len(rows)}/{len(jobs)} {time.perf_counter() - start:.0f} s", flush=True)
    return pd.DataFrame([rows[i] for i in range(len(jobs))])


def _save(frame: pd.DataFrame, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.8g")
    print(f"saved {name}: {len(frame)} rows", flush=True)


STUDIES = {
    "terrain": terrain,
    "pilots": pilots,
    "parity": parity,
    "bound": bound,
    "ablation": ablation,
    "seeding": seeding,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", nargs="+", choices=STUDIES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for study in args.studies:
        STUDIES[study](args.workers)
