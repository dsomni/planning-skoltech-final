"""Run, resume and export the Duvan cost-bound study from the repository root."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from planbench.core.planner import Budget
from planbench.envs.relaxation_queries import make_query
from planbench.eval.store import RunStore, build_config, run_id, source_hash
from planbench.planners import AORRTC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/relaxation"
SPEC = ROOT / "experiments/bound_relaxation.yaml"


@dataclass(frozen=True)
class Job:
    """One seed, query, planner and independent time or work limit."""

    stage: str
    environment: str
    split: str
    query: int
    seed: int
    mode: str
    budget: float
    variant: str
    params: dict[str, Any]

    def limit(self) -> Budget:
        """Use exactly one resource axis to define the adaptive schedule."""
        if self.mode == "time":
            return Budget(max_time=float(self.budget))
        return Budget(max_work=int(self.budget))


def build_jobs(spec: dict, stages: list[str]) -> list[Job]:
    """Expand the design without considering any observed costs."""
    jobs = []
    for stage in stages:
        design = spec["stages"][stage]
        mode = "time" if "time" in design else "work"
        variants = list(spec["variants"].items())
        if stage == "sensitivity":
            variants = [
                ("adaptive", dict(bound_policy="adaptive", epsilon=eps, saturation=sat))
                for eps, sat in product(design["epsilon"], design["saturation"])
            ]
        for env, query, seed, budget, (variant, overrides) in product(
            design["environments"], design["queries"], design["seeds"], design[mode], variants
        ):
            params = {**spec["common"], "batch_size": spec["batch_size"], **overrides}
            jobs.append(
                Job(stage, env, design["split"], query, seed, mode, budget, variant, params)
            )
    return jobs


@lru_cache(maxsize=32)
def _task(environment: str, split: str, query: int):
    # Each worker runs serially. Planner.solve resets the objective counters each time.
    return make_query(environment, split, query)


def _identity(job: Job) -> str:
    task = _task(job.environment, job.split, job.query)
    return run_id(build_config(task, AORRTC, job.seed, job.limit(), job.params))


def _run(job: Job) -> str:
    store = RunStore(ROOT / "results")
    task = _task(job.environment, job.split, job.query)
    record = store.run(AORRTC, task, job.seed, job.limit(), **job.params)
    return record["run_id"]


def _write_json(out: Path, name: str, data: Any) -> None:
    (out / name).write_text(json.dumps(data, indent=2, default=str, allow_nan=False) + "\n")


def export(jobs: list[Job], workers: int, *, spec: dict, out: Path, partial: bool = False) -> None:
    """Audit the stored events and export only configurations in the current design."""
    store = RunStore(ROOT / "results")
    rows, events, trajectories, sensitivity = [], [], [], []
    queries = {}
    seen = set()
    for job in jobs:
        rid = _identity(job)
        if partial and not store.exists(rid):
            continue
        rec = store.record(rid)
        meta = store.meta(rid)
        conf = store.config(rid)
        if run_id(conf) != rid or rec["run_id"] != rid or meta["source_hash"] != source_hash():
            raise ValueError(f"Stale or inconsistent result: {rid}")
        queries[rec["task"]] = conf["task"]
        history = [
            json.loads(line)
            for line in (store.run_dir(rid) / "events.jsonl").read_text().splitlines()
        ]
        previous = float("inf")
        for event in history:
            if not (0 <= event[job.mode] <= job.budget and 0 <= event["cost"] < previous):
                raise ValueError(f"Invalid event at {rid}: {event[job.mode]} / {job.budget}")
            previous = event["cost"]
        if bool(history) != rec["solved"] or (history and previous != rec["final_cost"]):
            raise ValueError(f"Inconsistent event history: {rid}")
        if job.mode == "work" and rec["iterations"] > job.budget:
            raise ValueError(f"Work overrun: {rid}")
        if (
            rec["relaxed_improvements"] > rec["relaxed_candidates"]
            or rec["relaxation_activations"] > rec["batches"]
        ):
            raise ValueError(f"Inconsistent relaxation counters: {rid}")
        row = dict(rec)
        row.pop("params")
        row.update(
            stage=job.stage,
            environment=job.environment,
            split=job.split,
            query=job.query,
            mode=job.mode,
            budget=job.budget,
            variant=job.variant,
            source_hash=source_hash(),
            wall_time=meta["wall_time"],
            batch_size=job.params.get("batch_size"),
            epsilon=job.params.get("epsilon", 0),
            saturation=job.params.get("saturation"),
        )
        if not rec["valid_path"]:
            row.update(solved=False, final_cost=None)
        if job.stage == "sensitivity":
            sensitivity.append(row)
            continue
        if rid in seen:
            raise ValueError(f"Duplicate main run: {rid}")
        seen.add(rid)
        rows.append(row)
        if row["solved"]:
            events.extend(
                dict(run_id=rid, **{k: e[k] for k in ("time", "work", "cost", "kind")})
                for e in history
            )
            if job.mode == "time" and job.budget == 1 and job.query == 0 and job.seed == 100:
                trajectories.append(
                    {
                        **{
                            k: row[k]
                            for k in (
                                "run_id",
                                "environment",
                                "split",
                                "query",
                                "seed",
                                "variant",
                                "mode",
                                "budget",
                            )
                        },
                        "path": history[-1]["path"],
                    }
                )
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
        with gzip.GzipFile(str(out / "events.csv.gz"), "wb", mtime=0) as stream:
            pd.DataFrame(events, columns=["run_id", "time", "work", "cost", "kind"]).to_csv(
                stream, index=False
            )
        _write_json(out, "trajectories.json", trajectories)
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    _write_json(out, "queries.json", queries)
    _write_json(
        out,
        "manifest.json",
        dict(
            machine=dict(
                platform=platform.platform(),
                python=sys.version.split()[0],
                logical_cpus=os.cpu_count(),
                workers=workers,
            ),
            source_hash=source_hash(),
            main_runs=len(rows),
            sensitivity_rows=len(sensitivity),
            unique_runs=len({row["run_id"] for row in rows + sensitivity}),
            planned_rows=len(jobs),
            complete=len(rows) + len(sensitivity) == len(jobs),
            config=spec,
        ),
    )
    print(f"Exported {len(rows)} main and {len(sensitivity)} sensitivity rows.", flush=True)


def main() -> None:
    """Schedule unique jobs in a seeded order and resume from RunStore."""
    spec = yaml.safe_load(SPEC.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--stages", nargs="+", choices=list(spec["stages"]), default=list(spec["stages"])
    )
    selection.add_argument(
        "--panda-work", action="store_true", help="Separate exploratory Panda refinement check"
    )
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument(
        "--partial", action="store_true", help="Allow an incomplete export during a run"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    out = OUT
    if args.panda_work:
        # At one second adaptive slack never activated on Panda. Keep a
        # separate, explicitly post-hoc comparison on the held-out work grid.
        spec["stages"] = {"panda_work": {**spec["stages"]["heldout"], "environments": ["panda"]}}
        spec["variants"] = {k: spec["variants"][k] for k in ("original", "strict", "adaptive")}
        args.stages = list(spec["stages"])
        out = OUT / "panda_work"
    if args.workers < 1:
        parser.error("--workers must be positive")
    if len(set(args.stages)) != len(args.stages):
        parser.error("Pass each stage at most once")
    jobs = build_jobs(spec, args.stages)
    unique = {_identity(job): job for job in jobs}
    store = RunStore(ROOT / "results")
    pending = [job for rid, job in unique.items() if not store.exists(rid)]
    print(
        f"{source_hash()}: {len(jobs)} design rows, {len(unique)} unique, {len(pending)} pending",
        flush=True,
    )
    if args.dry_run:
        return
    if not args.export_only and pending:
        # Interleave environments and policies to reduce temporal machine-load bias.
        np.random.default_rng(20261212).shuffle(pending)
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run, job): job for job in pending}
            for count, future in enumerate(as_completed(futures), 1):
                job = futures[future]
                if future.result() != _identity(job):
                    raise RuntimeError(f"Source or query changed during execution: {job}")
                if count % 25 == 0 or count == len(pending):
                    print(
                        f"{count}/{len(pending)} finished in {time.perf_counter() - start:.1f}s",
                        flush=True,
                    )
    if set(args.stages) != set(spec["stages"]) or args.partial:
        # Preserve the published tables when inspecting a subset of the cache.
        out = ROOT / "results/runs/preview" / "_".join(args.stages)
        print(f"Preview directory {out}")
    export(jobs, args.workers, spec=spec, out=out, partial=args.partial)


if __name__ == "__main__":
    main()
