"""Paired, uncached benchmark across the native planbench environments."""

import argparse
import csv
import hashlib
import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from planbench.core.path import validate_path
from planbench.core.planner import Budget
from planbench.envs import (
    load_moonwalker_map,
    load_se2_map,
    make_moonwalker_task,
    make_moonwalker_task_from_map,
    make_se2_task,
    make_se2_task_from_map,
)
from planbench.planners.aorrtc_dense_seed import AORRTCDenseSeed
from planbench.planners.aorttc import AORRTC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODES = {
    "fresh": None,
    "half_sparse": ("half", None),
    "half_eta": ("half", 1.0),
    "bi_sparse": ("bi", None),
    "bi_eta": ("bi", 1.0),
    "bi_eta2": ("bi", 0.5),
    "bi_eta4": ("bi", 0.25),
}


def tasks(args):
    jobs = []
    if "moonwalker" in args.env:
        maps = sorted((ROOT / "data/moonwalker").glob("*/map.json"))
        for path in maps:
            jobs.append(
                (
                    "moonwalker/" + path.parent.name,
                    lambda p=path: make_moonwalker_task_from_map(load_moonwalker_map(p)),
                    0.5,
                )
            )
        if not maps:
            jobs.append(("moonwalker/hill", make_moonwalker_task, 0.5))
    if "se2" in args.env:
        maps = sorted((ROOT / "data/piano").glob("*/map.json"))
        legacy_maps = [path for path in maps if path.parent.name in {"easy", "hard", "medium"}]
        # Preserve the three-map benchmark suite when running an interrupted
        # pre-reorganization experiment alongside the newer slalom fixture.
        if legacy_maps:
            maps = legacy_maps
        for path in maps:
            jobs.append(
                (
                    "se2/" + path.parent.name,
                    lambda p=path: make_se2_task_from_map(
                        load_se2_map(p), rotation_weight=args.rotation_weight
                    ),
                    0.5,
                )
            )
        if not maps:
            jobs.append(
                ("se2/default", lambda: make_se2_task(rotation_weight=args.rotation_weight), 0.5)
            )
    if "panda" in args.env:
        from planbench.envs.mbm import PROBLEMS, make_mbm_task

        for problem in PROBLEMS:
            for i in args.panda_indices:
                jobs.append(
                    (f"panda/{problem}/{i}", lambda p=problem, i=i: make_mbm_task(p, i), 0.5)
                )
    if args.extra_tasks:
        # Optional local module: TASKS = [(label, factory, range), ...].
        module = importlib.import_module(args.extra_tasks)
        jobs.extend(module.TASKS)
    if args.task_filter:
        jobs = [j for j in jobs if any(s in j[0] for s in args.task_filter)]
    return jobs


def trial(label, factory, step, mode, seed, budget):
    task = factory()
    params = dict(range=step, bound_policy="strict", cost_mode="exact", estimate_mode="bound")
    if mode == "fresh":
        p = AORRTC(task, seed=seed, **params)
    else:
        kind, spacing = MODES[mode]
        p = AORRTCDenseSeed(task, seed=seed, seed_mode=kind, seed_spacing=spacing, **params)
    result = p.solve(budget)
    # Validate outside the measured planning budget, identically for all modes.
    valid = True
    reason = ""
    for event in result.events:
        check = validate_path(
            task.space, task.objective, event.path, start=task.start, goal=task.goal
        )
        if not check.valid or not np.isclose(check.cost, event.cost, rtol=1e-7, atol=1e-8):
            valid = False
            reason = check.reason or "independent cost mismatch"
            break
    # A time-limited run may finish one operation after its deadline. Ignore
    # events emitted after that deadline (same rule for every planner).
    events = [
        e
        for e in result.events
        if (budget.max_time is None or e.time <= budget.max_time)
        and (budget.max_work is None or e.work <= budget.max_work)
    ]
    first = events[0] if events else None
    last = events[-1] if events else None
    counts = getattr(p, "seed_counts", [])
    row = result.record()
    # Normalized area under the cost curve after the first solution, until the
    # budget. Only used descriptively; first-solution delays reported separately.
    for axis, end in (("time", budget.max_time), ("work", budget.max_work)):
        row["mean_cost_after_first_" + axis] = None
        if end is not None and first is not None and valid:
            start = getattr(first, axis)
            if end > start:
                prev, value, area = start, first.cost, 0.0
                for e in events[1:]:
                    pos = getattr(e, axis)
                    area += (pos - prev) * value
                    prev, value = pos, e.cost
                area += (end - prev) * value
                row["mean_cost_after_first_" + axis] = area / (end - start)
    row.update(
        case=label,
        mode=mode,
        seed=seed,
        solved=bool(first) and valid,
        valid_path=valid,
        validation_reason=reason,
        first_solution_time=first.time if first else None,
        first_solution_work=first.work if first else None,
        first_cost=first.cost if first else None,
        final_cost=last.cost if last and valid else None,
        improvements=max(0, len(events) - 1),
        seeded_nodes=float(np.median(counts)) if counts else 0,
        seed_attempts=getattr(p, "seed_attempts", 0),
        restarts_seeded=len(counts),
        range=step,
    )
    return row, {"case": label, "mode": mode, "seed": seed, "events": [e.to_dict() for e in events]}


def ci(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return [None, None, None]
    rng = np.random.default_rng(42)
    boot = np.median(rng.choice(x, size=(5000, len(x)), replace=True), axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return [float(np.median(x)), float(lo), float(hi)]


def summarize(rows, modes):
    out = []
    for case in sorted({r["case"] for r in rows}):
        subset = [r for r in rows if r["case"] == case]
        for ref in ("fresh", "half_sparse"):
            if ref not in modes:
                continue
            b = {r["seed"]: r for r in subset if r["mode"] == ref}
            for mode in modes:
                if mode == ref:
                    continue
                a = {r["seed"]: r for r in subset if r["mode"] == mode}
                pairs = [(b[s], a[s]) for s in sorted(b.keys() & a.keys())]
                valid = [(x, y) for x, y in pairs if x["solved"] and y["solved"]]
                savings = [
                    100 * (1 - y["final_cost"] / x["final_cost"])
                    for x, y in valid
                    if x["final_cost"] > 0
                ]
                med, lo, hi = ci(savings)

                def median_field(items, key):
                    vals = [r[key] for r in items if r[key] is not None]
                    return float(np.median(vals)) if vals else None

                rec = dict(
                    case=case,
                    reference=ref,
                    mode=mode,
                    pairs=len(pairs),
                    paired_solved=len(valid),
                    solved_ref=sum(x["solved"] for x, y in pairs),
                    solved_mode=sum(y["solved"] for x, y in pairs),
                    invalid_mode=sum(not y["valid_path"] for x, y in pairs),
                    saving_median_pct=med,
                    ci_low=lo,
                    ci_high=hi,
                    wins=sum(s > 1e-9 for s in savings),
                    losses=sum(s < -1e-9 for s in savings),
                    first_work_ref=median_field([x for x, y in valid], "first_solution_work"),
                    first_work_mode=median_field([y for x, y in valid], "first_solution_work"),
                    first_time_ref=median_field([x for x, y in valid], "first_solution_time"),
                    first_time_mode=median_field([y for x, y in valid], "first_solution_time"),
                    seeded_nodes_median=median_field(list(a.values()), "seeded_nodes"),
                    first_solution_mismatches=sum(
                        x["first_solution_work"] != y["first_solution_work"]
                        or not np.isclose(x["first_cost"], y["first_cost"], rtol=1e-8, atol=1e-10)
                        for x, y in valid
                    ),
                )
                out.append(rec)
                if med is not None:
                    print(
                        f"{case}: {mode} vs {ref}: {med:+.2f}% [{lo:+.2f}, {hi:+.2f}], solved {rec['solved_mode']}/{len(pairs)}",
                        flush=True,
                    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--env",
        nargs="*",
        choices=["moonwalker", "se2", "panda"],
        default=["moonwalker", "se2", "panda"],
    )
    p.add_argument("--rotation-weight", type=float, default=1.0)
    p.add_argument("--panda-indices", nargs="+", type=int, default=[2])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--seconds", type=float, default=None)
    p.add_argument("--work", type=int, default=None)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=list(MODES),
        default=["fresh", "half_sparse", "half_eta", "bi_eta", "bi_eta2"],
    )
    p.add_argument("--output", type=Path, default=Path("results/dense_seed"))
    p.add_argument("--extra-tasks", help="Importable local module exposing TASKS")
    p.add_argument("--task-filter", nargs="+")
    p.add_argument(
        "--range", dest="step", type=float, help="Override extension range for every task"
    )
    p.add_argument("--list", action="store_true", help="List selected tasks without running")
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted run from its existing CSV/JSONL",
    )
    args = p.parse_args()
    if args.step is not None and args.step <= 0:
        p.error("positive range required")
    if args.rotation_weight < 1:
        p.error("rotation weight must be >= 1 for the default admissible estimator")
    if (
        args.seeds < 1
        or (args.work is not None and args.work < 1)
        or (args.seconds is not None and args.seconds <= 0)
    ):
        p.error("positive seeds and budget required")
    if len(set(args.modes)) != len(args.modes) or "fresh" not in args.modes:
        p.error("modes must be unique and include fresh")
    if args.seconds is None and args.work is None:
        args.seconds = 5.0
    jobs = tasks(args)
    if not jobs:
        p.error("no tasks selected")
    for label, _, _ in jobs:
        print(label)
    if args.list:
        return
    # Preflight: do not silently omit unavailable or invalid tasks.
    for label, factory, _ in jobs:
        t = factory()
        if not t.space.is_valid(t.start) or not t.space.is_valid(t.goal):
            raise ValueError(f"Invalid start/goal in {label}; choose another index or filter")
    budget = Budget(max_time=args.seconds, max_work=args.work)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    runs_path, events_path = out / "runs.csv", out / "events.jsonl"
    if runs_path.exists() and not args.resume:
        p.error("output already contains runs.csv; use another --output")
    if args.resume and (not runs_path.exists() or not events_path.exists()):
        p.error("--resume requires existing runs.csv and events.jsonl")
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    config_path = out / "config.json"
    config = {
        **vars(args),
        "output": str(out),
        "commit": revision,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "tasks": [j[0] for j in jobs],
        "source_sha256": {
            str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                ROOT / "src/planbench/planners/aorttc.py",
                ROOT / "src/planbench/planners/aorrtc_dense_seed.py",
                Path(__file__).resolve(),
            ]
        },
    }
    if args.resume:
        old_config = json.loads(config_path.read_text())
        for key in (
            "env",
            "rotation_weight",
            "panda_indices",
            "seeds",
            "seed_start",
            "seconds",
            "work",
            "modes",
            "extra_tasks",
            "task_filter",
            "step",
            "tasks",
        ):
            if old_config.get(key) != config.get(key):
                p.error(
                    f"resume configuration mismatch for {key}: {old_config.get(key)!r} != {config.get(key)!r}"
                )
    else:
        config_path.write_text(json.dumps(config, indent=2))
    rows = list(csv.DictReader(runs_path.open())) if args.resume else []
    if args.resume:
        bool_fields = {"solved", "valid_path"}
        float_fields = {
            "budget_time",
            "first_solution_time",
            "final_cost",
            "wall_time",
            "mean_cost_after_first_time",
            "mean_cost_after_first_work",
            "first_cost",
            "range",
        }
        int_fields = {
            "seed",
            "budget_work",
            "iterations",
            "edge_evals",
            "edge_cost_calls",
            "edge_bound_calls",
            "collision_checks",
            "integral_evals",
            "nodes_start",
            "nodes_goal",
            "improvements",
            "seed_attempts",
            "restarts_seeded",
            "first_solution_work",
        }
        for row in rows:
            for key in bool_fields:
                row[key] = row[key].lower() == "true"
            for key in float_fields | int_fields:
                if row.get(key, "") not in ("", "None"):
                    row[key] = float(row[key]) if key in float_fields else int(row[key])
                else:
                    row[key] = None
            row["seeded_nodes"] = float(row["seeded_nodes"] or 0)
    # A row is complete only when its matching trace was flushed too.
    event_keys = set()
    if args.resume:
        with events_path.open() as existing_events:
            for line in existing_events:
                event = json.loads(line)
                event_keys.add((event["case"], int(event["seed"]), event["mode"]))
        rows = [r for r in rows if (r["case"], int(r["seed"]), r["mode"]) in event_keys]
        completed = {(r["case"], int(r["seed"]), r["mode"]) for r in rows}
    else:
        completed = set()
    mode_by_task = {
        (label, seed, mode)
        for label, _, _ in jobs
        for seed in range(args.seed_start, args.seed_start + args.seeds)
        for mode in args.modes
    }
    if completed - mode_by_task:
        p.error("existing output contains runs outside the requested experiment")
    file_mode = "a" if args.resume else "w"
    with runs_path.open(file_mode, newline="") as f, events_path.open(file_mode) as ev:
        writer = csv.DictWriter(f, fieldnames=(list(rows[0]) if rows else None))
        if not args.resume:
            writer = None
        for label, factory, default_step in jobs:
            step = args.step if args.step is not None else default_step
            for seed in range(args.seed_start, args.seed_start + args.seeds):
                # Randomize run order to reduce systematic wall-time drift.
                order = np.random.default_rng(seed + 81031).permutation(args.modes)
                for mode in order:
                    key = (label, seed, mode)
                    if key in completed:
                        continue
                    row, trace = trial(label, factory, step, mode, seed, budget)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        if not args.resume:
                            writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    ev.write(json.dumps(trace, allow_nan=False) + "\n")
                    ev.flush()
                    rows.append(row)
                    completed.add(key)
                print(f"{label}: seed {seed} complete", flush=True)
    summary = summarize(rows, args.modes)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    if summary:
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    print(f"Saved {len(rows)} runs to {out}")
    if any(not r["valid_path"] for r in rows):
        raise SystemExit("INVALID PATH(S) detected: inspect runs.csv before using results")


if __name__ == "__main__":
    main()
