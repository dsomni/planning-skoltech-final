"""Runner, tables and figures of Notebook 3: AORRTC on the moonwalker maps.

Every run goes through the team's `RunStore`, which also checks the final path independently of the planner.
"""

from __future__ import annotations

import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

import aorrtc as A
from part6 import median_interval
from planbench.core.path import densify_path, path_length, simplify_path
from planbench.core.planner import Budget, Planner, SolutionEvent
from planbench.envs import load_moonwalker_map, make_moonwalker_task_from_map
from planbench.eval import RunStore
from planbench.planners import AORRTCI, AORRTCR, AORRTCRS, AORRTCStar, RRTConnect, RRTConnectI

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
FROZEN = REPO / "results" / "frozen" / "moonwalker_comparison"
MAPS = ("mountain", "serpentine", "labyrinth")

# `aorrtc.py` can plan with the surface length as soon as its Options have a field `cost`.
HAS_SURFACE_COST = any(f.name == "cost" for f in fields(A.Options))
CODE = hashlib.sha1((HERE / "aorrtc.py").read_bytes()).hexdigest()[:12]


class FromScratch(Planner):
    """The planner of Notebooks 1 and 2 (`aorrtc.py`) behind the team's planner interface."""

    name = "aorrtc-from-scratch"

    def __init__(self, task, seed=0, *, code=CODE, **options):
        # `code` is part of the stored configuration, so an edit of aorrtc.py starts new runs.
        super().__init__(task, seed=seed, code=code, **options)
        self.options = A.Options(**options)

    def _solve(self):
        space, objective = self.task.space, self.task.objective
        opts = replace(self.options, cost=objective.edge_cost)

        def simplify(path):
            return simplify_path(space, objective, path, self.rng, max_iters=150, budget=self.tracker)

        solutions = A.aorrtc(space, self.task.start, self.task.goal, self.rng, self.tracker, opts, simplify)
        self.events = [SolutionEvent(s.time, s.work, float(s.cost), np.asarray(s.path)) for s in solutions]
        return "timeout"


# Label: (class, parameters, colour, line style). Dashed: the search itself only sees the flat distance.
OURS = "Notebook 2 configuration"
TEAM = {
    "AORRTC*": (AORRTCStar, {"range": 0.5}, "tab:orange", "-"),
    "AORRTC-rs": (AORRTCRS, {"range": 0.5}, "tab:green", "-"),
    "AORRTC-r": (AORRTCR, {"range": 0.5}, "tab:purple", "--"),
    "RRT-Connect": (RRTConnect, {"range": 0.5, "simplify": True}, "0.25", "--"),
    "AORRTC-i": (AORRTCI, {"range": 0.5}, "tab:red", "--"),
    "RRT-Connect-i": (RRTConnectI, {"range": 0.5}, "0.6", "--"),
}
FROM_SCRATCH = {
    OURS: (FromScratch, {"sampler": "direct", "resample": False}, "tab:blue", "-"),
    "with cheaper parent": (FromScratch, {"sampler": "direct", "resample": True}, "tab:cyan", "-"),
    "rejection sampling": (FromScratch, {"sampler": "rejection", "resample": False}, "tab:pink", "-"),
}
PLANNERS = TEAM | FROM_SCRATCH
OMPL = ("AORRTC-i", "RRT-Connect-i")
ONLY_LAST = "AORRTC-i"  # OMPL hands over this planner's last path only, when the time is up


# ------------------------------------------------------------------ runs
def load(name):
    """One of Dmitry's maps: (map, task with the surface length as cost)."""
    config = load_moonwalker_map(REPO / "data" / "moonwalker" / name / "map.json")
    return config, make_moonwalker_task_from_map(config, objective="terrain")


def _quiet():
    """OMPL prints a log line for every search; keep it out of the notebook."""
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)


def _run(job):
    name, label, seed, max_time = job
    cls, params = PLANNERS[label][:2]
    record = RunStore(REPO / "results").run(cls, load(name)[1], seed, Budget(max_time=max_time), **params)
    return record["run_id"]


def run_all(labels, seeds, max_time, maps=MAPS, workers=8):
    """One row per run. Finished runs are read from results/runs/ (not in git)."""
    if not HAS_SURFACE_COST:
        left_out = [label for label in labels if label in FROM_SCRATCH]
        labels = [label for label in labels if label not in FROM_SCRATCH]
        if left_out:
            print(f"Left out: {', '.join(left_out)}. The Options in aorrtc.py have no field `cost` yet.")
    jobs = [(name, label, int(s), float(max_time)) for name in maps for label in labels for s in seeds]
    t0, order = time.perf_counter(), np.random.default_rng(0).permutation(len(jobs))
    with ProcessPoolExecutor(workers, initializer=_quiet) as pool:
        ids = dict(zip(order, pool.map(_run, [jobs[i] for i in order])))
    store, rows = RunStore(REPO / "results"), []
    tasks = {name: load(name)[1] for name in maps}
    for i, (name, label, seed, _) in enumerate(jobs):
        record, events = store.record(ids[i]), store.events(ids[i])
        ok = bool(record["solved"] and record["valid_path"])  # an invalid path counts as no path
        path = store.path(ids[i]) if ok else None
        rows.append({
            "map": name, "planner": label, "seed": seed, "valid": ok,
            "cost": record["final_cost"] if ok else np.inf,
            "planar": path_length(tasks[name].space, path) if ok else np.inf,
            "first_time": record["first_solution_time"] if ok else np.inf,
            "cost_calls": record["edge_cost_calls"], "run_id": ids[i], "path": path,
            "curve": list(zip(events["time"], events["cost"])) if ok else [],
        })
    print(f"{len(jobs)} runs, {sum(r['valid'] for r in rows)} with a valid path ({time.perf_counter() - t0:.0f} s)")
    frame = pd.DataFrame(rows)
    frame["best"] = frame.groupby("map").cost.transform("min")  # the cheapest path that any run found on the map
    return frame


def save(frame, name):
    """Write the runs without paths and curves to results/frozen/."""
    FROZEN.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["path", "curve", "best"]).to_csv(FROZEN / f"{name}.csv", index=False, float_format="%.6g")


# ------------------------------------------------------------------ tables
def _order(frame):
    return list(dict.fromkeys(frame["planner"])), list(dict.fromkeys(frame["map"]))


def cost_table(frame):
    """Median surface cost of the final path, and how far it is above the best cost found by any run on that map."""
    planners, maps = _order(frame)
    median = frame.groupby(["planner", "map"]).cost.median().unstack().loc[planners, maps]
    above = 100 * (median / frame.groupby("map").best.first()[maps] - 1)
    table = pd.concat({"median surface cost [m]": median.map("{:.3f}".format),
                       "above the best known": above.map("{:.1f} %".format)}, axis=1)
    runs = frame.groupby("planner").valid
    table.insert(0, ("", "valid runs"), [f"{runs.sum()[p]}/{runs.size()[p]}" for p in planners])
    table.index.name, table.columns.names = None, [None, None]
    return table


def effort_table(frame, within=0.02):
    """Time of the first path, time until the cost is close to the best known one, and evaluations of the surface length."""
    planners, maps = _order(frame)
    f = frame.assign(close=[next((t for t, c in curve if c <= best * (1 + within)), np.inf)
                            for best, curve in zip(frame["best"], frame["curve"])])
    g = f.groupby(["planner", "map"])
    first = g.first_time.median().unstack().loc[planners, maps].map("{:.2f}".format)
    first.loc[first.index.isin([ONLY_LAST])] = "not reported"
    table = pd.concat({
        "first path [s]": first,
        f"within {within:.0%} of the best [s]": g.close.median().unstack().loc[planners, maps].map(
            lambda t: f"{t:.2f}" if np.isfinite(t) else "never"),
        "surface lengths computed": g.cost_calls.median().unstack().loc[planners, maps].map("{:,.0f}".format),
    }, axis=1)
    table.index.name, table.columns.names = None, [None, None]
    return table


def paired(frame, baseline):
    """Runs with a cheaper / more expensive final path than `baseline`, same map and same seed.

    The OMPL planners are left out: their random numbers differ, so a seed does not pair them with a Python planner.
    """
    frame = frame[~frame.planner.isin(OMPL)]
    planners, maps = _order(frame)
    costs = frame.pivot(index=["map", "seed"], columns="planner", values="cost")
    table = {}
    for p in planners:
        if p != baseline:
            better = (costs[p] < costs[baseline] - 1e-6).groupby("map").sum()
            worse = (costs[p] > costs[baseline] + 1e-6).groupby("map").sum()
            table[p] = (better.astype(str) + " / " + worse.astype(str)).loc[maps]
    table = pd.DataFrame(table).T
    table.columns.name = None
    return table


# ------------------------------------------------------------------ figures
def draw_map(ax, config, colorbar=False):
    """Height as grey shades, obstacles in black, start and goal."""
    space = config.make_space()
    xx, yy = np.meshgrid(*(np.linspace(config.low[k], config.high[k], 300) for k in (0, 1)))
    image = ax.imshow(space.height(xx, yy), origin="lower", cmap="Greys", vmin=0, vmax=4, aspect="equal",
                      extent=(config.low[0], config.high[0], config.low[1], config.high[1]))
    ax.contour(xx, yy, space.height(xx, yy), levels=np.arange(0.25, 4, 0.25), colors="0.55", linewidths=0.5)
    for x, y, r in config.obstacles:
        ax.add_patch(Circle((x, y), r, color="black", zorder=3))
    ax.plot(*config.start, "o", color="tab:green", ms=9, mec="white", zorder=7, label="start")
    ax.plot(*config.goal, "*", color="tab:red", ms=15, mec="white", zorder=7, label="goal")
    ax.set(title=config.name, xlabel="x [m]", xticks=range(0, 11, 2), yticks=range(0, 11, 2))
    return image


def show_maps(maps=MAPS):
    fig, axes = plt.subplots(1, len(maps), figsize=(15, 5), layout="constrained")
    for ax, name in zip(axes, maps):
        image = draw_map(ax, load(name)[0])
    axes[0].set_ylabel("y [m]")
    fig.colorbar(image, ax=axes, label="height [m]", shrink=0.85)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)


def show_convergence(frame, max_time, save=None):
    """Median surface cost of the best path so far, with nonparametric 99% intervals, drawn as in the paper (log time)."""
    planners, maps = _order(frame)
    grid = np.geomspace(0.01, max_time, 300)
    fig, axes = plt.subplots(1, len(maps), figsize=(15, 5), layout="constrained")
    for ax, name in zip(axes, maps):
        for p in planners:
            _, _, colour, dash = PLANNERS[p]
            curves = frame[(frame["map"] == name) & (frame.planner == p)].curve
            # AORRTC-i reports its only path shortly after the deadline: shown at the right edge.
            best = np.array([[min((c for at, c in curve if at <= t or (t == grid[-1] and at < max_time * 1.05)), default=np.inf)
                              for t in grid] for curve in curves])
            median, (low, high) = np.median(best, axis=0), median_interval(best)
            has = np.isfinite(median)
            if p == ONLY_LAST:
                ax.plot([max_time], median[has], "D", color=colour, ms=7, clip_on=False, zorder=6, label=p)
                continue
            ax.plot(grid[has], median[has], color=colour, ls=dash, lw=2.6 if p == OURS else 1.8, label=p)
            ax.fill_between(grid[has], low[has], np.where(np.isfinite(high), high, 1e6)[has], color=colour, alpha=0.12, lw=0)
        final = frame[frame["map"] == name].groupby("planner").cost.median()
        low, high = final.min(), final[np.isfinite(final)].max()
        room = max(0.12 * (high - low), 0.02 * low)
        ax.set(title=name, xlabel="time [s]", xscale="log", xlim=(0.01, max_time), ylim=(low - room, high + 2 * room))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_major_locator(MaxNLocator(7))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("median cost of the best path [m]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=len(planners), frameon=False)
    if save:
        FROZEN.mkdir(parents=True, exist_ok=True)
        fig.savefig(FROZEN / save, dpi=150)


def median_run(frame, name, planner):
    """The run whose final cost is the (lower) median of its planner on this map."""
    runs = frame[(frame["map"] == name) & (frame.planner == planner) & frame.valid].sort_values("cost")
    return runs.iloc[(len(runs) - 1) // 2]


def show_paths(frame, planners, save=None):
    """The median run of some planners: the path on the map (top) and the height along it (bottom)."""
    planners = [p for p in planners if p in set(frame.planner)]
    maps = _order(frame)[1]
    fig, axes = plt.subplots(2, len(maps), figsize=(15, 8.2), height_ratios=(2.4, 1), layout="constrained")
    for (top, bottom), name in zip(axes.T, maps):
        config, task = load(name)
        draw_map(top, config)
        for p in planners:
            run = median_run(frame, name, p)
            _, _, colour, dash = PLANNERS[p]
            top.plot(*run.path.T, color=colour, ls=dash, lw=2.4, zorder=5)
            dense = densify_path(task.space, run.path, resolution=0.02, max_frames=2000)
            height = task.space.height(*dense.T)
            walked = np.concatenate([[0], np.cumsum(np.sqrt((np.diff(dense, axis=0) ** 2).sum(axis=1) + np.diff(height) ** 2))])
            bottom.plot(walked, height, color=colour, ls=dash, lw=2, label=p)
            bottom.plot(walked[-1], height[-1], "o", color=colour, ms=5, clip_on=False)
        bottom.set(xlabel="distance walked on the surface [m]", xlim=(0, None), ylim=(0, None))
        bottom.grid(alpha=0.25)
    axes[0, 0].set_ylabel("y [m]")
    axes[1, 0].set_ylabel("height [m]")
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=len(planners), frameon=False)
    if save:
        FROZEN.mkdir(parents=True, exist_ok=True)
        fig.savefig(FROZEN / save, dpi=150)
