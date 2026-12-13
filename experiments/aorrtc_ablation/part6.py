"""Given code for Part 6: where the time goes, a picture of direct sampling, and the tables and figure of the experiment.

Kept apart from helpers.py, because a change in helpers.py makes `run_experiment` run everything again.
"""

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import aorrtc as A
import helpers as H


def time_shares(names=("maze", "box/1"), seeds=range(5), max_time=5):
    """Share of the running time spent in each part of `aorrtc`, as "min to max" over the seeds."""
    rows = {}
    for name in names:
        task, runs = H.problem(name), []
        for seed in seeds:
            spent, calls, inner = {}, {}, []

            def timed(f, label):
                def g(*args, **kwargs):
                    t0 = time.perf_counter()
                    inner.append(0.0)
                    try:
                        return f(*args, **kwargs)
                    finally:
                        dt = time.perf_counter() - t0
                        spent[label] = spent.get(label, 0) + dt - inner.pop()  # without the timed functions it calls
                        calls[label] = calls.get(label, 0) + 1
                        if inner:
                            inner[-1] += dt
                return g

            original = {k: getattr(A, k) for k in ("nearest", "sample_informed")}
            try:
                for k, f in original.items():
                    setattr(A, k, timed(f, k))
                task.space.is_motion_valid = timed(task.space.is_motion_valid, "collision checks")
                rng, budget = np.random.default_rng(seed), H.Budget(max_time=max_time)
                A.aorrtc(task.space, task.start, task.goal, rng, budget, A.Options(), H.make_simplify(task, rng))
                total = budget.elapsed()
            finally:
                for k, f in original.items():
                    setattr(A, k, f)
                del task.space.is_motion_valid
            runs.append({**{k: 100 * v / total for k, v in spent.items()}, "samples": calls["sample_informed"]})
        runs = pd.DataFrame(runs)
        rows[name] = {k: f"{runs[k].min():.1f} to {runs[k].max():.1f} %" for k in ("sample_informed", "collision checks", "nearest")}
        rows[name]["useful samples drawn"] = f"{runs.samples.min():,} to {runs.samples.max():,}"
    return pd.DataFrame(rows)


def show_direct_sampling(n=700, c_max=10.0):
    """The four steps of direct sampling in 2-D, with the start at (1, 1) and the goal 8 away from it."""
    rng, start = np.random.default_rng(0), np.array([1.0, 1.0])
    goal = start + 8 * np.array([0.8, 0.6])
    u, axes_len = (goal - start) / 8, np.array([c_max / 2, np.sqrt(c_max**2 - 64) / 2])
    ball = np.array([A.sample_unit_ball(2, rng) for _ in range(n)])
    turn = np.column_stack([u, [-u[1], u[0]]])
    stretched = ball * axes_len
    steps = [(ball, "1. Uniform in the unit ball", np.eye(2), np.zeros(2)), (stretched, "2. Stretch by the semi-axes", np.diag(axes_len), np.zeros(2)),
             (stretched @ turn.T, "3. Rotate towards the goal", turn @ np.diag(axes_len), np.zeros(2)),
             (stretched @ turn.T + (start + goal) / 2, "4. Move to the midpoint", turn @ np.diag(axes_len), (start + goal) / 2)]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.3), sharex=True, sharey=True)
    for ax, (points, title, axis, centre) in zip(axes, steps):
        ax.plot(*points.T, ".", color=H.CAND, ms=3)
        for k, colour in ((0, "black"), (1, H.PATH)):  # images of the first and the second axis of the ball
            ax.plot(*np.array([centre, centre + axis[:, k]]).T, color=colour, lw=3, zorder=4)
        ax.plot(*start, "o", color=H.START, ms=9, zorder=5, alpha=1 if title[0] == "4" else 0.25)
        ax.plot(*goal, "o", color=H.GOAL, ms=9, zorder=5, alpha=1 if title[0] == "4" else 0.25)
        ax.set(title=title, aspect="equal", xlim=(-5.5, 9.5), ylim=(-5, 8))
        ax.grid(alpha=0.25)
    fig.tight_layout()


def compare_samplers(rejection, direct, end=5):
    """Best cost against time for both samplers, same seeds and same axes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for ax, histories, title in zip(axes, (rejection, direct), ("rejection", "direct")):
        histories = [[s for s in h if s.time <= end] for h in histories]  # shortcutting may finish after the deadline
        H.show_progress(histories, x="time", ax=ax, end=end, labels=[f"seed {i}" for i in range(len(histories))])
        ax.set_title(f"box/1, sampler = {title}")
    fig.tight_layout()


def overall(frame, baseline="full"):
    """One row per variant, compared with `baseline` on the same problem and seed. An unsolved run counts as infinite cost.

    The last two columns compare the median final costs of each problem, so every problem counts once.
    """
    costs = frame.pivot(index=["problem", "seed"], columns="variant", values="cost")
    medians, rows = costs.groupby("problem").median(), {}
    for v in dict.fromkeys(frame.variant):
        row = {"solved": f"{int(frame[frame.variant == v].solved.sum())}/{len(costs)}"}
        if v != baseline:
            better, worse = costs[v] < costs[baseline] - 1e-6, costs[v] > costs[baseline] + 1e-6
            m = medians[[v, baseline]]
            m = m[np.isfinite(m).all(axis=1)]  # a median is infinite when half of the runs found no path
            change = 100 * (m[v] / m[baseline] - 1)
            row |= {"better": int(better.sum()), "worse": int(worse.sum()), "same": int(len(costs) - better.sum() - worse.sum()),
                    "problems better / worse": f"{(medians[v] < medians[baseline] - 1e-6).sum()} / {(medians[v] > medians[baseline] + 1e-6).sum()}",
                    "typical change of the median cost": f"{change.median():+.1f} %"}
        rows[v] = row
    return pd.DataFrame(rows).T.fillna("")


def by_problem(frame, baseline="full"):
    """Pairs better / worse than `baseline`, one row per problem."""
    costs = frame.pivot(index=["problem", "seed"], columns="variant", values="cost")
    table = {}
    for v in dict.fromkeys(frame.variant):
        if v != baseline:
            better = (costs[v] < costs[baseline] - 1e-6).groupby("problem").sum()
            worse = (costs[v] > costs[baseline] + 1e-6).groupby("problem").sum()
            table[v] = better.astype(str) + " / " + worse.astype(str)
    return pd.DataFrame(table).loc[list(dict.fromkeys(frame.problem))]


def show_medians_grid(frame, max_time, columns=5):
    """Median best cost against time, one panel per problem. A line starts when half of the runs have a path."""
    names, variants = list(dict.fromkeys(frame.problem)), list(dict.fromkeys(frame.variant))
    n_rows, grid = -(-len(names) // columns), np.linspace(0, max_time, 300)
    fig, axes = plt.subplots(n_rows, columns, figsize=(3.4 * columns, 2.9 * n_rows), squeeze=False, sharex=True)
    for ax, p in zip(axes.flat, names):
        for k, v in enumerate(variants):
            curves = frame[(frame.problem == p) & (frame.variant == v)].curve
            best = [[min((c for _, at, c in curve if at <= t), default=np.inf) for t in grid] for curve in curves]
            m = np.median(best, axis=0)
            ax.plot(grid, np.where(np.isfinite(m), m, np.nan), color=f"C{k}", lw=2.2 if k == 0 else 1.4, label=v)
        ax.set_title(p, fontsize=10)
        if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
            ax.text(0.5, 0.5, "fewer than half of\nthe runs found a path", ha="center", va="center", transform=ax.transAxes)
            ax.set_yticks([])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.supxlabel("time [s]", fontsize=11)
    fig.supylabel("median best cost", fontsize=11, x=0.005)
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncols=len(variants), frameon=False)
    fig.tight_layout(rect=(0.01, 0, 1, 0.95))


def _official_run(job):
    """One run with the cheaper-parent search placed as in the OMPL and VAMP code."""
    connect, rrt_connect = A.connect, A.rrt_connect
    try:
        A.connect = lambda space, tree, x, c, rng, budget, opts: connect(space, tree, x, c, rng, budget, replace(opts, resample=False))
        A.rrt_connect = lambda space, start, goal, c_max, rng, budget, opts: rrt_connect(
            space, start, goal, c_max, rng, budget, replace(opts, resample=c_max < np.inf))
        return H._one_run(("official placement", A.Options(sampler="direct"), *job))
    finally:
        A.connect, A.rrt_connect = connect, rrt_connect


def add_official_placement(frame, max_time, workers=8):
    """`frame` plus one more variant: cheaper parents only after the first path, and not in `connect`. Saved in cache/."""
    jobs = [(p, int(s), None, max_time) for p, s in frame[["problem", "seed"]].drop_duplicates().itertuples(index=False)]
    code = b"".join((H.HERE / name).read_bytes() for name in ("aorrtc.py", "helpers.py"))
    file = Path(H.HERE) / "cache" / ("official_" + hashlib.sha1(repr(jobs).encode() + code).hexdigest()[:12] + ".pkl")
    if not file.exists():
        with ProcessPoolExecutor(workers) as pool:
            order = np.random.default_rng(0).permutation(len(jobs))
            pd.DataFrame(pool.map(_official_run, [jobs[i] for i in order])).to_pickle(file)
    return pd.concat([frame, pd.read_pickle(file)], ignore_index=True)


def show_summary(frame, max_time, variants, save=None):
    """Two panels over all runs: how many have a path, and how far the median run is from the best cost known for its problem."""
    best = frame.groupby("problem").cost.min()
    grid = np.linspace(0, max_time, 400)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for v, (colour, style) in variants.items():
        f = frame[frame.variant == v]
        gap = np.array([[100 * (min((c for _, at, c in curve if at <= t), default=np.inf) / best[p] - 1) for t in grid]
                        for curve, p in zip(f.curve, f.problem)])
        median = np.median(gap, axis=0)
        axes[0].plot(grid, 100 * np.isfinite(gap).mean(axis=0), color=colour, ls=style, lw=2, label=v)
        axes[1].plot(grid, np.where(np.isfinite(median), median, np.nan), color=colour, ls=style, lw=2, label=v)
    axes[0].set(ylabel="runs with a path [%]", title="Finding a first path", ylim=(0, 102))
    axes[1].set(ylabel="median cost above the best known [%]", title="Path quality", ylim=(0, 30))
    for ax in axes:
        ax.set(xlabel="time [s]", xlim=(0, max_time))
        ax.grid(alpha=0.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=len(variants), frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    if save:
        fig.savefig(save, dpi=200)
