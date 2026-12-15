"""Given code for Notebook 05: where the time goes, a picture of direct sampling, and the tables and figure of the experiment.

Kept apart from helpers.py, because a change in helpers.py makes `run_experiment` run everything again.
"""

import hashlib
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullLocator
from scipy.stats import beta, binom

from planbench.planners import AORRTC
from planbench.planners.aorttc import AORRTCParams, sample_unit_ball

import planbench.planners.aorttc as planner_module
import planbench.planners.common  # included in the experiment cache key

from . import helpers as H


def time_shares(names=("box/1",), seeds=range(5), max_time=5):
    """Share of the running time spent in each part of the shared AORRTC, as "min to max" over the seeds."""
    from planbench.core.planner import Budget as PlannerBudget
    from planbench.core.tree import Tree as TeamTree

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

            original_sample = planner_module.AORRTC._sample
            original_nearest = TeamTree.nearest_augmented
            try:
                planner_module.AORRTC._sample = timed(original_sample, "sample_informed")
                TeamTree.nearest_augmented = timed(original_nearest, "nearest")
                task.space.is_motion_valid = timed(task.space.is_motion_valid, "collision checks")
                solve_t0 = time.perf_counter()
                AORRTC(task, seed=seed).solve(PlannerBudget(max_time=max_time))
                total = time.perf_counter() - solve_t0
            finally:
                planner_module.AORRTC._sample = original_sample
                TeamTree.nearest_augmented = original_nearest
                del task.space.is_motion_valid
            runs.append({**{k: 100 * v / total for k, v in spent.items()}, "samples": calls.get("sample_informed", 0)})
        runs = pd.DataFrame(runs)
        rows[name] = {k: f"{runs[k].min():.1f} to {runs[k].max():.1f} %" for k in ("sample_informed", "collision checks", "nearest")}
        rows[name]["useful samples drawn"] = f"{runs.samples.min():,} to {runs.samples.max():,}"
    return pd.DataFrame(rows)

def show_direct_sampling(n=700, c_max=10.0):
    """The four steps of direct sampling in 2-D, with the start at (1, 1) and the goal 8 away from it."""
    rng, start = np.random.default_rng(0), np.array([1.0, 1.0])
    goal = start + 8 * np.array([0.8, 0.6])
    u, axes_len = (goal - start) / 8, np.array([c_max / 2, np.sqrt(c_max**2 - 64) / 2])
    ball = np.array([sample_unit_ball(2, rng) for _ in range(n)])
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


def clopper_pearson(k, n, level=0.99):
    """Exact interval for a proportion, when k of n runs were successful."""
    k, tail = np.asarray(k), (1 - level) / 2
    low = np.where(k == 0, 0, beta.ppf(tail, k, n - k + 1))
    high = np.where(k == n, 1, beta.ppf(1 - tail, k + 1, n - k))
    return low, high


def median_interval(values, level=0.99):
    """Nonparametric interval for the median of each column: two of the sorted values, with no assumption on the distribution.

    With n runs, the values number j and n + 1 - j enclose the true median with probability 1 - 2 P(Binomial(n, 1/2) < j).
    The largest j that reaches `level` is used. With 10 runs that is j = 1, so the interval goes from the best to the worst run.
    """
    values, n = np.sort(values, axis=0), len(values)
    j = 1
    while 1 - 2 * binom.cdf(j, n, 0.5) >= level:
        j += 1
    return values[j - 1], values[n - j]


def show_convergence(frame, max_time, variants=("full", "rejection sampling", "no cheaper parent"), columns=5, start=0.1):
    """Success rate and median best cost against time for every problem, drawn as in Fig. 3 of the paper.

    Top: runs with a path, with Clopper-Pearson 99% intervals. Bottom: median best cost, with nonparametric 99% intervals.
    An unsolved run has infinite cost, so a band without an upper limit goes to the top of its panel.
    """
    names, order = list(dict.fromkeys(frame.problem)), list(dict.fromkeys(frame.variant))
    n_rows, grid = -(-len(names) // columns), np.geomspace(start, max_time, 300)
    fig = plt.figure(figsize=(3.4 * columns, 3.7 * n_rows + 0.5), layout="constrained")
    cells = fig.subfigures(n_rows, columns, squeeze=False).flat
    for i, (cell, p) in enumerate(zip(cells, names)):
        top, bottom = cell.subplots(2, 1, sharex=True, height_ratios=(1, 1.5))
        seen = []
        for v in variants:
            curves = frame[(frame.problem == p) & (frame.variant == v)].curve
            best = np.array([[min((c for _, at, c in curve if at <= t), default=np.inf) for t in grid] for curve in curves])
            n, solved, median = len(best), np.isfinite(best).sum(axis=0), np.median(best, axis=0)
            style = dict(color=f"C{order.index(v)}", lw=2.2 if v == "full" else 1.5, label=v)
            band = dict(color=style["color"], alpha=0.15, lw=0)
            low, high = clopper_pearson(solved, n)
            top.plot(grid, 100 * solved / n, **style)
            top.fill_between(grid, 100 * low, 100 * high, **band)
            has = np.isfinite(median)
            if has.any():
                low, high = median_interval(best)
                bottom.plot(grid[has], median[has], **style)
                bottom.fill_between(grid[has], low[has], np.where(np.isfinite(high), high, 1e6)[has], **band)
                seen += [low[has].min(), best[:, has][np.isfinite(best[:, has])].max()]
        top.set(title=p, ylim=(-3, 103), yticks=(0, 50, 100), xscale="log", xlim=(start, max_time))
        if seen:
            bottom.set(yscale="log", ylim=(min(seen) * 0.97, max(seen) * 1.03))
            bottom.yaxis.set_major_locator(LogLocator(subs=(1, 1.5, 2, 3, 4, 5, 6, 8)))
            bottom.yaxis.set_major_formatter(FormatStrFormatter("%g"))
            bottom.yaxis.set_minor_locator(NullLocator())
        else:
            bottom.text(0.5, 0.5, "fewer than half of\nthe runs found a path", ha="center", va="center", transform=bottom.transAxes)
            bottom.set_yticks([])
        bottom.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        for ax in (top, bottom):
            ax.grid(alpha=0.25)
        if i % columns == 0:
            top.set_ylabel("success [%]")
            bottom.set_ylabel("median cost")
        if i >= len(names) - columns:
            bottom.set_xlabel("time [s]")
    fig.legend(*top.get_legend_handles_labels(), loc="outside upper center", ncols=len(variants), frameon=False)


def _official_run(job):
    """One run with the cheaper-parent search placed as in the OMPL and VAMP code."""
    params = AORRTCParams(sampler="direct", resample=True, resample_in_connect=False)
    return H._one_run(("official placement", params, *job))


def add_official_placement(frame, max_time, workers=8):
    """`frame` plus one more variant: cheaper parents only after the first path, and not in `connect`. Saved in cache/."""
    jobs = [(p, int(s), None, max_time) for p, s in frame[["problem", "seed"]].drop_duplicates().itertuples(index=False)]
    import planbench.envs.mbm.primitives as prim

    code = b"".join(
        Path(p).read_bytes()
        for p in (Path(planner_module.__file__), Path(planbench.planners.common.__file__), Path(H.__file__), prim.__file__)
    )
    file = H.CACHE / ("official_" + hashlib.sha1(repr(jobs).encode() + code).hexdigest()[:12] + ".pkl")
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
