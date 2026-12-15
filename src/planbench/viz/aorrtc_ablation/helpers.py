"""Given code: test problems, budget, shortcutting, plots and the experiment runner."""

from __future__ import annotations

import functools
import hashlib
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, is_dataclass
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one thread per run, so parallel runs do not compete
    os.environ.setdefault(_v, "1")
os.environ.setdefault("MUJOCO_GL", "egl")  # videos are rendered without a window; must be set before mujoco is imported

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from planbench.core.path import simplify_path
from planbench.core.planner import Budget as _Budget
from planbench.core.planner import BudgetTracker
from planbench.core.validate import validate_path
from planbench.envs import make_moonwalker_task
from planbench.planners import AORRTC
from planbench.viz.planar import plot_task

import planbench.planners.aorttc as planner_module
import planbench.planners.common  # included in the experiment cache key

from . import rotate3d

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CACHE = REPO / "results" / "frozen" / "panda_ablation" / "cache"  # saved results of the long experiments
START, GOAL, PATH, CAND = "tab:green", "tab:red", "tab:blue", "tab:orange"
DISCS = ((0, -1.3, 0.5), (0, -0.45, 0.5), (0, 1.35, 0.55), (0, 2.3, 0.6), (-2, 0.2, 0.55), (2, 0.6, 0.5))


# ------------------------------------------------------------------ problems and budget
@functools.cache
def problem(name="discs"):
    """"discs" (2-D, main example) or a Panda request such as "box/1"."""
    if name == "discs":
        return make_moonwalker_task(flat=True, objective="path_length", obstacles=DISCS, name="discs")
    from planbench.envs.mbm import make_mbm_task

    scene, request = name.split("/")
    return make_mbm_task(scene, int(request))


def Budget(max_work=None, max_time=None):
    """budget.tick() counts one unit of work; budget.exhausted() says when to stop."""
    return BudgetTracker(_Budget(max_time=max_time, max_work=max_work))


def make_simplify(task, rng):
    """Shortcutting, the same routine the team's planner uses: skip states that a straight line can replace."""
    return lambda path: simplify_path(task.space, task.objective, path, rng, max_iters=150)


def length(space, path):
    return sum(space.distance(a, b) for a, b in zip(path[:-1], path[1:]))


# ------------------------------------------------------------------ plots
def show_problem(task, path=None, ax=None, title=None):
    """The map with start, goal and an optional path. Returns the axes."""
    if ax is None:
        ax = plt.subplots(figsize=(6.5, 5.5))[1]
    fig = ax.figure
    engine, spacing = fig.get_layout_engine(), {k: getattr(fig.subplotpars, k) for k in ("left", "right", "bottom", "top", "wspace", "hspace")}
    plot_task(task, path, ax=ax, title=title or task.name)
    # plot_task puts one legend below the whole figure and makes room for it. Here every map keeps its own legend.
    for legend in list(fig.legends):
        legend.remove()
    ax.legend(loc="lower left", fontsize=8, framealpha=0.8)
    fig.subplots_adjust(**spacing)
    fig.set_layout_engine(engine)
    return ax


def draw_tree(ax, tree, color, lw=0.8):
    for i in range(1, len(tree)):
        a, b = tree.states[tree.parent[i]], tree.states[i]
        ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=color, lw=lw, zorder=4)


def ellipse(ax, start, goal, c_max, **kw):
    """Boundary of the informed set |x - start| + |x - goal| < c_max."""
    c_min, t = np.linalg.norm(goal - start), np.linspace(0, 2 * np.pi, 200)
    u = (goal - start) / c_min
    p = np.outer(np.cos(t) * c_max / 2, u) + np.outer(np.sin(t) * np.sqrt(c_max**2 - c_min**2) / 2, [-u[1], u[0]])
    ax.plot(*((start + goal) / 2 + p).T, **{"color": "k", "ls": "--", "lw": 1, **kw})


def show_search(task, result, title=None, c_max=None, ax=None):
    """Both trees of one search, and the path if it found one."""
    ax = show_problem(task, result.path, ax, title)
    draw_tree(ax, result.start_tree, START)
    draw_tree(ax, result.goal_tree, GOAL)
    if c_max is not None and np.isfinite(c_max):
        ellipse(ax, task.start, task.goal, c_max)
    return ax


def shortcut_jumps(space, path):
    """
    Repeats the greedy phase of the team's `simplify_path` for path length and records every jump.

    Args:
        space (Space): The team's planbench Space.
        path (np.ndarray): States from start to goal, shape (n, dim).

    Returns:
        list: One tuple (i, j, blocked) per jump. i and j are the states it connects, and `blocked`
            lists the farther states that were tried first but are not reachable in a straight line.
    """
    jumps, i, last = [], 0, len(path) - 1
    while i < last:
        blocked, j = [], last
        while j > i + 1 and not space.is_motion_valid(path[i], path[j]):
            blocked.append(j)
            j -= 1
        jumps.append((i, j, blocked))
        i = j
    return jumps


def show_shortcutting(task, path):
    """
    Draws shortcutting on a 2-D path: one panel per jump, then the path before and after.

    Args:
        task (Task): Planning problem with a 2-D space.
        path (np.ndarray): States from start to goal, shape (n, 2).
    """
    space, jumps = task.space, shortcut_jumps(task.space, path)
    kept = [0] + [j for _, j, _ in jumps]
    rows = (len(jumps) + 2) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4.6 * rows), squeeze=False)
    for ax in axes.flat[len(jumps) + 1:]:
        ax.set_visible(False)

    def label(ax, i):
        ax.annotate(str(i), path[i], xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10,
                    fontweight="bold", zorder=10, bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})

    for k, (ax, (i, j, blocked)) in enumerate(zip(axes.flat, jumps)):
        show_problem(task, ax=ax, title=f"Jump {k + 1}: from state {i} to state {j} ({len(blocked)} farther states blocked)")
        ax.plot(*path.T, ".-", color="0.6", lw=1.2, ms=6, zorder=5, label="original path")
        for n, b in enumerate(blocked):
            ax.plot(*path[[i, b]].T, "--", color=CAND, lw=1, zorder=4, label="blocked" if n == 0 else None)
        done = kept[: k + 1]
        if k > 0:
            ax.plot(*path[done].T, "-", color=PATH, lw=1.2, zorder=6, label="earlier jumps")
        ax.plot(*path[[i, j]].T, "-o", color=PATH, lw=2.5, ms=7, zorder=8, label="this jump")
        for q in (i, j):
            label(ax, q)
        ax.legend(fontsize=8, loc="lower left")

    ax = axes.flat[len(jumps)]
    show_problem(task, ax=ax, title="Before and after")
    ax.plot(*path.T, ".-", color="0.6", lw=1.2, ms=6, zorder=5, label=f"before: {len(path)} states, length {length(space, path):.2f}")
    ax.plot(*path[kept].T, "-o", color=PATH, lw=2.5, ms=7, zorder=8, label=f"after: {len(kept)} states, length {length(space, path[kept]):.2f}")
    for q in kept:
        label(ax, q)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()


def show_useful(task, c_max):
    """
    Draws three example vertices on the `discs` map and compares c + h_hat(x) with c_max.

    Args:
        task (Task): The `discs` problem.
        c_max (float): Cost of the best path so far.
    """
    space, start, goal = task.space, task.start, task.goal
    routes = [  # (title, states from the start to x)
        ("A: cheap route to x", np.array([start, [-2.4, 0.9], [-1.0, 1.0]])),
        ("B: same x, longer route", np.array([start, [-2.0, -0.7], [-1.0, 0.0], [-1.0, 1.0]])),
        ("C: x too far away", np.array([start, [-1.5, -2.2]])),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    bars = axes[1, 1]
    for row, (ax, (title, route)) in enumerate(zip(axes.flat, routes)):
        x, c = route[-1], length(space, route)
        h = space.distance(x, goal)
        useful = c + h < c_max
        show_problem(task, ax=ax, title=f"{title}: {'useful' if useful else 'not useful'}")
        ellipse(ax, start, goal, c_max, label=f"straight lines add up to c_max = {c_max:.2f}")
        ax.plot(*route.T, "-o", color=PATH, lw=2.5, ms=5, zorder=8, label=f"route to x, c = {c:.2f}")
        ax.plot(*np.array([x, goal]).T, "--", color=CAND, lw=2, zorder=8, label=f"straight line to the goal, {h:.2f}")
        ax.plot(*x, "kX", ms=10, zorder=9)
        ax.annotate("x", x, xytext=(0, 10), textcoords="offset points", ha="center", fontsize=12, fontweight="bold", zorder=10)
        ax.legend(*[v[2:] for v in ax.get_legend_handles_labels()], fontsize=8,  # skip start and goal
                  loc="upper right" if x[1] < 0 else "lower right")

        bars.barh(row, c, height=0.5, color=PATH, edgecolor="white", lw=2, label="cost to reach x" if row == 0 else None)
        bars.barh(row, h, left=c, height=0.5, color=CAND, edgecolor="white", lw=2, label="straight line to the goal" if row == 0 else None)
        bars.text(c / 2, row, f"{c:.2f}", ha="center", va="center", color="white", fontweight="bold")
        bars.text(c + h / 2, row, f"{h:.2f}", ha="center", va="center", color="black", fontweight="bold")
        bars.text(max(c + h, c_max) + 0.12, row, f"{c + h:.2f}  {'useful' if useful else 'not useful'}", va="center")
    bars.axvline(c_max, color="k", ls="--", lw=1.5)
    bars.text(c_max, -0.42, f"c_max = {c_max:.2f} ", ha="right", va="bottom")
    bars.set(yticks=range(len(routes)), yticklabels=["A", "B", "C"], xlim=(0, 12), ylim=(3.1, -0.75),
             xlabel="cheapest possible path through this vertex", title="Does the total stay below c_max?")
    bars.spines[["top", "right"]].set_visible(False)
    bars.legend(fontsize=8, loc="lower left", ncols=2, frameon=False)
    fig.tight_layout()


def show_cost_axis(task, tree, c_max=None):
    """
    Draws the cost-augmented space of a 2-D task: drag to rotate, wheel to zoom, double click to reset.

    The height is the cost-to-come. The grey cone is the straight-line minimum.
    Obstacles are columns, because no finite cost reaches the inside. They are cut at the top of the axis.

    Args:
        task (Task): Planning problem with a 2-D space.
        tree (Tree): Tree rooted at the start.
        c_max (float, optional): Top of the cost axis. Defaults to None (chosen from the data).
    """
    space, green, red, grey = task.space, "#2ca02c", "#d62728", "#555555"
    s = [[float(x), float(y), float(c)] for (x, y), c in zip(tree.states, tree.costs)]
    root, goal = s[0][:2], [float(v) for v in task.goal]

    def cone(x, y):
        return [float(x), float(y), float(np.hypot(x - root[0], y - root[1]))]

    h = float(space.distance(task.start, task.goal))
    top = float(c_max or np.ceil(max(tree.costs.max(), h)))
    shapes = []
    if task.name == "discs":  # no finite cost reaches the inside of an obstacle, so each disc is a column without a top
        t, levels = np.linspace(0, 2 * np.pi, 25), np.linspace(0, top, 7)
        for x, y, r in DISCS:
            ring = [(float(x + r * np.cos(a)), float(y + r * np.sin(a))) for a in t]
            shapes.append({"kind": "area", "color": grey, "floor": True, "points": [[*p, 0.0] for p in ring]})
            for a, p, q in zip(t, ring[:-1], ring[1:]):
                shade = int(105 + 45 * np.cos(a - 2.2))  # lighter on one side, so that the column looks round
                shapes += [{"kind": "area", "color": f"rgb({shade},{shade},{shade + 8})", "alpha": 0.3,
                            "points": [[*p, u], [*q, u], [*q, v], [*p, v]]} for u, v in zip(levels[:-1], levels[1:])]
            shapes.append({"kind": "area", "color": "#777777", "alpha": 0.35, "edge": "#333333", "points": [[*p, top] for p in ring]})
    gx, gy = np.linspace(space.low[0], space.high[0], 17), np.linspace(space.low[1], space.high[1], 13)
    shapes += [{"kind": "area", "color": "#888888", "alpha": 0.18, "edge": "#777777", "width": 0.5,
                "points": [cone(a, c), cone(b, c), cone(b, d), cone(a, d)]}
               for a, b in zip(gx[:-1], gx[1:]) for c, d in zip(gy[:-1], gy[1:])]
    for i in range(1, len(tree)):  # short pieces, so that each one is drawn correctly in front of or behind a column
        a, b = np.array(s[tree.parent[i]]), np.array(s[i])
        cut = [(a + w * (b - a)).tolist() for w in np.linspace(0, 1, int(np.ceil(np.linalg.norm(b - a) / 0.4)) + 1)]
        shapes += [{"kind": "line", "color": green, "width": 1.6, "points": [p, q]} for p, q in zip(cut[:-1], cut[1:])]
    shapes += [{"kind": "dot", "color": green, "size": 2.2, "points": [p]} for p in s[1:]]
    shapes += [{"kind": "dot", "color": green, "size": 8, "points": [s[0]]},
               {"kind": "line", "color": red, "width": 3, "points": [[*goal, 0.0], [*goal, h]]},
               {"kind": "dot", "color": red, "size": 7, "points": [[*goal, 0.0]]},
               {"kind": "dot", "color": red, "size": 5, "points": [[*goal, h]]}]
    ticks = [[int(v) for v in range(int(np.ceil(a)), int(b) + 1)] for a, b in zip(space.low, space.high)]
    display(rotate3d.view(
        shapes, [*map(float, space.low), 0.0], [*map(float, space.high), top], [*ticks, list(range(0, int(top) + 1, 2))],
        ["x", "y", "cost-to-come c"], "Start tree in the cost-augmented space",
        labels=[{"text": "start", "point": s[0], "dy": -14}, {"text": "goal", "point": [*goal, h], "dy": -12}],
        legend=[("start tree", green), (f"goal, cost at least {h:.2f}", red), ("straight-line minimum", "#cfcfcf"), ("obstacles, cost = \u221e inside", "#8a8a8a")]))


def animate_aorrtc(task, seed=6, max_work=900, opts=None):
    """
    Replays one `aorrtc` run step by step: play, pause, or move with the slider and the arrows.

    Args:
        task (Task): The `discs` problem.
        seed (int, optional): Seed of the run. Defaults to 6.
        max_work (int, optional): Work budget. More work means more steps to watch. Defaults to 900.
        opts (Options, optional): Options of the planner. Defaults to None (the full planner).
    """
    from . import search_player  # imports aorrtc, so load it only when it is needed

    if task.name != "discs":
        raise ValueError("the animation only knows the obstacles of the `discs` map")
    data, _ = search_player.record(task, seed, max_work, opts or search_player.A.Options(), make_simplify, Budget)
    display(search_player.player(task, data, DISCS))


def show_parent_choice(task, tree, x, c, choose, alphas=(0.0, 1.0, 4.0)):
    """
    Draws which vertices may reach x within cost c, and which one is chosen for each alpha.

    Args:
        task (Task): Planning problem with a 2-D space.
        tree (Tree): Tree to choose a parent from.
        x (np.ndarray): State that needs a parent, shape (2,).
        c (float): Cost limit for reaching x.
        choose (callable): `choose(alpha)` returns the index of the chosen vertex, or None.
        alphas (tuple, optional): Weights of the cost axis, one panel each. Defaults to (0.0, 1.0, 4.0).
    """
    d = task.space.distance_many(tree.states, x)
    ok = tree.costs + d < c
    fig, axes = plt.subplots(1, len(alphas), figsize=(5 * len(alphas), 5), squeeze=False)
    for ax, alpha in zip(axes.flat, alphas):
        i = choose(alpha)
        result = "no parent" if i is None else f"parent cost {tree.costs[i]:.2f} + distance {d[i]:.2f} = {tree.costs[i] + d[i]:.2f}"
        show_problem(task, ax=ax, title=f"alpha = {alpha:g}\n{result}")
        draw_tree(ax, tree, "0.75")
        ax.plot(*tree.states[ok].T, ".", color=CAND, zorder=6, label="allowed parents")
        ax.plot(*x, "kx", ms=9, mew=2, zorder=9, label="x")
        if i is not None:
            ax.plot(*np.array([tree.states[i], x]).T, "-o", color=PATH, zorder=8, label="chosen parent")
        ax.get_legend().remove()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{ok.sum()} of {len(tree)} vertices can reach x within c = {c:.2f}")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), frameon=False)  # below the maps, so it covers nothing


def show_semi_axes(d=8.0, c_max=10.0):
    """Where the semi-axes of the informed set come from: d is the straight line start-goal, c_max the cost to beat."""
    a, b = c_max / 2, np.sqrt(c_max**2 - d**2) / 2  # long and short semi-axis
    start, goal, t = np.array([-d / 2, 0]), np.array([d / 2, 0]), np.linspace(0, 2 * np.pi, 200)
    fig = plt.figure(figsize=(13, 8.6))
    axes = [fig.add_subplot(2, 2, i) for i in (1, 2, 3)]
    note = {"fontsize": 12, "ha": "center", "va": "center", "bbox": {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5}}
    for ax in axes:
        ax.set(xlim=(-a - 1.1, a + 1.1), ylim=(-b - 1.5, b + 1.3), aspect="equal")
        ax.axis("off")

    def ends(ax):
        ax.plot(*start, "o", color=START, ms=10, zorder=5)
        ax.plot(*goal, "o", color=GOAL, ms=10, zorder=5)
        ax.text(start[0], 0.3, "start", ha="center", va="bottom")
        ax.text(goal[0] + 0.1, 0.3, "goal", ha="left", va="bottom")

    def outline(ax):
        ax.fill(a * np.cos(t), b * np.sin(t), color="0.94", zorder=0)
        ax.plot(a * np.cos(t), b * np.sin(t), color="0.35", lw=1.5)
        ends(ax)

    ax = axes[0]  # the edge: start -> x -> goal has length c_max
    outline(ax)
    for angle, colour in ((1.15, PATH), (4.1, CAND)):
        x = np.array([a * np.cos(angle), b * np.sin(angle)])
        l1, l2 = np.linalg.norm(x - start), np.linalg.norm(goal - x)
        ax.plot(*np.array([start, x, goal]).T, color=colour, lw=2)
        ax.plot(*x, "o", color=colour, ms=8)
        ax.text(*(start + x) / 2, f"{l1:.1f}", **note)
        ax.text(*(goal + x) / 2, f"{l2:.1f}", **note)
        ax.text(x[0], x[1] + 0.65 * np.sign(x[1]), f"{l1:.1f} + {l2:.1f} = {c_max:g}", ha="center", va="center", fontsize=12)
    ax.set_title("1. The edge: start to x to goal has length $c_{max}$")

    ax = axes[1]  # x at the right end
    outline(ax)
    ax.plot(a, 0, "o", color=PATH, ms=8, zorder=6)
    ax.text(a + 0.2, 0.1, "x", fontsize=13, va="bottom")
    gap = a - d / 2
    for y, x0, x1, colour, s in ((1.25, -d / 2, a, PATH, f"start to x: {d:g} + {gap:g} = {d + gap:g}"), (-0.8, d / 2, a, CAND, f"x to goal: {gap:g}"),
                                 (-b - 0.5, 0, a, "black", "long semi-axis = $c_{max}$ / 2 = " + f"{a:g}")):
        ax.annotate("", (x1, y), (x0, y), arrowprops={"arrowstyle": "<->", "color": colour, "lw": 1.8, "shrinkA": 0, "shrinkB": 0})
        ax.text((x0 + x1) / 2 - (1.9 if colour == CAND else 0), y + (0.4 if y > 0 else 0 if colour == CAND else -0.4), s, ha="center", va="center", fontsize=12)
    ax.plot([0, 0], [-b - 0.6, 0], ":", color="0.5", lw=1)
    ax.plot([a, a], [-b - 0.6, 0], ":", color="0.5", lw=1)
    ax.set_title("2. Length: put x at the end")

    ax = axes[2]  # x at the top: Pythagoras
    outline(ax)
    ax.fill([0, d / 2, 0], [0, 0, b], color=PATH, alpha=0.18)
    ax.plot([start[0], 0, goal[0]], [0, b, 0], color=PATH, lw=2)
    ax.plot([0, d / 2], [0, 0], color=GOAL, lw=2)
    ax.plot([0, 0], [0, b], color="black", lw=2.5)
    ax.plot([0.3, 0.3, 0], [0, 0.3, 0.3], color="0.3", lw=1)
    ax.plot(0, b, "o", color=PATH, ms=8)
    ax.text(0, b + 0.4, "x", fontsize=13, ha="center")
    ax.text(d / 4 + 0.1, b / 2 - 0.1, "$c_{max}$ / 2 = " + f"{a:g}", **note)
    ax.text(-d / 4 - 0.1, b / 2 - 0.1, "$c_{max}$ / 2 = " + f"{a:g}", **note)
    ax.text(d / 4, -0.45, f"d / 2 = {d / 2:g}", ha="center", va="center", fontsize=12)
    ax.text(-0.2, b * 0.22, f"{b:g}", ha="right", va="center", fontsize=12, weight="bold")
    ax.text(0, -b - 0.65, f"short semi-axis = $\\sqrt{{{a:g}^2 - {d / 2:g}^2}}$ = {b:g}", ha="center", va="center", fontsize=12)
    ax.set_title("3. Width: put x in the middle, use Pythagoras")

    ax = fig.add_subplot(2, 2, 4, projection="3d")  # one long axis, all others equal
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, np.pi, 40))
    ax.plot_surface(a * np.cos(v), b * np.sin(v) * np.cos(u), b * np.sin(v) * np.sin(u), color="0.8", alpha=0.25, linewidth=0)
    ax.plot(np.zeros(200), b * np.cos(t), b * np.sin(t), color="0.35", lw=1.5)
    for end, colour, s in (((a, 0, 0), "black", f"{a:g}"), ((0, b, 0), PATH, f"{b:g}"), ((0, 0, b), CAND, f"{b:g}")):
        ax.plot(*np.array([(0, 0, 0), end]).T, color=colour, lw=3)
        ax.text(*(np.array(end) * 1.18), s, fontsize=13, weight="bold", ha="center", va="center")
    ax.plot(*[[c] for c in (*start, 0)], "o", color=START, ms=9)
    ax.plot(*[[c] for c in (*goal, 0)], "o", color=GOAL, ms=9)
    ax.set_box_aspect((2 * a, 2 * b, 2 * b), zoom=1.3)
    ax.view_init(18, -62)
    ax.axis("off")
    ax.set_title("4. In 3-D: one long semi-axis, two equal short ones")
    fig.tight_layout()


def show_samples(task, points, c_max, title=None):
    ax = show_problem(task, title=title)
    ax.plot(*np.asarray(points).T, ".", color=CAND, ms=4, zorder=6)
    ellipse(ax, task.start, task.goal, c_max)
    return ax


def show_progress(histories, x="work", labels=None, ax=None, end=None):
    """Best cost against budget, one staircase per run. `end`: draw every line up to this budget."""
    ax = ax or plt.subplots(figsize=(7, 4))[1]
    for i, h in enumerate(histories):
        line, = ax.step([getattr(s, x) for s in h], [s.cost for s in h], where="post", marker=".", label=labels[i] if labels else None)
        if h and end is not None:
            ax.plot([getattr(h[-1], x), end], [h[-1].cost] * 2, color=line.get_color())
    ax.set(xlabel={"work": "work (extension attempts)", "time": "time [s]"}[x], ylabel="best path cost")
    ax.set_xlim(left=0)  # a line starts when its run finds the first path
    if labels:
        ax.legend()
    return ax


# ------------------------------------------------------------------ experiments
def _variant_kwargs(variant):
    """Parameters of one variant as planner kwargs (dataclass or mapping)."""
    return asdict(variant) if is_dataclass(variant) else dict(variant)


def _one_run(job):
    label, variant, name, seed, max_work, max_time = job
    task = problem(name)
    result = AORRTC(task, seed=seed, **_variant_kwargs(variant)).solve(_Budget(max_work=max_work, max_time=max_time))
    h = result.events
    if max_time is not None:  # a solution recorded after the deadline does not count
        h = [s for s in h if s.time <= max_time]
    ok = bool(h) and validate_path(task.space, task.objective, h[-1].path, start=task.start, goal=task.goal).valid
    return {"variant": label, "problem": name, "seed": seed, "solved": ok, "cost": h[-1].cost if ok else np.inf,
            "first_cost": h[0].cost if ok else np.inf, "first_time": h[0].time if ok else np.inf,
            "improvements": max(0, len(h) - 1), "work": result.stats.iterations, "seconds": result.wall_time,
            "curve": [(s.work, s.time, s.cost) for s in h] if ok else []}


def run_experiment(variants, problems, seeds, *, max_work=None, max_time=None, workers=8):
    """Run every variant on every problem with the same seeds.

    Results are saved in cache/. Changing the shared AORRTC planner or any setting triggers a new run.
    """
    key = repr(({k: _variant_kwargs(v) for k, v in variants.items()}, list(problems), list(seeds), max_work, max_time))
    import planbench.envs.mbm.primitives as prim

    code = b"".join(
        Path(p).read_bytes()
        for p in (Path(planner_module.__file__), Path(planbench.planners.common.__file__), __file__, prim.__file__)
    )
    file = CACHE / (hashlib.sha1(key.encode() + code).hexdigest()[:12] + ".pkl")
    if file.exists():
        return pd.read_pickle(file)
    jobs = [(k, v, p, s, max_work, max_time) for p in problems for s in seeds for k, v in variants.items()]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        # Random order: with equal run times, a variant could otherwise stay on the same (fast or slow) CPU core.
        order = np.random.default_rng(0).permutation(len(jobs))
        rows = dict(zip(order, pool.map(_one_run, [jobs[i] for i in order])))
    frame = pd.DataFrame([rows[i] for i in range(len(jobs))])
    print(f"{len(jobs)} runs in {time.perf_counter() - t0:.0f} s")
    file.parent.mkdir(exist_ok=True)
    frame.to_pickle(file)
    return frame


def summary(frame, baseline):
    """Median final cost per variant, and paired wins/losses against `baseline` (same problem and seed).

    An unsolved run counts as infinite cost.
    """
    rows = []
    for (p, v), g in frame.groupby(["problem", "variant"], sort=False):
        b = frame[(frame.problem == p) & (frame.variant == baseline)].set_index("seed").cost
        c = g.set_index("seed").cost
        rows.append({"problem": p, "variant": v, "solved": f"{g.solved.sum()}/{len(g)}", "median first": g.first_cost.median(),
                     "median final": c.median(), "wins": int((c < b - 1e-6).sum()), "losses": int((c > b + 1e-6).sum()),
                     "median work": g.work.median()})
    return pd.DataFrame(rows).round(3)


def show_medians(frame, x="time"):
    """Median best cost over seeds against budget, one panel per problem. Unsolved counts as infinite."""
    names = list(dict.fromkeys(frame.problem))
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 3.8), squeeze=False)
    k = {"work": 0, "time": 1}[x]
    for ax, p in zip(axes[0], names):
        f = frame[frame.problem == p]
        grid = np.linspace(0, f["work" if x == "work" else "seconds"].max(), 300)
        for v, g in f.groupby("variant", sort=False):
            at = [[min((c[2] for c in curve if c[k] <= t), default=np.inf) for t in grid] for curve in g.curve]
            m = np.median(at, axis=0)
            ax.plot(grid, np.where(np.isfinite(m), m, np.nan), label=v)
        ax.set(title=p, xlabel="time [s]" if x == "time" else "work", ylabel="median best cost")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    return fig
