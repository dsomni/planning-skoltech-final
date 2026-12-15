"""Map-level graphics for the bound policy study on the shared planner."""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.spatial import ConvexHull

from planbench.envs import MoonwalkerSpace, SE2PianoSpace
from planbench.envs.relaxation_queries import QUERY_NAMES, make_query
from planbench.viz.scene3d import _mesh

MAPS = {
    "mountain": "Mountain",
    "serpentine": "Serpentine",
    "labyrinth": "Labyrinth",
    "slalom": "Piano · slalom",
    "table_pick": "Panda · table pick",
}
LABELS = {
    "original": "Original",
    "strict": "Strict batches",
    "fixed05": "Fixed 5%",
    "fixed10": "Fixed 10%",
    "fixed20": "Fixed 20%",
    "stagnation": "Stagnation",
    "adaptive": "Adaptive",
}
INK, TEAL, RUST = "#203447", "#00796C", "#BC512D"
STYLES = {
    "original": (INK, "-"),
    "strict": (RUST, (0, (5, 2))),
    "adaptive": (TEAL, (0, (2, 1))),
}
THEME: dict[Any, Any] = {
    "font.size": 9,
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.edgecolor": "#b3c2ca",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.axisbelow": True,
}


def _save(fig, destination: Path):
    fig.savefig(destination, dpi=240, bbox_inches="tight", pad_inches=0.07, facecolor="white")
    plt.close(fig)


def map_overview(output: Path) -> None:
    """Draw four 10 m square maps with shared elevation contours for the report."""
    with plt.rc_context(THEME):
        fig, panels = plt.subplots(1, 4, figsize=(8.6, 2.45), layout="constrained")
        x, y = np.meshgrid(*[np.linspace(0, 10, 241)] * 2)
        tasks = [make_query("moonwalker", "test", i) for i in range(3)]
        tasks.append(make_query("se2", "test", 0))
        heights = []
        for task in tasks[:3]:
            assert isinstance(task.space, MoonwalkerSpace)
            heights.append(task.space.height(x, y))
        levels = np.linspace(0, max(np.max(z) for z in heights), 12)
        for i, (ax, task) in enumerate(zip(panels, tasks, strict=True)):
            if i < 3:
                assert isinstance(task.space, MoonwalkerSpace)
                ax.contourf(x, y, heights[i], levels=levels, cmap="YlGnBu")
                for cx, cy, radius in task.space.obstacles:
                    ax.add_patch(Circle((cx, cy), radius, fc="#42454c", ec="white", lw=0.6))
            else:
                assert isinstance(task.space, SE2PianoSpace)
                ax.set_facecolor("#f4f7f9")
                for wall in task.space.obstacles:
                    ax.add_patch(Polygon(np.asarray(wall.exterior.coords), fc="#42454c"))
                for pose, color in [(task.start, TEAL), (task.goal, RUST)]:
                    corners = np.asarray(task.space.polygon(pose).exterior.coords)
                    ax.add_patch(Polygon(corners, fc=color, alpha=0.45))
            for state, marker, color in [(task.start, "o", TEAL), (task.goal, "D", RUST)]:
                ax.scatter(*state[:2], s=34, marker=marker, c=color, edgecolor="white", lw=0.7)
            ax.set(xlim=(0, 10), ylim=(0, 10), xticks=[0, 5, 10], yticks=[0, 5, 10], aspect="equal")
            ax.set_title(MAPS[task.name], loc="left")
        _save(fig, output / "maps.png")


def _line_legend():
    return [
        Line2D([], [], color=color, ls=style, lw=2, label=LABELS[method])
        for method, (color, style) in STYLES.items()
    ]


def _grid():
    fig, grid = plt.subplots(2, 3, figsize=(9.0, 5.2), layout="constrained")
    grid[1, 2].axis("off")
    return fig, grid.flatten()


def _key(ax, title, notes, *, paths=False):
    ax.text(0.06, 0.93, title, fontsize=10, fontweight="bold", transform=ax.transAxes, va="top")
    lines = _line_legend()
    if paths:
        for marker, label in [("o", "Start"), ("D", "Goal")]:
            lines.append(
                Line2D(
                    [],
                    [],
                    marker=marker,
                    mfc=INK if label == "Start" else "#DF8B23",
                    mec="white",
                    ls="",
                    ms=7,
                    label=label,
                )
            )
    ax.legend(
        handles=lines,
        loc="upper left",
        bbox_to_anchor=(0.045, 0.84),
        labelspacing=0.28 if paths else 0.5,
        frameon=False,
        handlelength=3.0,
        fontsize=9,
    )
    ax.text(
        0.06,
        0.015 if paths else 0.05,
        notes,
        fontsize=8.5,
        color="#455E70",
        transform=ax.transAxes,
        va="bottom",
        linespacing=1.35,
    )


def _convergence_panel(ax, frame):
    for method, (color, style) in STYLES.items():
        subset = frame[frame.variant == method].sort_values("checkpoint")
        x = subset.checkpoint.to_numpy()
        # A censored quantile has no finite y-coordinate. Break the line or
        # IQR instead of turning unsolved trials into zero-cost observations.
        y = subset[["q25", "median", "q75"]].replace(np.inf, np.nan).to_numpy().T
        ax.fill_between(x, y[0], y[2], color=color, alpha=0.10, lw=0)
        ax.plot(x, y[1], color=color, lw=1.65, ls=style)
    if not np.isfinite(frame[frame.variant.isin(STYLES)]["median"]).any():
        ax.text(0.5, 0.5, "Median remains infinite", ha="center", transform=ax.transAxes)
    ax.set(
        xlim=(0, frame.budget.iloc[0]),
        xlabel="Elapsed time (s)" if frame["mode"].iloc[0] == "time" else "Extension attempts",
        ylabel="Median cost",
    )
    ax.set_title(MAPS[frame["map"].iloc[0]], loc="left")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(color="#ced9df", lw=0.55, alpha=0.65)


def convergence(curves: pd.DataFrame, output: Path, folders: dict[str, Path]):
    """Show the same three schedules for every task under separate limits."""
    with plt.rc_context(THEME):
        for stage, name in [("reference", "convergence"), ("work", "convergence_work")]:
            selected = curves[curves.stage == stage]
            if selected.empty:
                continue
            fig, axes = _grid()
            for ax, map_name in zip(axes, MAPS, strict=False):
                part = selected[selected["map"] == map_name]
                if part.empty:
                    ax.axis("off")
                    continue
                _convergence_panel(ax, part)
                # Retain dedicated assets for team members using a single map.
                single, one = plt.subplots(figsize=(4.9, 3.3), layout="constrained")
                _convergence_panel(one, part)
                single.legend(
                    handles=_line_legend(),
                    loc="outside lower center",
                    ncol=3,
                    frameon=False,
                    fontsize=8,
                )
                _save(single, folders[map_name] / f"{name}.png")
            _key(
                axes[-1],
                "All trials",
                "Bands show the middle 50%.\nA curve starts when its\nmedian becomes finite.\nLower cost is better.",
            )
            _save(fig, output / f"{name}.png")


def savings(strict, original, output: Path):
    """Show both paired comparisons without aggregating unlike objectives."""
    with plt.rc_context(THEME):
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.50), layout="constrained", sharey=True)
        for ax, table, title, color in zip(
            axes,
            [strict, original],
            ["Against strict batches", "Against original"],
            [TEAL, RUST],
            strict=True,
        ):
            data = (
                table[(table.stage == "reference") & (table.variant == "adaptive")]
                .set_index("map")
                .reindex(MAPS)
            )
            ax.axvline(0, color=INK, lw=0.85, ls="--")
            for y, row in enumerate(data.itertuples()):
                if y % 2 == 0:
                    ax.axhspan(y - 0.48, y + 0.48, color="#F2F6F7", lw=0, zorder=-2)
                if not np.isfinite(row.saving_pct):
                    ax.text(
                        0.97,
                        y,
                        "No pairs",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=8,
                    )
                    continue
                ax.plot([row.saving_pct_low, row.saving_pct_high], [y, y], color=color, lw=1.7)
                ax.scatter(
                    [row.saving_pct_low, row.saving_pct_high],
                    [y, y],
                    marker="|",
                    color=color,
                    s=32,
                    lw=1,
                )
                ax.scatter(row.saving_pct, y, c=color, s=31, edgecolor="white", lw=0.6, zorder=3)
            ax.set_title(title, loc="left")
            # Leave space for estimates at the extremes, including all-tie maps.
            ax.margins(x=0.12)
            ax.set_yticks(range(len(MAPS)), labels=list(MAPS.values()))
            ax.set_ylim(len(MAPS) - 0.5, -0.5)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
            ax.tick_params(axis="y", length=0, pad=5)
            ax.spines["left"].set_visible(False)
            ax.grid(axis="x", lw=0.5, color="#C1D0DA", alpha=0.7)
        fig.supxlabel(
            "Adaptive cost savings, median and 95% interval   ·   Positive values favor adaptive",
            fontsize=9,
        )
        _save(fig, output / "savings.png")


def _panda_xy(task, paths):
    # The joint-space segments are straight. Forward kinematics along them
    # gives a generally curved end-effector trajectory in physical space.
    tool = task.objective.link
    projected = {}
    for key, path in paths.items():
        segments = []
        for a, b in pairwise(path):
            count = max(1, int(np.ceil(task.space.distance(a, b) / 0.02)))
            segments.append(np.linspace(a, b, count, endpoint=False))
        states = np.vstack([*segments, path[-1:]])
        projected[key] = np.asarray(
            [task.space.model.forward_kinematics(q)[tool][:2, 3] for q in states]
        ).tolist()
    obstacles = []
    for primitive in task.space.primitives:
        mesh = _mesh(primitive)
        if mesh is None:
            continue
        xy = mesh[0][:, :2]
        obstacles.append(xy[ConvexHull(xy).vertices].tolist())
    return {
        "tool": projected,
        "obstacles": obstacles,
        "endpoints": [
            task.space.model.forward_kinematics(q)[tool][:2, 3].tolist()
            for q in (task.start, task.goal)
        ],
    }


def _panda_background(ax, projection, start, goal):
    for poly in projection["obstacles"]:
        ax.add_patch(Polygon(poly, fc="#70869B", ec=INK, lw=0.6, alpha=0.16))
    # Frame the tool workspace rather than the whole tabletop.
    xy = np.concatenate(
        [np.asarray(path) for path in projection["tool"].values()] + [np.array([start, goal])]
    )
    center = (xy.min(axis=0) + xy.max(axis=0)) / 2
    radius = max(0.24, float(np.ptp(xy, axis=0).max()) * 0.62)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_aspect("equal")


def _path_panel(ax, task, map_name, paths, projection=None):
    if projection is not None:
        start, goal = projection["endpoints"]
        _panda_background(ax, projection, start, goal)
    else:
        task.space.draw_background(ax)
        start, goal = task.start[:2], task.goal[:2]
    for method, (color, style) in STYLES.items():
        if method not in paths:
            continue
        xy = np.asarray(paths[method])[:, :2]
        ax.plot(*xy.T, color=color, ls=style, lw=1.75, zorder=5)
    for position, marker, color in [(start, "o", INK), (goal, "D", "#DF8B23")]:
        ax.scatter(*position, marker=marker, c=color, s=32, edgecolor="white", lw=0.7, zorder=7)
    if not paths:
        ax.text(
            0.5,
            0.5,
            "No passing path",
            ha="center",
            transform=ax.transAxes,
            bbox={"fc": "white", "ec": "none"},
        )
    ax.set_title(MAPS[map_name], loc="left")
    ax.set(xlabel="x (m)", ylabel="y (m)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=5))


def trajectories(selected, output: Path, folders: dict[str, Path]):
    """Draw each policy's lowest-cost passing path for each reference map."""
    saved = json.loads((output / "trajectories.json").read_text())
    paths = {item["run_id"]: np.asarray(item["path"]) for item in saved if item.get("path")}
    checked = output / "geometry_checks.csv"
    selected = selected[selected.solved & selected.variant.isin(STYLES)].copy()
    if checked.exists():
        checks = pd.read_csv(checked, dtype={"run_id": str})
        if not set(selected.run_id) <= set(checks.run_id):
            raise ValueError("Geometry checks need to be rerun before selecting paths")
        selected = selected[selected.run_id.isin(checks.loc[checks.passed, "run_id"])]
    chosen = selected.sort_values(["final_cost", "seed"]).drop_duplicates(["map", "variant"])
    if not set(chosen.run_id) <= paths.keys():
        raise ValueError("Missing selected reference trajectories")
    chosen[["environment", "map", "variant", "run_id", "seed", "final_cost"]].to_csv(
        output / "plotted_paths.csv", index=False
    )
    with plt.rc_context(THEME):
        fig, axes = _grid()
        for ax, map_name in zip(axes, MAPS, strict=False):
            if map_name not in folders:
                ax.axis("off")
                continue
            examples = chosen[chosen["map"] == map_name]
            examples_by_method = {r.variant: paths[r.run_id] for r in examples.itertuples()}
            projection = None
            task = None
            if map_name == "table_pick":
                # Keep the projected coordinates of these specific paths so
                # figures remain reproducible without the optional Panda URDF.
                cache = folders[map_name] / "tool_projection.json"
                ids = dict(zip(examples.variant, examples.run_id, strict=True))
                # Timed reruns can produce different trajectories with the
                # same configuration ID. Cache against the actual coordinates.
                digest = hashlib.sha256()
                for method in sorted(examples_by_method):
                    digest.update(examples_by_method[method].astype("<f8").tobytes())
                path_hash = digest.hexdigest()
                existing = json.loads(cache.read_text()) if cache.exists() else {}
                if existing.get("run_ids") == ids and existing.get("path_hash") == path_hash:
                    projection = existing
                else:
                    task = make_query("panda", "test", 0)
                    projection = _panda_xy(task, examples_by_method)
                    projection.update(run_ids=ids, path_hash=path_hash)
                    cache.write_text(json.dumps(projection, indent=2) + "\n")
                examples_by_method = projection["tool"]
            else:
                env = "se2" if map_name == "slalom" else "moonwalker"
                index = QUERY_NAMES[env].index(map_name)
                task = make_query(env, "test", index)
            _path_panel(ax, task, map_name, examples_by_method, projection)
            single, one = plt.subplots(figsize=(4.35, 4.35), layout="constrained")
            _path_panel(one, task, map_name, examples_by_method, projection)
            single.legend(
                handles=[
                    item
                    for method, item in zip(STYLES, _line_legend(), strict=True)
                    if method in examples_by_method
                ],
                loc="outside lower center",
                ncol=3,
                fontsize=8,
                frameon=False,
            )
            _save(single, folders[map_name] / "paths.png")
        _key(
            axes[-1],
            "Selected paths",
            "Piano shows its center.\nPanda shows the tool\nprojected onto the table.",
            paths=True,
        )
        _save(fig, output / "paths.png")
