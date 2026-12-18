"""Figures of the paper. Run from anywhere with the Python of the team repository.

Convergence, trade-off, ablation and relaxation are drawn from the saved results in results/frozen/connect_fix/. The path
panels reuse the pixels of saved figures; only the labels are set again in a readable size.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
REPO = next(
    d
    for d in (HERE.parents[2], HERE.parents[1] / "planning-skoltech-final")
    if (d / "results" / "frozen").exists()
)
FROZEN = REPO / "results" / "frozen"
FIXED = FROZEN / "connect_fix"  # written by scripts/rerun_connect_fix.py
BOUND = FIXED / "bound"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def paths():
    walk = np.asarray(Image.open(FIXED / "terrain" / "paths.png").convert("RGB"))
    panels = [
        (walk[50:714, x0:x1], t)
        for x0, x1, t in (
            (84, 748, "(a) Mountain"),
            (825, 1489, "(b) Serpentine"),
            (1566, 2230, "(c) Labyrinth"),
        )
    ]
    for name, title in (
        ("aorrtc-i", "(d) Slalom, AORRTC-i"),
        ("aorrtc_star", "(e) Slalom, AORRTC*"),
    ):
        im = np.asarray(
            Image.open(FROZEN / "piano_cost_slalom" / "paths" / f"{name}_path.png").convert("RGB")
        )
        dark = im.sum(axis=2) < 120
        rows = np.flatnonzero(dark.sum(axis=1) > 0.6 * im.shape[1])
        cols = np.flatnonzero(dark.sum(axis=0) > 0.6 * im.shape[0])
        panels.append((im[rows[0] + 2 : rows[-1] - 1, cols[0] + 2 : cols[-1] - 1], title))
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.72))
    for ax, (im, title) in zip(axes, panels, strict=True):
        ax.imshow(im, extent=(0, 10, 0, 10), interpolation="lanczos")
        ax.set(title=title, xticks=(), yticks=())
    handles = [
        Line2D([], [], color="C1", lw=1.5, label="AORRTC*"),
        Line2D([], [], color="C4", lw=1.5, ls="--", label="AORRTC-r"),
        Line2D([], [], color="C3", lw=1.5, ls="--", label="AORRTC-i"),
    ]
    fig.subplots_adjust(left=0, right=1, top=0.88, bottom=0.1, wspace=0.05)
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.29, -0.04), ncols=3, frameon=False
    )
    fig.text(0.8, 0.02, "piano poses: start (green), goal (red)", ha="center", fontsize=7)
    save(fig, "paths")


def median_interval(values, level=0.99):
    """Nonparametric interval for the median of each column, from the order statistics."""
    values, n, j = np.sort(values, axis=0), len(values), 1
    while 1 - 2 * binom.cdf(j, n, 0.5) >= level:
        j += 1
    return values[j - 1], values[n - j]


def convergence():
    runs = pd.DataFrame(json.loads((FIXED / "terrain" / "curves.json").read_text()))
    style = [
        ("RRT-Connect-i", "0.6", "--"),
        ("RRT-Connect", "0.25", "--"),
        ("AORRTC-i", "C3", ""),
        ("AORRTC-r", "C4", "--"),
        ("AORRTC-rs", "C2", "-"),
        ("AORRTC*", "C1", "-"),
    ]
    grid = np.geomspace(0.01, 10, 300)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95))
    for ax, name in zip(axes, ("mountain", "serpentine", "labyrinth"), strict=True):
        ends = []
        for planner, colour, dash in style:
            curves = runs[(runs["map"] == name) & (runs.planner == planner)].curve
            # AORRTC-i reports its only path shortly after the deadline: shown at the right edge.
            best = np.array(
                [
                    [
                        min(
                            (c for at, c in curve if at <= t or (t == grid[-1] and at < 10.5)),
                            default=np.inf,
                        )
                        for t in grid
                    ]
                    for curve in curves
                ]
            )
            median, (low, high) = np.median(best, axis=0), median_interval(best)
            has = np.isfinite(median)
            ends.append(median[-1])
            if not dash:
                ax.plot([10], median[-1:], "D", color=colour, ms=3.5, clip_on=False, zorder=6)
                continue
            ax.plot(grid[has], median[has], color=colour, ls=dash, lw=1.3)
            ax.fill_between(
                grid[has],
                low[has],
                np.where(np.isfinite(high), high, 1e3)[has],
                color=colour,
                alpha=0.13,
                lw=0,
            )
        room = 0.12 * (max(ends) - min(ends))
        ax.set(
            title=name.capitalize(),
            xlabel="time [s]",
            xscale="log",
            xlim=(0.01, 10),
            ylim=(min(ends) - room, max(ends) + 2 * room),
        )
        ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("median surface cost [m]")
    handles = [
        Line2D([], [], color=c, ls=s, lw=1.3, label=n + (" (OMPL)" if n.endswith("-i") else ""))
        if s
        else Line2D([], [], color=c, marker="D", ls="", ms=3.5, label=n + " (OMPL)")
        for n, c, s in style[::-1]
    ]
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.31, wspace=0.2)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=6,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
    )
    save(fig, "convergence")


def tradeoff():
    """True cost against path length of every final path, one marker shape per planner."""
    terrain = pd.read_csv(FIXED / "terrain" / "runs.csv").rename(
        columns={"map": "study", "planar": "length"}
    )
    runs = pd.concat([terrain, pd.read_csv(FIXED / "pilots.csv")])
    runs = runs[runs.valid]
    style = [
        ("RRT-Connect-i", "0.6", "x"),
        ("RRT-Connect", "0.25", "+"),
        ("AORRTC-i", "C3", "D"),
        ("AORRTC-r", "C4", "v"),
        ("AORRTC-rs", "C2", "s"),
        ("AORRTC*", "C1", "o"),
    ]
    panels = [
        ("mountain", "(a) Mountain", "planar length [m]"),
        ("serpentine", "(b) Serpentine", "planar length [m]"),
        ("labyrinth", "(c) Labyrinth", "planar length [m]"),
        ("slalom", "(d) Slalom", "unit-weight length"),
        ("table_pick", "(e) Table pick", "joint-space length"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.95))
    for ax, (study, title, xlabel) in zip(axes, panels, strict=True):
        for planner, colour, marker in style:
            d = runs[(runs.study == study) & (runs.planner == planner)]
            line = {"mew": 0.8} if marker in "x+" else {"mec": "white", "mew": 0.3}
            ax.plot(d.length, d.cost, marker, color=colour, ms=3.6, alpha=0.85, **line)
        ax.set(title=title, xlabel=xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("true cost")
    handles = [
        Line2D(
            [],
            [],
            color=c,
            marker=m,
            ls="",
            ms=4,
            label=n + (" (OMPL)" if n.endswith("-i") else ""),
        )
        for n, c, m in style[::-1]
    ]
    fig.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.33, wspace=0.28)
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=6,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.2,
    )
    save(fig, "tradeoff")


def ablation():
    f = pd.read_csv(FIXED / "ablation.csv")
    f["cost"] = f.cost.fillna(np.inf)
    m = f.pivot_table(index="problem", columns="variant", values="cost", aggfunc="median")
    change = 100 * (m.div(m["full"], axis=0) - 1)
    rows = [
        ("rejection sampling", "rejection sampling"),
        ("no shortcutting", "no shortcutting"),
        ("no cheaper parent", "no cheaper parent"),
        ("official placement", "cheaper parent,\nnot in connect"),
        ("alpha = 0.25", r"$\alpha = 0.25$"),
        ("alpha = 4", r"$\alpha = 4$"),
    ]
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ax.axvline(0, color="0.3", lw=0.7)
    for i, (v, _) in enumerate(rows):
        x, offset = change[v].to_numpy(), np.linspace(-0.22, 0.22, len(change))
        worse = x > 0
        ax.plot(x[worse], i + offset[worse], "o", ms=3, color="#c44e31", mec="white", mew=0.3)
        ax.plot(x[~worse], i + offset[~worse], "o", ms=3, color="#1f77b4", mec="white", mew=0.3)
        ax.plot([np.median(x)] * 2, [i - 0.36, i + 0.36], color="black", lw=1.4)
    ax.set_xscale("symlog", linthresh=5, linscale=1.6)
    ax.minorticks_off()
    ax.set_xticks(
        [-5, -2, 0, 2, 5, 10, 20, 50, 100], ["−5", "−2", "0", "2", "5", "10", "20", "50", "100"]
    )
    ax.set(
        xlim=(-8, 190),
        ylim=(len(rows) - 0.5, -0.5),
        yticks=range(len(rows)),
        yticklabels=[r[1] for r in rows],
        xlabel="change of the median final cost vs. full planner [%]",
    )
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.tick_params(axis="y", length=0)
    save(fig, "ablation")


def relaxation():
    names = {
        "mountain": "Mountain",
        "serpentine": "Serpentine",
        "labyrinth": "Labyrinth",
        "slalom": "Slalom",
        "table_pick": "Table pick",
    }
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True)
    for ax, file, colour, title in (
        (axes[0], "summary.csv", "#00796b", "vs. strict batches"),
        (axes[1], "vs_original.csv", "#c44e31", "vs. original schedule"),
    ):
        d = pd.read_csv(BOUND / file)
        d = (
            d[(d.stage == "reference") & (d.variant == "adaptive")]
            .set_index("map")
            .loc[list(names)]
        )
        y = np.arange(len(d))
        ax.hlines(y, -d.saving_pct_high, -d.saving_pct_low, color=colour, lw=1.4)
        ax.plot(-d.saving_pct, y, "o", color=colour, ms=4)
        ax.axvline(0, color="0.3", lw=0.7, ls="--")
        ax.set(title=title, yticks=y, yticklabels=names.values(), ylim=(len(d) - 0.5, -0.5))
        ax.grid(axis="x", alpha=0.25, lw=0.5)
        ax.tick_params(axis="y", length=0)
    fig.supxlabel("paired cost increase of adaptive relaxation [%]", fontsize=8, y=0.0)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.88, bottom=0.25, wspace=0.1)
    save(fig, "relaxation")


if __name__ == "__main__":
    paths()
    convergence()
    tradeoff()
    ablation()
    relaxation()
