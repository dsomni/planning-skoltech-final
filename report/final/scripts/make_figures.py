"""Figures of the paper. Run from anywhere with the Python of the team repository.

Quantitative figures (ablation, relaxation) are drawn from the saved CSV files. The path and convergence
panels reuse the pixels of the saved notebook figures; only the axis labels are set again in a readable size.
"""
import io
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures"
REPO = HERE.parents[1] / "planning-skoltech-final"
FROZEN = REPO / "results" / "frozen"
BOUND = "origin/Duvan:results/frozen/07_bound_relaxation/"

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def branch_csv(name):
    text = subprocess.run(["git", "show", BOUND + name], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(text))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def paths():
    walk = np.asarray(Image.open(FROZEN / "moonwalker_comparison" / "paths.png").convert("RGB"))
    panels = [(walk[50:714, l:r], t) for l, r, t in ((84, 748, "(a) Mountain"), (825, 1489, "(b) Serpentine"), (1566, 2230, "(c) Labyrinth"))]
    for name, title in (("aorrtc-i", "(d) Slalom, AORRTC-i"), ("aorrtc_star", "(e) Slalom, AORRTC*")):
        im = np.asarray(Image.open(FROZEN / "piano_cost_slalom" / "paths" / f"{name}_path.png").convert("RGB"))
        dark = im.sum(axis=2) < 120
        rows = np.flatnonzero(dark.sum(axis=1) > 0.6 * im.shape[1])
        cols = np.flatnonzero(dark.sum(axis=0) > 0.6 * im.shape[0])
        panels.append((im[rows[0] + 2:rows[-1] - 1, cols[0] + 2:cols[-1] - 1], title))
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.72))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, extent=(0, 10, 0, 10), interpolation="lanczos")
        ax.set(title=title, xticks=(), yticks=())
    handles = [Line2D([], [], color="C1", lw=1.5, label="AORRTC*"), Line2D([], [], color="C4", lw=1.5, ls="--", label="AORRTC-r"),
               Line2D([], [], color="C3", lw=1.5, ls="--", label="AORRTC-i")]
    fig.subplots_adjust(left=0, right=1, top=0.88, bottom=0.1, wspace=0.05)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.29, -0.04), ncols=3, frameon=False)
    fig.text(0.8, 0.02, "piano poses: start (green), goal (red)", ha="center", fontsize=7)
    save(fig, "paths")


def convergence():
    im = np.asarray(Image.open(FROZEN / "moonwalker_comparison" / "convergence.png").convert("RGB"))
    grey = np.asarray(Image.open(FROZEN / "moonwalker_comparison" / "convergence.png").convert("L")).astype(int)
    labels = {"Mountain": (15.2, 14.8, 14.4, 14.0, 13.6), "Serpentine": (18.4, 17.6, 16.8, 16.0, 15.2, 14.4), "Labyrinth": (19, 18, 17, 16, 15)}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 1.95))
    for ax, (name, values), (l, r) in zip(axes, labels.items(), ((95.5, 754.5), (843.5, 1503.5), (1571.5, 2230.5))):
        ticks = np.flatnonzero(grey[30:640, int(l) - 4] < 120) + 30
        ticks = [g.mean() for g in np.split(ticks, np.flatnonzero(np.diff(ticks) > 2) + 1)]
        ticks = [t for t in ticks if 38 < t < 628]
        assert len(ticks) == len(values), (name, ticks)
        top, bottom, left, right = 37, 628, int(l) + 2, int(r) + 12  # keeps the whole diamond at 10 s
        ax.imshow(im[top:bottom, left:right], extent=(left, right, bottom, top), aspect="auto", interpolation="lanczos")
        ax.set_yticks(ticks, [f"{v:g}" for v in values])
        ax.set_xticks([l + (r - l) * k / 3 for k in range(4)], ["0.01", "0.1", "1", "10"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(title=name, xlabel="time [s]")
    axes[0].set_ylabel("median surface cost [m]")
    style = [("AORRTC*", "C1", "-"), ("AORRTC-rs", "C2", "-"), ("AORRTC-r", "C4", "--"), ("RRT-Connect", "0.25", "--")]
    handles = [Line2D([], [], color=c, ls=s, lw=1.3, label=n) for n, c, s in style]
    handles += [Line2D([], [], color="C3", marker="D", ls="", ms=4, label="AORRTC-i (OMPL)"), Line2D([], [], color="0.6", ls="--", lw=1.3, label="RRT-Connect-i (OMPL)")]
    fig.subplots_adjust(left=0.065, right=1, top=0.9, bottom=0.31, wspace=0.2)
    fig.legend(handles=handles, loc="lower center", ncols=6, frameon=False, columnspacing=1.2, handlelength=1.8)
    save(fig, "convergence")


def ablation():
    f = pd.read_csv(FROZEN / "panda_ablation" / "runs.csv")
    f["cost"] = f.cost.fillna(np.inf)
    m = f.pivot_table(index="problem", columns="variant", values="cost", aggfunc="median")
    change = 100 * (m.div(m["full"], axis=0) - 1)
    rows = [("rejection sampling", "rejection sampling"), ("no shortcutting", "no shortcutting"), ("no cheaper parent", "no cheaper parent"),
            ("official placement", "cheaper parent,\nnot in connect"), ("alpha = 0.25", r"$\alpha = 0.25$"), ("alpha = 4", r"$\alpha = 4$")]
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
    ax.set_xticks([-5, -2, 0, 2, 5, 10, 20, 50, 100], ["−5", "−2", "0", "2", "5", "10", "20", "50", "100"])
    ax.set(xlim=(-8, 190), ylim=(len(rows) - 0.5, -0.5), yticks=range(len(rows)), yticklabels=[r[1] for r in rows],
           xlabel="change of the median final cost vs. full planner [%]")
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.tick_params(axis="y", length=0)
    save(fig, "ablation")


def relaxation():
    names = {"mountain": "Mountain", "serpentine": "Serpentine", "labyrinth": "Labyrinth", "slalom": "Slalom", "table_pick": "Table pick"}
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.6), sharey=True)
    for ax, file, colour, title in ((axes[0], "summary.csv", "#00796b", "vs. strict batches"), (axes[1], "vs_original.csv", "#c44e31", "vs. original schedule")):
        d = branch_csv(file)
        d = d[(d.stage == "reference") & (d.variant == "adaptive")].set_index("map").loc[list(names)]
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
    ablation()
    relaxation()
