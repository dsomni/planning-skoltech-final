"""Shared legend placement for notebook-friendly figures."""

from __future__ import annotations

from typing import Any


def place_legend_below(
    fig: Any,
    ax: Any,
    *,
    ncol: int = 3,
    fontsize: int = 8,
    bottom: float = 0.15,
) -> None:
    """Move an axes legend below the plotting area in multiple columns.

    Keeping the legend outside the axes avoids covering trajectories and curves.
    The bottom margin is reserved with ``tight_layout`` so the legend remains
    visible both in the notebook and in tightly cropped saved figures.
    """
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    # Remove any earlier axes-level or figure-level legend before rebuilding it
    # from the current handles, which may include overlays added after plotting.
    for legend in list(fig.legends):
        legend.remove()
    existing = ax.get_legend()
    if existing is not None:
        existing.remove()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=min(ncol, len(labels)),
        fontsize=fontsize,
        frameon=False,
    )
    fig.tight_layout(rect=(0.0, bottom, 1.0, 1.0))
