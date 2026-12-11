"""Small statistical helpers for reporting.

We report medians with bootstrap intervals and solve rates with
Clopper-Pearson intervals, matching the paper's use of nonparametric intervals
and exact binomial intervals.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import beta


def clopper_pearson(successes: int, trials: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial confidence interval for a solve rate."""
    if trials <= 0:
        return (np.nan, np.nan)
    low = 0.0 if successes <= 0 else float(beta.ppf(alpha / 2, successes, trials - successes + 1))
    high = (
        1.0
        if successes >= trials
        else float(beta.ppf(1 - alpha / 2, successes + 1, trials - successes))
    )
    return low, high


def bootstrap_ci(
    values: list[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.median,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a statistic of i.i.d. values."""
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) == 0:
        return (np.nan, np.nan)
    generator = rng or np.random.default_rng(0)
    samples = generator.choice(data, size=(n_boot, len(data)), replace=True)
    stats = np.apply_along_axis(statistic, 1, samples)
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def median_iqr(values: list[float] | np.ndarray) -> tuple[float, float, float]:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) == 0:
        return (np.nan, np.nan, np.nan)
    return float(np.median(data)), float(np.quantile(data, 0.25)), float(np.quantile(data, 0.75))


def solve_rate(frame, *, group: str = "planner") -> list[dict[str, float]]:
    """Solve rates with Clopper-Pearson intervals per group."""
    rows = []
    for name, subset in frame.groupby(group, sort=False):
        successes = int(subset["solved"].sum())
        trials = len(subset)
        low, high = clopper_pearson(successes, trials)
        rows.append(
            {
                "group": name,
                "successes": successes,
                "trials": trials,
                "rate": successes / trials if trials else np.nan,
                "low": low,
                "high": high,
            }
        )
    return rows
