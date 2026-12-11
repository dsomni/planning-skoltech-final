"""Nearest-neighbour metric for the cost-augmented space.

Stock AORRTC ranks neighbours with ``wx * ||x - x_v||^2 + wc * |c - c_v|^2``.
The proposal generalises this to

    D_{p, alpha}((q, g), (q', g')) = (d_Q(q, q')^p + alpha^p |g - g'|^p)^(1/p).

For p = 2 and alpha = 1 this is monotonically equivalent to the stock squared
form used by OMPL, so the default reproduces the baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class NeighborMetric:
    """Ranking metric in the (configuration, cost-to-come) space."""

    p: float = 2.0
    alpha: float = 1.0

    def __call__(self, d: NDArray[np.float64], dc: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.p == 1.0:
            return d + self.alpha * np.abs(dc)
        if self.p == 2.0:
            return np.sqrt(d * d + (self.alpha * dc) ** 2)
        # General L_p combination; p >= 1 keeps the ranking well defined.
        return (d**self.p + (self.alpha * np.abs(dc)) ** self.p) ** (1.0 / self.p)

    def config(self) -> dict[str, float]:
        return {"p": float(self.p), "alpha": float(self.alpha)}
