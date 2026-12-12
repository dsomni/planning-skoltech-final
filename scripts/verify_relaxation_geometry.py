"""Post-hoc sensitivity of held-out paths to geometric resolution."""

from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from numpy.polynomial.legendre import leggauss

from planbench.envs.relaxation_queries import make_query
from planbench.eval.store import RunStore

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/relaxation"
NODES, WEIGHTS = leggauss(32)


@lru_cache(maxsize=12)
def _space(environment, query):
    return make_query(environment, "test", query).space


def terrain_length(space, path: np.ndarray, step: float) -> float:
    """Integrate the lifted segments on short panels to resolve the narrow hill."""
    total = 0.0
    for a, b in itertools.pairwise(path):
        delta = b - a
        panels = max(1, int(np.ceil(np.linalg.norm(delta) / step)))
        # A long edge can miss a steep slope with a single integration panel.
        t = (np.arange(panels)[:, None] + (1 + NODES) * 0.5) / panels
        gx, gy = space.gradient(a[0] + delta[0] * t, a[1] + delta[1] * t)
        speed = np.sqrt(delta @ delta + (gx * delta[0] + gy * delta[1]) ** 2)
        total += float((speed @ WEIGHTS).sum()) / (2 * panels)
    return total


def _piano_check(space, path):
    # Verify the full rotating footprint, including 7 extra poses per
    # nominal interpolation interval. Translation and angles follow SE(2).
    samples = []
    for a, b in itertools.pairwise(path):
        steps = max(1, int(np.ceil(space.distance(a, b) / space.motion_resolution)))
        delta = b - a
        delta[2] = (delta[2] + np.pi) % (2 * np.pi) - np.pi
        samples.append(a + np.arange(8 * steps)[:, None] / (8 * steps) * delta)
    poses = np.vstack([*samples, path[-1:]])
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    x, y = np.array(space._base.exterior.coords).T
    corners = np.stack(
        [
            poses[:, 0, None] + np.outer(c, x) - np.outer(s, y),
            poses[:, 1, None] + np.outer(s, x) + np.outer(c, y),
        ],
        axis=2,
    )
    rectangles = shapely.polygons(corners)
    return bool(
        shapely.contains(space.outer, rectangles).all()
        and all(not shapely.intersects(obstacle, rectangles).any() for obstacle in space.obstacles)
    )


def _verify(item):
    environment, query, rid, cost = item
    path = RunStore(ROOT / "results").path(rid)
    if path is None:
        raise ValueError(f"No path stored for solved run {rid}")
    space = _space(environment, query)
    refined = cost
    discrepancy = 0.0
    if environment == "moonwalker":
        # The existing analytic line-circle test already covers every point.
        valid = all(space.is_motion_valid(a, b) for a, b in itertools.pairwise(path))
        refined = terrain_length(space, path, 0.125)
        discrepancy = abs(refined - terrain_length(space, path, 0.25))
    elif environment == "se2":
        valid = _piano_check(space, path)
    elif environment == "maze":
        # Exact centreline distance to each rectangular wall in the U-maze.
        line = shapely.LineString(path)
        valid = all(line.distance(shapely.box(*wall)) >= space.radius for wall in space.walls)
    else:
        # Add each midpoint between the Panda poses already checked online.
        valid = True
        for a, b in itertools.pairwise(path):
            count = max(1, int(np.ceil(space.distance(a, b) / space.motion_resolution)))
            if any(
                not space.is_valid(space.interpolate(a, b, (i + 0.5) / count)) for i in range(count)
            ):
                valid = False
                break
    return dict(run_id=rid, refined_valid=valid, refined_cost=refined, panel_difference=discrepancy)


def recheck(frame: pd.DataFrame, directory: Path) -> None:
    """Recheck the last accepted paths without changing search or selecting earlier paths."""
    inputs = frame.loc[frame.solved, ["environment", "query", "run_id", "final_cost"]]
    with ProcessPoolExecutor(max_workers=6) as pool:
        checks = pd.DataFrame(
            pool.map(_verify, inputs.itertuples(index=False, name=None), chunksize=4)
        )
    data = frame[
        ["environment", "variant", "query", "seed", "run_id", "solved", "final_cost"]
    ].merge(checks, on="run_id", how="left", validate="1:1")
    data["passed"] = data.solved & data.refined_valid.eq(True)
    data["rescored"] = data.refined_cost.where(data.passed)
    keys = ["environment", "query", "seed"]
    for policy, reference, saving in (
        ("strict", "reference", "saving_pct"),
        ("original", "original_cost", "vs_original_pct"),
    ):
        control = data.loc[data.variant == policy, [*keys, "rescored"]]
        data = data.merge(
            control.rename(columns={"rescored": reference}), on=keys, validate="m:1", how="left"
        )
        # A failed check on either side leaves the pair unscored.
        data[saving] = 100 * (1 - data.rescored / data[reference])
    data.to_csv(directory / "geometry_checks.csv", index=False)
    summary = data.groupby(["environment", "variant"]).agg(
        attempted=("run_id", "size"),
        solved=("solved", "sum"),
        passed=("passed", "sum"),
        rescored_median=("rescored", "median"),
        pairs=("saving_pct", "count"),
        paired_saving_pct=("saving_pct", "median"),
        original_pairs=("vs_original_pct", "count"),
        vs_original_pct=("vs_original_pct", "median"),
        max_panel_difference=("panel_difference", "max"),
    )
    summary.to_csv(directory / "geometry_summary.csv")
    print(summary.to_string())


def main() -> None:
    """Keep the one-second results and the exploratory work follow-up separate."""
    runs = pd.read_csv(OUT / "runs.csv", dtype={"run_id": str})
    frame = runs[(runs["mode"] == "time") & (runs.budget == 1) & (runs.split == "test")]
    if len(frame) != 1680:
        raise ValueError("Full one-second experiment required")
    recheck(frame, OUT)
    followup = OUT / "panda_work"
    if (followup / "runs.csv").exists():
        work = pd.read_csv(followup / "runs.csv", dtype={"run_id": str})
        if len(work) != 180 or set(work.stage) != {"panda_work"}:
            raise ValueError("Incomplete Panda work follow-up")
        recheck(work, followup)


if __name__ == "__main__":
    main()
