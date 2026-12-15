"""Recheck the frozen 10 s and 12 s final paths, without rerunning planners.

The 2-D tasks use the repository's map files. Panda needs the same pinned
MotionBenchMaker data as notebook 03. The original costs and outcomes are
retained alongside the stricter checks. Sampled checks do not certify every
instant of a continuous motion or account for Panda self-collision.
"""

from __future__ import annotations

import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from numpy.polynomial.legendre import leggauss

from planbench.core.validate import validate_path
from planbench.envs.mbm import EndEffectorObjective
from planbench.envs.relaxation_queries import QUERY_NAMES, make_query

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/07_bound_relaxation"
NODES, WEIGHTS = leggauss(32)


@cache
def _task(environment, query):
    return make_query(environment, "test", query)


def terrain_length(space, path: np.ndarray, step: float) -> float:
    """Integrate the lifted segments on short panels to resolve steep hill slopes."""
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
    # Seven extra poses per nominal interval. Rotate the full rectangle along
    # the shortest angular arc, including edges that cross the ±pi seam.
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


def _panda_check(space, path):
    # The independent validator already checked the nominal grid. Add three
    # interleaved poses per interval, keeping the very same sphere model.
    for a, b in itertools.pairwise(path):
        intervals = max(1, int(np.ceil(space.distance(a, b) / space.motion_resolution)))
        for i in range(1, 4 * intervals):
            if i % 4 and not space.is_valid(space.interpolate(a, b, i / (4 * intervals))):
                return False
    return True


def _verify(item):
    rid, environment, query, cost, states = item
    task = _task(environment, query)
    space = task.space
    path = np.asarray(states, dtype=float)
    # First reproduce the online score. A missing, corrupted or mismatched
    # trajectory is a data error, distinct from a new fine-grid collision.
    check = validate_path(space, task.objective, path, start=task.start, goal=task.goal)
    if not check.valid or not np.isclose(check.cost, cost, rtol=1e-10, atol=1e-10):
        raise ValueError(f"Original path or cost could not be reproduced for {rid}: {check.reason}")

    refined = check.cost
    discrepancy = np.nan
    if environment == "moonwalker":
        # A circle touches the path iff the exact centre-to-polyline distance
        # is at most its radius. Cross-check the analytic planner test in GEOS.
        line = shapely.LineString(path)
        valid = all(line.distance(shapely.Point(x, y)) > r for x, y, r in space.obstacles)
        refined = terrain_length(space, path, 0.125)
        discrepancy = abs(refined - terrain_length(space, path, 0.25))
    elif environment == "se2":
        valid = _piano_check(space, path)
    else:
        valid = _panda_check(space, path)
        # Double the quadrature order along each joint-space edge, keeping
        # the same link and orientation weight as the benchmark objective.
        ee = task.objective
        refined = EndEffectorObjective(
            space, link=ee.link, rotation_weight=ee.rotation_weight, quadrature_nodes=32
        ).path_cost(path)
    if not np.isfinite(refined):
        raise ValueError(f"Nonfinite refined cost for {rid}")
    return dict(
        run_id=rid,
        refined_valid=valid,
        refined_cost=refined,
        abs_cost_change=abs(refined - check.cost),
        panel_difference=discrepancy,
    )


def recheck(frame: pd.DataFrame, directory: Path) -> None:
    """Audit the final reported paths. No substitutions for failures are allowed."""
    trajectories = json.loads((directory / "trajectories.json").read_text())
    paths = {row["run_id"]: row["path"] for row in trajectories}
    solved = frame.loc[frame.solved, ["run_id", "environment", "query", "final_cost"]]
    if len(paths) != len(trajectories) or set(paths) != set(solved.run_id):
        raise ValueError("Frozen trajectories do not match the solved reference runs")
    inputs = [(*row, paths[row[0]]) for row in solved.itertuples(index=False, name=None)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        checks = pd.DataFrame(pool.map(_verify, inputs, chunksize=4))

    keys = ["environment", "map", "query", "budget", "seed"]
    data = frame[[*keys, "variant", "run_id", "solved", "final_cost"]].merge(
        checks, on="run_id", how="left", validate="1:1"
    )
    data["passed"] = data.solved & data.refined_valid.eq(True)
    data["rescored"] = data.refined_cost.where(data.passed)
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
    summary = data.groupby(["environment", "map", "query", "budget", "variant"]).agg(
        attempted=("run_id", "size"),
        solved=("solved", "sum"),
        passed=("passed", "sum"),
        rescored_median=("rescored", "median"),
        pairs=("saving_pct", "count"),
        paired_saving_pct=("saving_pct", "median"),
        original_pairs=("vs_original_pct", "count"),
        vs_original_pct=("vs_original_pct", "median"),
        max_panel_difference=("panel_difference", "max"),
        max_abs_cost_change=("abs_cost_change", "max"),
    )
    summary.to_csv(directory / "geometry_summary.csv")
    print(summary.to_string())


def main() -> None:
    """Require the complete five-query reference grid before writing new evidence."""
    runs = pd.read_csv(OUT / "runs.csv", dtype={"run_id": str})
    frame = runs[runs.stage == "reference"]
    variants = ("original", "strict", "fixed05", "fixed10", "fixed20", "stagnation", "adaptive")
    expected = {
        (env, name, query, 12.0 if env == "panda" else 10.0, variant, seed)
        for env, names in QUERY_NAMES.items()
        for query, name in enumerate(names)
        for variant in variants
        for seed in range(100, 120)
    }
    columns = ["environment", "map", "query", "budget", "variant", "seed"]
    if (
        len(frame) != len(expected)
        or set(frame[columns].itertuples(index=False, name=None)) != expected
        or set(frame["mode"]) != {"time"}
        or set(frame.split) != {"test"}
        or frame.run_id.duplicated().any()
    ):
        raise ValueError("Expected complete paired reference runs at 10 s and 12 s")
    recheck(frame, OUT)


if __name__ == "__main__":
    main()
