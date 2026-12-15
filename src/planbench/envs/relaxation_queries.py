"""Reproduce the fixed benchmark tasks from the team's cost notebooks 01–03."""

from __future__ import annotations

from copy import deepcopy
from functools import cache

from planbench.core.task import Task
from planbench.envs.moonwalker import (
    DEFAULT_MOONWALKER_MAP_DIR,
    load_moonwalker_map,
    make_moonwalker_task_from_map,
)
from planbench.envs.se2_piano import (
    DEFAULT_PIANO_MAP_DIR,
    load_se2_map,
    make_se2_task_from_map,
)

# Keep these indices stable across work budgets, deadlines and planner seeds.
QUERY_NAMES = {
    "moonwalker": ("mountain", "serpentine", "labyrinth"),
    "se2": ("slalom",),
    "panda": ("table_pick",),
}


@cache
def _template(environment: str, index: int) -> Task:
    name = QUERY_NAMES[environment][index]
    if environment == "moonwalker":
        config = load_moonwalker_map(DEFAULT_MOONWALKER_MAP_DIR / name)
        return make_moonwalker_task_from_map(config, objective="terrain", quadrature_nodes=64)
    if environment == "se2":
        # The unit-weight estimator lower-bounds the rotation-weighted cost.
        return make_se2_task_from_map(
            load_se2_map(DEFAULT_PIANO_MAP_DIR / name),
            rotation_weight=6.0,
            estimator_rotation_weight=1.0,
        )

    from planbench.envs.mbm import make_mbm_task

    # Query 0 in this study corresponds to MotionBenchMaker request 2.
    return make_mbm_task(
        name,
        2,
        true_cost="end_effector",
        estimator="end_effector_endpoint",
        rotation_weight=2.0,
        quadrature_nodes=16,
    )


def make_query(environment: str, split: str, index: int) -> Task:
    """Return one isolated test task, preserving the team's original task config."""
    if environment not in QUERY_NAMES:
        raise ValueError(f"Unknown environment {environment!r}")
    if split != "test":
        raise ValueError("The fixed cost notebooks define only the test query set")
    if type(index) is not int or not 0 <= index < len(QUERY_NAMES[environment]):
        raise ValueError(f"Invalid query index {index!r} for {environment}")
    # Reuse parsed maps and URDFs but isolate endpoints and accounting counters.
    return deepcopy(_template(environment, index))
