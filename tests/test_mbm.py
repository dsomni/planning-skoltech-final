"""MotionBenchMaker Panda tests: geometry, objectives, and planning."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from planbench.core.objective import PathLengthObjective
from planbench.core.planner import Budget
from planbench.core.validate import validate_path

pytestmark = pytest.mark.mbm


def test_mbm_box_task_and_plan() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task
    from planbench.planners import RRTConnect

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")

    task = make_mbm_task("box", 1)
    assert task.dim == 7
    assert task.space.model.dim == 7
    assert len(task.space.model.sphere_radii) > 20
    assert task.space.is_valid(task.start)
    assert task.space.is_valid(task.goal)

    result = RRTConnect(task, seed=0, range=0.5, simplify=True).solve(Budget(max_work=2000))
    assert result.solved
    validation = validate_path(
        task.space, task.objective, result.best_path, start=task.start, goal=task.goal
    )
    assert validation.valid, validation.reason


def test_mbm_forward_kinematics_shape() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task("box", 1)
    centers, radii = task.space.model.spheres(task.start)
    assert centers.shape == (len(radii), 3)
    assert np.all(radii > 0)


def test_mbm_seven_scenes_have_valid_queries() -> None:
    """All seven MotionBenchMaker scenes are usable at the development query."""
    from planbench.envs.mbm import DATA_DIR, PROBLEMS, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    for problem in PROBLEMS:
        task = make_mbm_task(problem, 1)
        assert task.space.is_valid(task.start), problem
        assert task.space.is_valid(task.goal), problem


def test_mbm_development_queries_are_valid_and_not_direct() -> None:
    """Index 2 avoids the direct-path OMPL AORRTC degeneration in table_pick."""
    from planbench.envs.mbm import DATA_DIR, PROBLEMS, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    for problem in PROBLEMS:
        task = make_mbm_task(problem, 2)
        assert task.space.is_valid(task.start), problem
        assert task.space.is_valid(task.goal), problem
        assert not task.space.is_motion_valid(task.start, task.goal), problem


def test_mbm_default_objective_is_original_path_length() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task("box", 1)
    original = PathLengthObjective(task.space)
    assert task.objective.name == "path_length"
    assert task.objective.config() == {"name": "path_length"}
    assert task.objective.edge_cost(task.start, task.goal) == pytest.approx(
        original.edge_cost(task.start, task.goal)
    )
    assert task.objective.edge_cost_bound(task.start, task.goal) == pytest.approx(
        task.space.distance(task.start, task.goal)
    )


def test_mbm_jacobian_matches_finite_differences() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task("box", 1)
    model = task.space.model
    q = task.start
    rng = np.random.default_rng(0)
    delta = rng.normal(size=model.dim) * 0.05
    jacobian = model.jacobian(q, "panda_link8")
    eps = 1e-6
    plus = model.forward_kinematics(q + eps * delta)["panda_link8"]
    minus = model.forward_kinematics(q - eps * delta)["panda_link8"]
    linear = (plus[:3, 3] - minus[:3, 3]) / (2.0 * eps)
    # World-frame angular velocity: R(q+eps) R(q-eps)^T = exp([omega] * 2 eps).
    angular = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (2.0 * eps)
    np.testing.assert_allclose(jacobian[:3] @ delta, linear, atol=1e-7)
    np.testing.assert_allclose(jacobian[3:] @ delta, angular, atol=1e-7)


def test_mbm_weighted_joint_objective_has_original_bound() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task("box", 1, true_cost="joint_weighted", rotation_weight=2.0)
    rng = np.random.default_rng(1)
    for _ in range(20):
        a = task.space.sample(rng)
        b = task.space.sample(rng)
        assert task.objective.edge_cost_bound(a, b) == pytest.approx(task.space.distance(a, b))
        assert task.objective.edge_cost_bound(a, b) <= task.objective.edge_cost(a, b) + 1e-12
        assert task.objective.edge_cost(a, b) >= task.space.distance(a, b) - 1e-12
    assert task.objective.config()["weights"] == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0]


def test_mbm_end_effector_objective_bound_is_admissible() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    task = make_mbm_task(
        "box",
        1,
        true_cost="end_effector",
        estimator="end_effector_endpoint",
        rotation_weight=2.0,
        quadrature_nodes=32,
    )
    rng = np.random.default_rng(2)
    for _ in range(10):
        a = task.space.sample(rng)
        b = task.space.sample(rng)
        cost = task.objective.edge_cost(a, b)
        bound = task.objective.edge_cost_bound(a, b)
        assert bound <= cost + 1e-12
        # The heuristic used by the cost-bounded search is the same metric lower bound.
        assert task.objective.heuristic(a, b) == pytest.approx(bound)


def test_mbm_end_effector_quadrature_converges() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    coarse = make_mbm_task(
        "box", 1, true_cost="end_effector", rotation_weight=1.0, quadrature_nodes=8
    )
    fine = make_mbm_task(
        "box", 1, true_cost="end_effector", rotation_weight=1.0, quadrature_nodes=64
    )
    a, b = coarse.start, coarse.goal
    assert coarse.objective.edge_cost(a, b) == pytest.approx(
        fine.objective.edge_cost(a, b), rel=1e-3
    )


def test_mbm_invalid_estimator_is_rejected() -> None:
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    with pytest.raises(ValueError):
        make_mbm_task("box", 1, true_cost="end_effector", estimator="path_length")
    with pytest.raises(ValueError):
        make_mbm_task("box", 1, true_cost="path_length", estimator="joint_weighted")


def test_mbm_table_pick_endpoints_are_valid() -> None:
    """With swapped cylinder dimensions, every `table_pick` goal was in collision."""
    from planbench.envs.mbm import DATA_DIR, make_mbm_task

    if not (DATA_DIR / "panda_spherized.urdf").exists():
        pytest.skip("run scripts/fetch_mbm.py first")
    for index in (1, 2, 3):
        task = make_mbm_task("table_pick", index)
        assert task.space.is_valid(task.start)
        assert task.space.is_valid(task.goal)
