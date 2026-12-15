"""Cost models for the Panda task.

The default task uses the original joint-space Euclidean path length. The two
experimental families charge extra for end-effector rotation:

* ``joint_weighted`` -- a weighted joint-space norm that charges the wrist
  joints more; the original unweighted joint norm is its admissible estimator;
* ``end_effector`` -- the arc length of the end-effector twist along the joint
  straight edge, with the orientation component multiplied by a rotation weight;
  the endpoint pose chord is its admissible estimator.

The original joint path length is shown in the cost notebook as a reference for
the end-effector objective, but it is not an admissible bound for that metric.
Every experimental objective has an independent, cheaper estimator of the same
true edge cost.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from planbench.core.objective import Objective, PathLengthObjective, WeightedPathLengthObjective
from planbench.core.space import Space, State

# Default wrist weighting for the joint-space experiment. The first four joints
# position the arm; the last three are the wrist that changes the tool orientation.
PANDA_WRIST_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)
DEFAULT_EE_LINK = "panda_link8"


class EndEffectorObjective(Objective):
    """Arc length of the end-effector twist along a joint-space straight edge.

    For ``q(t) = a + t (b - a)`` the end-effector twist is
    ``(J_v(q(t)) d, J_w(q(t)) d)``, where ``J`` is the geometric Jacobian and
    ``d = b - a``. The exact edge cost is

        c(a, b) = integral_0^1 sqrt(||J_v d||^2 + w^2 ||J_w d||^2) dt,

    with ``w = rotation_weight`` in metres per radian. The endpoint bound
    replaces the integral by the chord in the weighted product metric

        c_hat(a, b) = sqrt(||p_b - p_a||^2 + w^2 theta(R_a, R_b)^2),

    where ``theta`` is the geodesic angle on SO(3). Because the integral is the
    length of the same pose path in that product metric, the chord is a
    lower bound. The endpoint bound is also a valid cost-to-go heuristic for
    the augmented search.
    """

    name = "end_effector"

    def __init__(
        self,
        space: Space,
        *,
        link: str = DEFAULT_EE_LINK,
        rotation_weight: float = 1.0,
        quadrature_nodes: int = 16,
    ) -> None:
        self.space = space
        model = getattr(space, "model", None)
        if model is None:
            raise TypeError("end-effector objectives require a Panda space with a model")
        self.model = model
        self.link = str(link)
        self.rotation_weight = float(rotation_weight)
        if not math.isfinite(self.rotation_weight) or self.rotation_weight < 0.0:
            raise ValueError("rotation_weight must be finite and non-negative")
        self.quadrature_nodes = int(quadrature_nodes)
        if self.quadrature_nodes < 1:
            raise ValueError("quadrature_nodes must be positive")
        # Reject a link name up front; a bad name would otherwise only fail
        # after search has started.
        if self.link not in self.model.forward_kinematics(np.zeros(self.space.dim)):
            raise ValueError(f"unknown link {self.link!r}")
        nodes, weights = np.polynomial.legendre.leggauss(self.quadrature_nodes)
        # Map Gauss-Legendre nodes from [-1, 1] to [0, 1].
        self._t = 0.5 * (nodes + 1.0)
        self._w = 0.5 * weights
        self.n_edge_calls = 0
        self.n_bound_calls = 0
        self.n_integral_evals = 0
        # Tree states are repeatedly tested against many candidates in AORRTC
        # filters. Caching their endpoint poses avoids repeating forward
        # kinematics for the same configuration within one run.
        self._pose_cache: dict[bytes, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}

    def reset_counters(self) -> None:
        self.n_edge_calls = 0
        self.n_bound_calls = 0
        self.n_integral_evals = 0
        self._pose_cache.clear()

    def counters(self) -> dict[str, int]:
        return {
            "edge_calls": self.n_edge_calls,
            "bound_calls": self.n_bound_calls,
            "integral_evals": self.n_integral_evals,
        }

    def _pose(self, q: State) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        key = np.asarray(q, dtype=float).tobytes()
        cached = self._pose_cache.get(key)
        if cached is None:
            pose = self.model.forward_kinematics(np.asarray(q, dtype=float))[self.link]
            cached = (pose[:3, 3].copy(), pose[:3, :3].copy())
            self._pose_cache[key] = cached
        return cached

    def _endpoint_bound(self, a: State, b: State) -> float:
        position_a, rotation_a = self._pose(a)
        position_b, rotation_b = self._pose(b)
        # Relative rotation matrix R_a^T R_b; its trace determines the angle.
        relative = rotation_a.T @ rotation_b
        cosine = float(np.clip(0.5 * (float(np.trace(relative)) - 1.0), -1.0, 1.0))
        angle = math.acos(cosine)
        translation = position_b - position_a
        return float(
            math.sqrt(float(np.dot(translation, translation)) + (self.rotation_weight * angle) ** 2)
        )

    def edge_cost(self, a: State, b: State) -> float:
        self.n_edge_calls += 1
        a_array = np.asarray(a, dtype=float)
        b_array = np.asarray(b, dtype=float)
        d = b_array - a_array
        if float(np.linalg.norm(d)) <= 1e-12:
            return 0.0
        integrand = np.empty(self.quadrature_nodes, dtype=float)
        for index, t in enumerate(self._t):
            q = a_array + t * d
            jacobian = self.model.jacobian(q, self.link)
            linear = jacobian[:3] @ d
            angular = jacobian[3:] @ d
            integrand[index] = math.sqrt(
                float(np.dot(linear, linear))
                + (self.rotation_weight * float(np.linalg.norm(angular))) ** 2
            )
        self.n_integral_evals += self.quadrature_nodes
        estimate = float(np.dot(self._w, integrand))
        # The quadrature estimate is a numerical approximation of a quantity
        # that is provably at least the endpoint chord. Guard the stored cost
        # with that chord so the cheap filter can never exceed the true cost.
        return max(estimate, self._endpoint_bound(a_array, b_array))

    def edge_cost_bound(self, a: State, b: State) -> float:
        self.n_bound_calls += 1
        return self._endpoint_bound(a, b)

    def edge_cost_bound_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        self.n_bound_calls += len(states)
        return np.array([self._endpoint_bound(s, q) for s in states], dtype=float)

    def heuristic(self, a: State, b: State) -> float:
        # The endpoint pose chord is the metric cost-to-go lower bound for
        # this objective; heuristic calls are not charged to the c_hat counter.
        return self._endpoint_bound(a, b)

    def heuristic_many(self, states: NDArray[np.float64], q: State) -> NDArray[np.float64]:
        return np.array([self._endpoint_bound(s, q) for s in states], dtype=float)

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "link": self.link,
            "rotation_weight": self.rotation_weight,
            "quadrature_nodes": self.quadrature_nodes,
            "estimator": "endpoint_pose",
        }


def make_mbm_objective(
    space: Space,
    *,
    true_cost: str = "path_length",
    estimator: str | None = None,
    rotation_weight: float = 1.0,
    joint_weights: Any = None,
    quadrature_nodes: int = 16,
    link: str = DEFAULT_EE_LINK,
) -> Objective:
    """Build a Panda objective from named true and estimated cost functions.

    ``true_cost`` is one of:

    * ``path_length`` -- the original unweighted joint-space norm (default);
    * ``joint_weighted`` -- a weighted joint-space norm whose wrist joints use
      ``rotation_weight`` (or an explicit ``joint_weights`` vector);
    * ``end_effector`` -- the integrated end-effector twist length.

    ``estimator`` names the cheap lower-bound function. It defaults to the
    canonical admissible estimator of the chosen true cost:

    * ``path_length`` for the original cost;
    * ``path_length`` for the weighted joint norm (the admissible control);
    * ``end_effector_endpoint`` for the end-effector integral.

    The function deliberately rejects combinations that cannot be proven
    admissible from the configuration alone.
    """
    if true_cost == "path_length":
        resolved_estimator = estimator or "path_length"
        if resolved_estimator != "path_length":
            raise ValueError("the original path-length cost only admits the path-length estimator")
        return PathLengthObjective(space)

    if true_cost == "joint_weighted":
        # Weight the last three (wrist) joints; a caller can override the vector.
        weights = (
            (1.0, 1.0, 1.0, 1.0, rotation_weight, rotation_weight, rotation_weight)
            if joint_weights is None
            else joint_weights
        )
        resolved_estimator = estimator or "path_length"
        if resolved_estimator == "path_length":
            estimator_weights = np.ones(space.dim, dtype=float)
        elif resolved_estimator == "joint_weighted":
            estimator_weights = np.asarray(weights, dtype=float).reshape(-1)
        else:
            raise ValueError("joint_weighted admits estimators 'path_length' and 'joint_weighted'")
        return WeightedPathLengthObjective(
            space,
            weights=weights,
            estimator_weights=estimator_weights,
        )

    if true_cost == "end_effector":
        resolved_estimator = estimator or "end_effector_endpoint"
        if resolved_estimator != "end_effector_endpoint":
            raise ValueError("end_effector admits only the end_effector_endpoint estimator")
        return EndEffectorObjective(
            space,
            link=link,
            rotation_weight=rotation_weight,
            quadrature_nodes=quadrature_nodes,
        )

    raise ValueError(
        f"unknown Panda true cost {true_cost!r}; use path_length, joint_weighted, or end_effector"
    )
