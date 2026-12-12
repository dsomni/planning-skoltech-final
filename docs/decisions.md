# Decisions

Short architecture decision records. Append-only; date each entry.

## 2026-12-12 — Scope through Phase 3

Implement repo tooling, core interfaces, four environments, Python RRT-Connect
and AORRTC (plus terrain objective), and four executed notebooks. RRT*-Connect,
bound relaxation, distance-weight, and clearance studies are deferred to Phase 4
but their seams are present (`BoundPolicy`, `NeighborMetric`, `Objective`).

**Four tasks** are interpreted as the four environments: `moonwalker-2d`,
`se2_piano`, `maze_point`, and the MotionBenchMaker Panda smoke test.

## 2026-12-12 — Comparison policy

Main comparisons use the Python implementations only. OMPL is an optional oracle
for the path-length objective and is never mixed into reported timing plots.
Parity is checked at fixed work budgets, not wall-clock.

## 2026-12-12 — MBM backend

The MotionBenchMaker smoke test uses a pure-Python backend: a serial-chain URDF
parser, forward kinematics, and analytic sphere-vs-primitive collision against
the scene's boxes/cylinders/spheres. VAMP (needs CMake/Eigen) and PyBullet (no
cp313 wheel) are not used. This keeps the 7-DoF integration inside the same
`Space` interface as the 2-D tasks.

## 2026-12-12 — AORRTC port

We port Algorithm 1 together with the OMPL implementation details that matter
for parity: balanced bidirectional swap, sampled cost budget, resampling of
cheaper parents, informed rejection sampling, randomized shortcutting, and the
exact-cost patch from the terrain-cost proposal (`G = G(parent) + c`, not
`c_hat`; acceptance `G < B`). The stock `NeighborMetric` is p=2, alpha=1.

## 2026-12-12 — Explicit vanilla and patched AORRTC

`AORRTCVanilla` reproduces Algorithm 1's line 29 (`G = G(parent) + c_hat`);
`AORRTCTerrain` implements the terrain proposal's patch (`G = G(parent) + c`,
acceptance on exact cost, bound only as a filter). `AORRTC` keeps the exact
behaviour as its default so existing experiments remain comparable; the explicit
classes make the experimental condition visible in run records.

Every objective now counts exact-cost and bound evaluations. `RunStats` exposes
`edge_cost_calls`, `edge_bound_calls`, and `integral_evals`; the moonwalker
notebook reports them side by side for vanilla and patched AORRTC.

## 2026-12-12 — Duvan branch, cost-bound experiment

All seven settings share the unbounded initial search and the exact objective.
The unbatched strict reference keeps the original bound schedule. This revision
validates each candidate improvement before emission and rejects late events
in all AORRTC arms. This prevents a truncated simplification prefix from winning.
Earlier wall-clock results from other revisions are outside this comparison.

A 128-attempt refinement batch includes CONNECT work. An improvement ends
the batch early and tightens the next bound. A strict batched control shares
tree restarts with each relaxed policy. After two non-improving batches the
stagnation policy permits 10% slack for one batch, then returns to strict.
Adaptive slack is 0.20 × min(stalled / 5, 1) × (1 − spent fraction).
The search allowance changes, but only a validated strict improvement can
replace the incumbent. A direct-distance lower bound or a sample loop with
no extension progress terminates work-only runs that could otherwise spin.
Finite restarts and these stopping rules have no new optimality proof.

The proposal's bookshelf_small and table_pick goals fail the local collision
model. We retained its geometry and used held-out box and cage requests.
The independent geometric sensitivity check re-evaluates final paths after
the experiment and leaves every original event and solve denominator intact.
