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

## 2026-12-14 — Named AORRTC variants for the terrain gap

The moonwalker experiment names the four conditions explicitly:
`AORRTC-i` is stock OMPL AORRTC (path length, no source changes), `AORRTC-r`
is the published pseudocode (`c_hat` stored), `AORRTC-rs` uses the exact cost
through the estimator interface, and `AORRTC*` is the terrain patch (exact
stored cost, cheap admissible filter). The reference set also compares stock
OMPL `RRT-Connect-i` with the Python `RRT-Connect` that accounts with the true
terrain cost. `AORRTC-i` and `RRT-Connect-i` can expose only a final path
through the Python binding; the experiment uses a shared small obstacle and a
fine OMPL state-validity-check resolution so stock OMPL paths do not graze the
circular boundary.

The experiment uses a 10 s budget and reports actual cheap-bound calls and
actual true/integral calls in two windows: the whole run and cumulative work at
the final best solution event. Each `SolutionEvent` snapshots the objective
counters for the second window. Best-cost curves follow PDT's censoring
convention: unsolved trials remain in the all-trial median as infinite cost, so
the curves are non-increasing and only become finite once at least half the
trials have solved. A second cost-vs-time plot rescores every stored event path
by configuration-space path length and plots the running minimum; this is the
best planar path found, not the planar length of the terrain incumbent.


## 2026-12-14 — Editable Moonwalker maps

Moonwalker maps are now represented as a sum of rotated, anisotropic Gaussian
hills plus circular obstacles, with map bounds and start/goal as part of the
configuration. `Hill(center, height, width_x, width_y, rotation)` is the
primitive; `MoonwalkerMap` serializes to `data/moonwalker/<name>/map.json` and loads
back into a planner task. A saved map directory also contains its `2d.png` and
`3d.html` previews. The original single-hill constructor remains as a legacy
path and keeps its run-config format. The construction notebook shows the 2-D
height heatmap (no contour lines), a Plotly 3-D surface, JSON round-trip, and
task creation for planner experiments.


## 2026-12-14 — Two saved Moonwalker maps and experiment helpers

Notebook 01 now loads both maps from `data/moonwalker/` and runs the same six
setups through a single result-object API: one helper runs and derives the
statistics, one visualises and saves, and the experiment-level wrapper calls
both. Accounting bars are limited to `AORRTC-rs` and `AORRTC*` with the actual
mean on each bar. Path/3-D visualisations reuse the map-construction plotting
functions with an optional path argument. The `2-2-merged` map exposes OMPL
2.0.3's zero-length AORRTC degeneration on an obstacle-free direct line; those
runs are reported as invalid rather than hidden.


## 2026-12-14 — Densified 3-D path rendering

Sparse planner paths are sequences of planar waypoints. The 3-D renderer now
resamples each planar segment at the space's motion resolution and projects the
dense samples onto `H(x, y)` before drawing the Plotly path, so the path follows
the terrain instead of cutting chords above hills. A standalone
`002_moonwalker_3d_path_test.ipynb` checks this against a stored AORRTC-i path
on `labyrinth` (falling back to a synthetic path when no stored run exists)
without rerunning the planning experiments.


## 2026-12-14 — AORRTC parameter dataclass and environment-owned path visuals

AORRTC search parameters now live in the frozen `AORRTCParams` dataclass.
`AORRTC` accepts either that object or the original keyword overrides; the
named variants still force their defining `cost_mode`/`estimate_mode`. The
notebook setup objects use the dataclass directly, while `RunStore` receives
plain parameter dictionaries.

Path rendering is part of the task/environment interface: `Task.plot_path`,
`Task.animate_path`, and `Task.plot_path_3d` provide generic 2-D defaults,
and Moonwalker overrides them through `MoonwalkerTask` with its heatmap,
animation, and 3-D surface. This removes environment-specific plotting
callbacks from the experiment notebook. The Moonwalker notebook's former monolithic
visualisation helper is split into `plot_cost_time_results`,
`plot_path_results`, and `plot_cost_accounting_results`; the last receives
an explicit list of setup labels for its bars. Setup artifact slugs are
derived from labels by lowercasing and mapping `*` to `_star`.


## 2026-12-14 — Reusable experiment runner and result helpers

The Moonwalker notebook's generic pieces now live in the package.
`planbench.eval.experiment` provides `Setup`, `Experiment`, and
`run_experiment`; the runner accepts any `Task`, runs each labeled setup
through the shared `RunStore`, and derives generic `objective_cost` and
`space_length` columns. Label-level grouping keeps multiple configurations of
the same planner class distinct. `planbench.viz.report` provides
`plot_cost_time_results`, `plot_path_results`, and
`plot_cost_accounting_results`, plus `slugify`. The helpers accept the result
object and a `RunStore`; path rendering still comes from the task interface.
The Moonwalker notebook is now only the task wrapper plus its setup and label
choices.
