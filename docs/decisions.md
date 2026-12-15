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


## 2026-12-14 — Three environments and cost-focused notebooks

PointMaze was removed with its Gymnasium renderer, optional `gym` extra, tests,
and notebook. The remaining environments are Moonwalker, editable SE(2) piano
maps, and the MotionBenchMaker Panda backend. The old smoke-test notebooks
(`02_se2_piano`, `03_point_maze`, `04_mbm_panda`) were replaced by the cost
notebooks `02_piano_cost` and `03_panda_cost`, plus the map-construction
notebook `002_piano_construct`. Map-bundle path handling is shared through
`planbench.envs.map_io`; `data/piano/` is tracked like `data/moonwalker/`.


## 2026-12-14 — Panda baseline and rotation-aware objectives

The MotionBenchMaker cylinder convention is `[length, radius]`, matching the
published Panda baseline; all seven scenes are valid at query index 1. The
default `make_mbm_task` remains the original unweighted joint-space path length.
Experimental objectives are selected with `true_cost` and `estimator`:
`joint_weighted` weights the three wrist joints more and uses the original
path length as its admissible estimator; `end_effector` integrates the
end-effector twist along the joint straight edge and uses the endpoint pose
chord as its admissible estimator.

AORRTC's cost-coordinate heuristics now call `Objective.heuristic` instead of
raw configuration distance. The default objective's heuristic equals that
distance, so existing runs are unchanged; weighted and end-effector objectives
provide the matching admissible cost-to-go bound.


## 2026-12-14 — Piano maps with narrow, alternating passages

The piano maps are now built from full-span horizontal and vertical walls with
narrow gaps (0.85-1.0 m). Since the gaps are narrower than the rectangle's
1.2 m long side, the rectangle must align and rotate at each passage: two
rotations in `easy`, three in `medium`, and four in `hard`. The objective
charges rotation weight 2 while the cheap estimator remains the unit-weight
metric, so the extra rotation cost is visible without making the estimator
inadmissible.


## 2026-12-14 — OMPL approximate prefixes are not solutions

OMPL's `RRTConnect` can return `APPROXIMATE_SOLUTION` on timeout as the
start-tree prefix to the state closest to the goal. That prefix does not reach
the query. The OMPL adapter now emits a path only when its first and last states
match the task start and goal; otherwise it reports a timeout. This keeps
stock-OMPL reference runs from being counted as solved-but-invalid on the
narrow piano maps.


## 2026-12-14 — Panda development query index

The seven-scene cost notebook uses query index 2 in every MotionBenchMaker
environment. Index 1 in `table_pick` has a collision-free direct joint-space
path and triggers OMPL AORRTC's zero-length simplification degeneration;
`table_under_pick` index 1 also made the stock OMPL reference overrun its time
limit. At index 2 all seven starts/goals are valid and each direct joint-space
path is blocked by an obstacle.


## 2026-12-14 — Shortcutting must preserve the endpoint

When the planning budget expired during greedy vertex reduction, the simplifier
could return the prefix it had reduced so far and drop the goal. This surfaced
as a rare solved-but-invalid AORRTC path on the hard piano map. Phase 1 now
appends the untouched suffix whenever the budget is exhausted, and a regression
test checks that the first and last path states are preserved.


## 2026-12-14 — Two piano maps with competing door and bypass routes

The single-route `easy`/`medium`/`hard` piano maps could not separate the
unit-weight objective from the rotation-weighted objective: every path had to
use the same sequence of narrow passages. They were replaced by two maps:

* `gate` — one partial wall with a narrow central door and a longer bypass
  around either wall end;
* `slalom` — two offset partial walls with narrow doors and an open bypass.

The door is narrower than the rectangle's long side, so the short route
requires rotation, while the bypass can stay horizontal. The piano cost
notebook now uses `rotation_weight=6`, making the unit-weight optimum prefer
the door and the true weighted optimum prefer the bypass. The old piano maps and
result directories were removed.


## 2026-12-15 — Single piano map and piano-only OMPL resolution

The piano experiment now keeps only the `slalom` map: it has the larger
separation between the unit-optimal door route and the rotation-weighted bypass.
The `gate` map, its frozen result directory, and the corresponding notebook
sections were removed.

`AORRTC-r` is left unchanged. Its stored cost is `c_hat` but complete paths are
still scored with the true objective, so it is the published accounting variant
rather than a clean unit-metric baseline; the notebook notes no longer claim it
should remain on the door route.

The stock OMPL `AORRTC-i` reference is passed `validity_resolution=1e-3` only in
the piano notebook. At the adapter default `1e-4`, the Python collision checker
consumes the 10 s budget before OMPL can sample the narrow door, so the
path-length reference returned the bypass. The piano notebook was rerun at the
full 10 s protocol with the single retained map.


## 2026-12-15 — Single Panda end-effector task

The Panda experiment now runs only `table_pick` at query index 2 with the
`end_effector` objective. This is the task among the seven that shows the
path-length versus end-effector separation: the stock path-length reference
takes the shorter joint path but pays a higher integrated end-effector cost,
while the end-effector-aware variant trades joint distance for lower twist cost.

The other six scenes and the `joint_weighted` setting were removed from the
notebook, and the cost-setting name was removed from the result names: results
now live under `results/frozen/panda_cost_table_pick/`, with the edge-cost
diagnostic at `panda_cost_table_pick_cost_functions.png`. The old Panda result
directories, cached runs, and setting-specific artifacts were removed, and the
single-task notebook was rerun at the full 10 s protocol.


## 2026-12-15 — Panda 12 s budget, AORRTC-only comparison, and single-event stars

The Panda `table_pick` end-effector experiment now runs for 12 s and includes
only the four AORRTC variants. Both RRT-Connect-i and RRT-Connect were removed
from this notebook; they remain available in the other experiments.

`AORRTC-i` is a final-only OMPL reference, and OMPL's internal simplification
can overrun the wall-clock budget on Panda. To keep the reference visible, the
cost-time helper now paints a single-event star at the budget line with the
reference's median final value when its recorded event falls outside the plot
horizon. The Panda notebook was rerun at 12 s with the four AORRTC setups.


## 2026-12-15 — Map legend and construction-notebook cleanup

The Moonwalker 2-D map legend now includes the gray obstacle circle. The
generic 2-D path rendering reserves less bottom margin for its legend, which
closes the vertical gap in the piano path figures. The Moonwalker construction
notebook now generates, previews, and saves the three maps sequentially in one
pass, matching the piano construction flow. Only plotting artifacts and the
construction notebook were refreshed; the cost experiments were not rerun.


## 2026-12-15 — Panda table-pick path videos from stored runs

The provided MuJoCo path-video implementation was adapted into
`planbench.viz.panda_video` and restricted to the Panda `table_pick` task. The
notebook now calls `plot_panda_path_results` inside its experiment wrapper. The
helper selects the best stored run per setup and renders its saved solution
events, so it never replays a planner. It writes
`results/frozen/panda_cost_table_pick/paths/<setup>.mp4`.

The adaptation also handles repository-specific details: the Panda visual
meshes are resolved from the packaged Franka mesh bundle, the renderer imports
MuJoCo lazily, the text renderer falls back to available system fonts, and the
video writer selects an H.264 encoder that the installed ffmpeg actually
provides. The Panda runs were reused from the RunStore; no experiment was rerun.


## 2026-12-15 — Remove RRT-Connect-i from the notebook experiments

`RRT-Connect-i` was removed from the Moonwalker and piano notebook setups (the
Panda notebook already ran only the four AORRTC variants). Its frozen quality
rows, curves, path artifacts, and cached runs were removed as well. The
notebooks were regenerated from cached runs, so the remaining planner results
were not re-executed. `RRT-Connect-i` remains available in the OMPL adapter and
its API tests, but it is no longer part of any notebook experiment.


## 2026-12-15 — Mountain map blocks the direct diagonal

The `mountain` map in the Moonwalker construction notebook now includes the
small central obstacle `(5.0, 5.0, 0.2)`. The previous two-hill map left the
start-goal diagonal collision-free, which triggered OMPL AORRTC's
zero-length-path degeneration and removed `AORRTC-i` from the mountain results.
The construction notebook was rebuilt to save the updated map; the Moonwalker
cost experiment was left un-rerun.

## 2026-12-15 — Merge the AORRTC study into the shared layout

Merged `dev` into `main` and moved the other member's AORRTC study to the
shared AGENTS.md layout without dropping its content: notebooks are
`notebooks/04_aorrtc_understanding.ipynb`,
`notebooks/05_panda_ablation.ipynb` and
`notebooks/06_moonwalker_comparison.ipynb`; frozen outputs are under
`results/frozen/panda_ablation/`, `results/frozen/moonwalker_comparison/` and
`results/frozen/aorrtc_understanding/`; support code is under
`src/planbench/viz/aorrtc_ablation/`.

The study-local reference implementation remains for the step-by-step
Notebook 04 only. The Panda ablation and moonwalker comparison use the shared
`planbench.planners.AORRTC` instead of a duplicate planner: `AORRTCParams` now
has `sampler` (`"rejection"`/`"direct"`), `resample` and `resample_in_connect`;
their defaults reproduce the previous shared planner exactly. The maze task and
the old ad-hoc moonwalker/piano map constructions were removed, and the study
animations now use the saved `mountain` and `slalom` maps from the latest
`data/` definitions. The generated study cache is git-ignored; the member's
final report is left for that member to write.

## 2026-12-15 — Cost-bound relaxation on the shared AORRTCStar

Notebook 07 replaces the earlier four-environment pilot on Duvan. It uses
the maps and objective parameters in notebooks 01–03, including the corrected
Panda cylinders. Earlier results and the PointMaze study remain at `1f63d6a`.
The original label denotes the uncapped strict schedule on this branch.
All arms use this revision's validation and deadline guards. AORRTC now
checks each candidate improvement before recording it. Validation counts
toward time. A late or incomplete shortcut cannot replace a complete solution.

A bounded batch restarts after at most 128 extension attempts, including
CONNECT, and ends early after improvement. A strict batched control isolates
relaxation from this cap. Fixed bounds allow 5%, 10% or 20% slack. After
two stalled batches the pulse policy permits 10% slack for one batch.
Adaptive slack is 0.20 × min(stalls / 5, 1) × (1 − spent fraction).
All retain only strictly lower costs. The stopping bound uses the objective
heuristic because Panda joint distance need not bound end-effector cost.
A sampling loop with no extension progress can end a run early. No asymptotic
guarantee is claimed for finite batches.

The [experiment guide](../experiments/README.md) separates deadline outcomes,
deterministic work replays and post-hoc geometry checks. A failed geometry
check stays visible without substituting a previous path. The Python-only
comparison excludes OMPL. The optional OMPL smoke test uses 30 unsimplified
first paths per implementation to avoid comparing one simplified path to a
single raw one. It retains the 20% tolerance and does not establish full
fixed-work parity.
