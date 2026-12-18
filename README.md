# planbench: AORRTC baselines and variants

Course project for **Planning Algorithms (Skoltech, Fall 2026)**.

We reproduce the AORRTC baseline, port it to Python, and study modifications of
the algorithm (cost model, bound policy, neighbour metric, space geometry) on
small, fully controllable tasks. The long-term goal is a fair, reproducible
comparison of AORRTC variants with RRT-Connect and RRT\* baselines, including a
MotionBenchMaker Panda backend.

**Status:** Phases 0–3 are implemented: three environments (Moonwalker, SE(2)
piano, Panda), Python RRT-Connect and AORRTC, the terrain-cost patch, an OMPL
oracle, three executed cost notebooks, two map-construction notebooks, and the
AORRTC study (explanation, Panda ablation, moonwalker comparison). The [Phase 4 cost-bound study](progress/duvan.md)
compares seven search schedules on the same five queries as notebooks 01–03.
The neighbour-metric and clearance sweeps remain separate work.

## Final report and slides

- **Paper:** [`report/final/Reproducing_and_Extending_AORRTC_Costs__Ingredients__Bounds__and_Path_Seeding.pdf`](report/final/Reproducing_and_Extending_AORRTC_Costs__Ingredients__Bounds__and_Path_Seeding.pdf) (IEEE conference style, LaTeX source in
  [`report/final/`](report/final/README.md)). It covers the cost accounting of AORRTC, a stop for a repeated
  step in CONNECT, the ablation of four ingredients, bound relaxation, path seeding, and the PyBullet prototype.
- **Slides:** [`materials/Reproducing_and_Extending_AORRTC_final_presentation_with_backup.pptx`](materials/Reproducing_and_Extending_AORRTC_final_presentation_with_backup.pptx).
- **Where the numbers come from:** after the CONNECT fix (CONNECT stops when a step repeats, and a run with a
  time limit no longer ends early after 1000 useless samples), all studies of the paper were run again with
  [`scripts/rerun_connect_fix.py`](scripts/rerun_connect_fix.py). The results are in
  [`results/frozen/connect_fix/`](results/frozen/connect_fix/), and
  [`report/final/scripts/check_tables.py`](report/final/scripts/check_tables.py) compares every table of the
  paper with them. Notebooks 01–03 were also run again after the fix (20 seeds) and give the figures over time
  in the appendix of the paper. Notebooks 04–07, the separate reports in `report/` and the progress notes show
  runs from before the fix, so some of their numbers differ from the paper. Section VI-C of the paper explains
  which results the fix changed (AORRTC-r on terrain and path seeding on the arm).
- **Team reports:** [cost accounting](report/cost_dmitry/report.pdf), [bound relaxation](report/relaxation_duvan/report.pdf),
  [path seeding](README_DENSE_SEED.md).

## Phase 4 · Does a looser search bound pay off?

**Keep the uncapped strict schedule for cost on these five queries.** It
achieved the lowest median cost of seven policies on every task. Adaptive
relaxation occasionally turned longer paths into improvements, but it gave
no consistent gain with the same 128-attempt restart limit. In Slalom,
imposing the cap alone raised median paired cost by 32.03%.

The study covers 3,136 unique trials. The 700 reference runs use 20 matched
seeds per task and policy, with 10 seconds for the planar tasks and 12 for
Panda. The table shows median paired savings. Negative values mean that
adaptive paths cost more. Only the comparison with strict batches keeps the
restart limit fixed.

| Query | Adaptive vs strict batches | Adaptive vs uncapped | Paths passing finer checks, all policies |
|---|---:|---:|---:|
| Mountain | −0.04% | −4.64% | 140/140 |
| Serpentine | −0.87% | −6.48% | 140/140 |
| Labyrinth | −0.93% | −4.47% | 140/140 |
| Slalom | 0.00% | −30.58% | 128/140 |
| Panda table pick | 0.00% | −2.17% | 139/140 |

The benchmark accepted all 700 final paths. A [finer check](results/frozen/07_bound_relaxation/geometry_summary.csv)
accepted 687. On Slalom, 17/20 uncapped paths and 19/20 adaptive paths
passed. The uncapped cost advantage persisted in the 16 jointly valid pairs.
On Panda, the median paired difference fell to zero in the 19 surviving
pairs. These are five fixed queries. The checks sample motions, and Panda
omits self-collisions.

[Read the PDF](report/relaxation_duvan/report.pdf) ·
[Inspect the notebook](notebooks/07_bound_relaxation.ipynb) ·
[Compare with strict batches](results/frozen/07_bound_relaxation/summary.csv) ·
[Compare with the uncapped schedule](results/frozen/07_bound_relaxation/vs_original.csv) ·
[Reproduce the study](experiments/README.md)

---

## 1. Setup

### Requirements

- Python **3.13** (declared in `.python-version`; `uv` can download it).
- [`uv`](https://docs.astral.sh/uv/) for environment and lock management.
- A C++ toolchain is **not** required for the default stack. VAMP and PyBullet
  are deliberately not used (VAMP needs CMake/Eigen, PyBullet has no cp313
  wheel); the 7-DoF backend is pure Python. The only exception is the separate
  prototype in Notebook 08, which installs PyBullet itself (Google Colab).

### Install

```bash
# core + dev tools + all optional extras (recommended for the notebooks)
uv sync --all-extras

# or a minimal install:
uv sync
```

The optional extras are:

| Extra | Pulls in | Needed for |
|---|---|---|
| `ompl` | `ompl` Python bindings | OMPL oracle and stock AORRTC-i/RRT-Connect-i references |
| `viz3d` | `plotly` | interactive 3-D Panda scene and Moonwalker map/path views |

### MotionBenchMaker Panda data

```bash
uv run python scripts/fetch_mbm.py
```

Downloads the Panda problem archive and the spherized URDF from VAMP at the
pinned commit, verifies SHA-256 checksums, and extracts them under
`data/mbm/panda/` (git-ignored). Re-run with `--force` to refresh.

### Jupyter kernel for the notebooks

```bash
uv run python -m ipykernel install --user --name planbench --display-name "planbench"
```

The generated notebooks declare this kernel. You can also let
`scripts/build_notebooks.py` use it directly.

---

## 2. Usage

### Tests, lint, types

```bash
uv run pytest                                  # all tests incl. optional markers
uv run pytest -m "not slow and not ompl and not mbm"   # fast core tests
uv run pytest -m ompl                          # OMPL parity tests
uv run pytest -m mbm                           # MotionBenchMaker Panda tests
uv run ruff check .                            # lint
uv run ruff format --check .                   # formatting
uv run ty check src                            # type check
```

### Run a task from Python

```python
from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task
from planbench.eval import RunStore, Setup, run_experiment
from planbench.planners import AORRTC, RRTConnect

task = make_moonwalker_task(flat=False)          # terrain objective
store = RunStore("results")                      # content-addressed cache

experiment = run_experiment(
    task,
    (
        Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
        Setup("AORRTC", AORRTC, {"range": 0.5}),
    ),
    "quickstart",
    store=store,
    seeds=(0, 1, 2),
    budget=Budget(max_time=1.0),
)
print(experiment.quality)
print(experiment.frame[["label", "seed", "solved", "final_cost", "iterations"]])
```

`run_experiment` runs one configuration per labeled `Setup` and writes
`results/runs/<run_id>/{config,meta,record}.json`, `events.jsonl`, and
`path.npz`. Re-running the same configuration hits the cache; changing a
planner/environment file invalidates it through the source hash. The returned
`Experiment` carries generic `objective_cost`/`space_length` columns and can be
passed directly to the reusable report helpers in `planbench.viz`.

The editable maps and the cost-setting factories follow the same task
interface:

```python
from planbench.envs import load_se2_map, make_se2_task_from_map
from planbench.envs.mbm import make_mbm_task

piano = make_se2_task_from_map(load_se2_map("slalom"), rotation_weight=6.0)
panda = make_mbm_task(
    "table_pick",
    2,
    true_cost="end_effector",
    estimator="end_effector_endpoint",
    rotation_weight=2.0,
)
```

The Panda default (`make_mbm_task("box", 1)`) remains the original unweighted
joint-space path length.

Each run records both cost-estimator counters: `edge_cost_calls` (exact `c`
evaluations, including path costs and simplification) and `edge_bound_calls`
(cheap `c_hat` evaluations, including every candidate inside vectorised
nearest-neighbour filters), plus `integral_evals` for the integrated terrain and
end-effector objectives.

### Build or re-run the notebooks

```bash
uv run python scripts/build_notebooks.py
```

This regenerates the five map and cost notebooks from `scripts/build_notebooks.py`, executes
them with the `planbench` kernel (using cached runs where possible), and writes
the executed notebooks back to `notebooks/`. Pass notebook names to rebuild only
selected notebooks, and set `PLANBENCH_NOTEBOOK_BUDGET` for a smaller development
execution budget while the written source keeps 10 s. To force a full rerun,
remove `results/runs/` first. Curated figures and GIFs land in
`results/frozen/`.

Rebuild notebook 07 and its offline HTML copy from the committed results
with `uv run python scripts/analyze_relaxation.py`. This study uses the
[separate runner](experiments/README.md) to cache timed trials.

You can also execute one notebook manually:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=planbench notebooks/03_panda_cost.ipynb
```

### Reproducibility and results

- Runs are keyed by task+objective+planner+seed+budget+parameters+source hash.
- Wall-clock and work budgets are recorded separately; see
  [`docs/experiment-protocol.md`](docs/experiment-protocol.md).
- Every accepted path is re-validated independently; invalid paths are flagged
  as `valid_path=False` and excluded from cost statistics.
- `results/runs/` and `results/index.parquet` are git-ignored; curated figures
  and the one-page summary in [`results/frozen/`](results/frozen/README.md) are
  tracked.
- Moonwalker and piano map bundles live under `data/moonwalker/<name>/`
  (`map.json`, `2d.png`, `3d.html`) and `data/piano/<name>/` (`map.json`, `2d.png`)
  and are tracked by git; the rest of `data/` remains ignored. The constructor
  notebooks show the schemas and round trips.

---

## 3. Module map

```
src/planbench/
  core/        interfaces and shared algorithms
  envs/        benchmark tasks
  planners/    Python planners and OMPL adapter
  eval/        run store, harness, metrics, statistics
  viz/         2-D/3-D plots, animations, report helpers
scripts/       data fetch and notebook builder
notebooks/     cost experiments, map-construction notebooks and the AORRTC study
tests/         analytic, planner, store and parity tests
docs/          experiment protocol, decisions
results/       generated runs (ignored) and frozen figures/summary
materials/     paper, proposals, reference-implementation provenance
progress/      per-person progress notes
experiments/   Phase 4 YAML design and reproduction instructions
```

### `core/` — the planner-facing contract

| Module | Contents |
|---|---|
| `space.py` | `Space` (dim, sample, distance, interpolate, validity, clearance), `EuclideanSpace`, `State` type alias |
| `objective.py` | `Objective`, `PathLengthObjective`, `WeightedPathLengthObjective`, `TerrainObjective` (surface length + planar bound, Gauss–Legendre quadrature); `heuristic()` is the admissible cost-to-go lower bound used by the cost-bounded search |
| `task.py` | `Task`: space + objective + one start/goal query; JSON-serialisable `config()`; generic `plot_path`/`animate_path`/`plot_path_3d` rendering interface |
| `planner.py` | `Planner` ABC, `Budget`, `BudgetTracker`, `Capabilities`, `SolutionEvent`, `RunResult`, `RunStats` |
| `tree.py` | `Tree`: states, costs-to-come, parent pointers, nearest and cost-augmented nearest |
| `metric.py` | `NeighborMetric(p, alpha)` for the cost-augmented space |
| `path.py` | `as_path`, `path_cost`, `simplify_path` (shortcutting), `densify_path` (animation) |
| `validate.py` | `validate_path`: independent validity and cost check (re-exported from `path.py`) |

### `envs/` — benchmark tasks

| Module | Task |
|---|---|
| `moonwalker.py` | 2-D point robot on one or more rotated anisotropic Gaussian hills; legacy proposal benchmark plus editable `MoonwalkerMap`/JSON maps; terrain or path-length objective; `MoonwalkerTask` supplies the environment-specific path renderers |
| `se2_piano.py` | Rigid rectangle in an editable SE(2) arena (`slalom` map with door-vs-bypass routes); wrapped angle, r-weighted metric, `rotation_weight` objective with unit-weight estimator |
| `mbm/` | Panda 7-DoF MotionBenchMaker backend: URDF parser/FK/Jacobian, primitive scene loader, analytic sphere-vs-primitive collision, task factory, weighted-joint and end-effector objectives |
| `map_io.py` | shared map-bundle path resolution and JSON save/load for editable environments |

### `planners/`

| Module | Contents |
|---|---|
| `rrt_connect.py` | Bidirectional satisficing RRT-Connect (+ optional shortcutting) |
| `aorttc.py` | Anytime AORRTC: augmented NN, sampled cost budgets, parent resampling, informed sampling. Parameters are grouped in the frozen `AORRTCParams` dataclass; `sampler` selects rejection or direct ellipsoid sampling, and `resample`/`resample_in_connect` switch the cheaper-parent search (defaults reproduce the original shared planner). Named variants: `AORRTC-r` stores `c_hat` (published pseudocode), `AORRTC-rs` uses the exact cost as estimator, `AORRTC*` stores exact `c` (terrain patch). `AORRTCVanilla`/`AORRTCTerrain` are compatibility aliases; strict, fixed, stagnation and adaptive bounds |
| `ompl_adapter.py` | Optional OMPL oracle wrapper (`RRTConnect`, `RRTstar`, `AORRTC`), the `AORRTC-i` stock-OMPL baseline, and `RRT-Connect-i`; not for timing comparisons |
| `common.py` | `steer`, valid sampling, path joining |

### `eval/`

| Module | Contents |
|---|---|
| `store.py` | `RunStore`, config hashing, source fingerprint, cache lookup |
| `runner.py` | `execute` (solve + independent validation), `run_many` |
| `experiment.py` | generic `Setup`, `Experiment`, and `run_experiment` over any `Task` |
| `metrics.py` | cost-vs-time curves, planar path-length rescoring, aggregation, summary tables, ECDF |
| `stats.py` | Clopper–Pearson intervals, bootstrap CIs, median/IQR |

### `viz/`

| Module | Contents |
|---|---|
| `planar.py` | environment/path/tree plots and 2-D animations |
| `moonwalker.py` | editable-map heatmap, path/GIF overlay, filled-obstacle 3-D surface |
| `panda_video.py` | MuJoCo path videos for the `table_pick` Panda task, rendered from stored solution events |
| `legend.py` | shared multi-column legends below axes |
| `anytime.py` | median + IQR cost-vs-time curves, solve-rate bars |
| `scene3d.py` | plotly 3-D Panda scene, obstacles, robot spheres, path |
| `report.py` | reusable result tables, cost-time curves, path artifacts, and accounting bars |
| `aorrtc_ablation/` | study-local reference implementation, checks, runners, tables, figures and animation scripts for Notebooks 04–06 |

### Other directories

| Path | Purpose |
|---|---|
| [`scripts/`](scripts/README.md) | `fetch_mbm.py`, `build_notebooks.py` |
| [`notebooks/`](notebooks/README.md) | Moonwalker, SE(2) piano, and Panda cost experiments, their map constructors, and the AORRTC study |
| `tests/` | geometry/cost/wrapping, planner invariants, store, MBM, OMPL parity |
| `docs/` | [protocol](docs/experiment-protocol.md), [decisions](docs/decisions.md), [AORRTC study](docs/aorrtc_study.md) |
| `materials/` | paper/proposals; see [`materials/reference_implementations/README.md`](materials/reference_implementations/README.md) for provenance |
| `progress/` | per-person notes; see [`progress/README.md`](progress/README.md) |
| `experiments/` | [Phase 4 design and reproduction instructions](experiments/README.md) |

---

## 4. Terrain-cost patch (where it lives)

`AORRTC*` (`AORRTCStar`, with `AORRTCTerrain` kept as a compatibility name)
is the explicit implementation of the planner described in
`materials/AORRTC_Terrain_Cost_Proposal.pdf`. The comparison also defines
`AORRTC-r` (published pseudocode, `AORRTCVanilla`), `AORRTC-rs`
(`AORRTCRS`, exact cost used as estimator) and `AORRTC-i` (`AORRTCI`, stock
OMPL with no source changes). The patch is implemented in
[`planners/aorttc.py`](src/planbench/planners/aorttc.py):

| Proposal requirement | Implementation |
|---|---|
| store `G = G(parent) + c`, not `c_hat` (line 29) | `AORRTC._step_cost(..., cost_mode="exact")` used by `_extend_bounded` and parent resampling |
| accept only if the exact accumulated cost is below the active budget | `_extend_bounded`: `g_new >= budget -> TRAPPED`, with `budget` from the sampled target or the remaining global budget |
| use `c_hat` only as an admissible filter (line 46) | `Tree.nearest_augmented` with `Objective.edge_cost_bound_many` |
| truncated step: remaining global budget `cmax - h_hat(x_new)` | `_extend_bounded`: `budget_cap = cmax - objective.heuristic(other_root, x_new)` |
| connecting tree: residual budget `cmax - G_a(x)` | `_connect_bounded(..., remaining=cmax - g_new)` |
| join only if `G_a(x) + G_b(x) < cmax` | `_bidirectional_search` checks the exact `objective.path_cost(path)` |
| simplify, keep the cheaper valid path, strict improvement | `_solve` simplifies each candidate and emits only strict improvements |

`Objective` now counts exact and bound evaluations. `RunStats` exposes
`edge_cost_calls`, `edge_bound_calls`, and `integral_evals`, while each
`SolutionEvent` snapshots those cumulative counters at the final accepted
solution. The moonwalker experiment runs five setups on the saved
`mountain`, `serpentine`, and `labyrinth` maps. Each map produces a result
object with quality and cost-count tables, objective and space-length
cost-over-time curves, and per-setup path/GIF/3-D artifacts. Path rendering is part of the
task interface: tasks expose `plot_path`, `animate_path`, and optionally
`plot_path_3d`, while Moonwalker overrides those methods with its heatmap,
animation, and surface renderers. The visualisation helpers in the notebook
are split into cost-time, path, and accounting functions, and the accounting
function takes the setup labels to plot. AORRTC parameters are grouped in the
`AORRTCParams` dataclass; the OMPL references remain excluded from the
instrumented count tables. Generic experiment execution is available as
`Setup`, `Experiment`, and `run_experiment` in `planbench.eval`; the three
result helpers live in `planbench.viz.report` (exported from
`planbench.viz`). The Moonwalker notebook now only supplies its task wrapper,
map labels, and setup list.

## 5. How to add a variant

Add a configuration knob or a small class at one of the four seams, never fork a
planner:

| Experimental axis | Seam |
|---|---|
| bound relaxation | `AORRTCStar(task, bound_policy="adaptive", batch_size=128)` with strict, fixed, stagnation and adaptive alternatives |
| neighbour ranking | `NeighborMetric(p, alpha)` |
| informed sampling and parent resampling | `AORRTCParams(sampler=..., resample=..., resample_in_connect=...)` |
| cost model (terrain, clearance, weighted joint, end-effector twist) | `Objective` (including its admissible `heuristic`) |
| geometry (SE(2), joint space) | `Space` |

Default settings must reproduce the ported baseline; this is checked by a
regression test. See [`AGENTS.md`](AGENTS.md) for the code conventions
(docstrings, comments for non-obvious math, explicit RNG, independent
validation).

---

## 6. Notebooks

| Notebook | Task | Planners / extras |
|---|---|---|
| [`notebooks/001_moonwalker_construct.ipynb`](notebooks/001_moonwalker_construct.ipynb) | Three editable Moonwalker maps, generated sequentially | Heatmap, Plotly 3-D view, map-bundle save/load |
| [`notebooks/01_moonwalker_cost.ipynb`](notebooks/01_moonwalker_cost.ipynb) | Three saved Moonwalker maps | AORRTC-i/r/rs/*, RRT-Connect, generic result helpers, curves, count bars, environment-rendered paths/GIFs/3-D |
| [`notebooks/002_piano_construct.ipynb`](notebooks/002_piano_construct.ipynb) | One editable SE(2) piano map (`slalom`) | Map previews, map-bundle save/load |
| [`notebooks/02_piano_cost.ipynb`](notebooks/02_piano_cost.ipynb) | Saved `slalom` piano map, true rotation weight 6 and unit-weight estimator | AORRTC-i/r/rs/*, RRT-Connect, curves, paths |
| [`notebooks/03_panda_cost.ipynb`](notebooks/03_panda_cost.ipynb) | One MotionBenchMaker Panda task (`table_pick`) at query index 2, end-effector cost | AORRTC-i/r/rs/*, curves, cost accounting, path videos |
| [`notebooks/04_aorrtc_understanding.ipynb`](notebooks/04_aorrtc_understanding.ipynb) | Study-local AORRTC reference implementation, built and checked step by step | 2-D discs, Panda box/1, study animations |
| [`notebooks/05_panda_ablation.ipynb`](notebooks/05_panda_ablation.ipynb) | Panda ablation of the shared AORRTC switches | `sampler`, `resample`, `metric_alpha`, `simplify`; 15 problems × 10 seeds |
| [`notebooks/06_moonwalker_comparison.ipynb`](notebooks/06_moonwalker_comparison.ipynb) | Shared team planners and shared-AORRTC configurations on the three moonwalker maps | 20 seeds, 10 s, OMPL references |
| [`notebooks/07_bound_relaxation.ipynb`](notebooks/07_bound_relaxation.ipynb) | Seven cost-bound schedules on Mountain, Serpentine, Labyrinth, Slalom and Panda table pick | 20 seeds, 10 or 12 s, short deadlines and work caps |
| [`notebooks/08_panda_pybullet_metric_slack.ipynb`](notebooks/08_panda_pybullet_metric_slack.ipynb) | Separate PyBullet prototype on a Panda with one box: joint-weighted nearest neighbour and a 10% looser bound | 20 seeds, 10 s; written for Google Colab, does not use `planbench` |

Curated figures and animations are in `results/frozen/`; see
[`results/frozen/README.md`](results/frozen/README.md) for a one-page summary.

---

## 7. Known issues / troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: planbench` after adding `src/planbench` | Rebuild the editable install: `uv sync --reinstall-package planbench`. |
| OMPL AORRTC reports `Zero-length path` | OMPL 2.0.3 degenerates on an obstacle-free straight line; add a small obstacle for parity tasks. Oracle only. |
| `table_pick` goals are invalid in the Panda backend | Caused by swapped cylinder dimensions (`[radius, length]` instead of MotionBenchMaker's `[length, radius]`). Fixed: 699 of 700 requests now have a collision-free start and goal. Runs on scenes with cylinders from before the fix need a rerun. |
| OMPL RRTConnect reports an approximate solution on timeout | OMPL returns the start-tree prefix closest to the goal; the adapter treats it as a timeout because it does not reach the query. |
| OMPL AORRTC exceeds its wall-clock limit on some Panda queries | Its internal simplification calls the Python collision checker and can overrun; actual wall time is recorded, and the Python planners are the timed comparison. |
| Panda path videos fail with missing MuJoCo/ffmpeg | The `table_pick` path videos need the optional `mujoco` Python package and an `ffmpeg` binary (system or `imageio-ffmpeg`). |
| `vamp-planner` / PyBullet installation fails | Not used. VAMP needs CMake/Eigen; PyBullet has no cp313 wheel. |
| Notebook uses the wrong kernel | Reinstall `planbench` kernel (see Setup) or use `scripts/build_notebooks.py`. |

---

## 8. Experiment protocol

All reported numbers follow [`docs/experiment-protocol.md`](docs/experiment-protocol.md):
fixed seeds, paired queries, work- and time-based budgets reported separately,
independent path validation, and confidence intervals instead of single runs.
Architecture decisions are recorded in [`docs/decisions.md`](docs/decisions.md).

---

## 9. Reference

T. S. Wilson, W. Thomason, Z. Kingston, J. D. Gammell.
_Almost-Surely Asymptotically Optimal Planning with RRT-Connect._
IEEE RA-L 10(12), 2025. [arXiv:2505.10542](https://arxiv.org/abs/2505.10542)

OMPL: <https://ompl.kavrakilab.org>. VAMP: <https://github.com/KavrakiLab/vamp>.
MotionBenchMaker: <https://github.com/KavrakiLab/motion_bench_maker>.
