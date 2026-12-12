# planbench: AORRTC baselines and variants

Course project for **Planning Algorithms (Skoltech, Fall 2026)**.

We reproduce the AORRTC baseline, port it to Python, and study modifications of
the algorithm (cost model, bound policy, neighbour metric, space geometry) on
small, fully controllable tasks. The long-term goal is a fair, reproducible
comparison of AORRTC variants with RRT-Connect and RRT\* baselines, with an
optional MotionBenchMaker (Panda) smoke test.

Phases 0–3 provide the four tasks, Python planners, terrain-cost patch and
OMPL oracle. This branch adds the Phase 4 cost-bound study. The neighbour
metric and clearance studies remain separate work.

## Phase 4 · Did relaxing the cost bound help?

**We found no clear advantage for our adaptive rule. We recommend keeping
the original strict schedule for the budgets tested.** On Moonwalker the
original returned a cheaper path in 59 of 60 paired one-second trials.

We tested whether a temporarily longer path could become cheaper after
shortcutting. We compared seven settings of the same Python AORRTC planner.
The original schedule has no fixed restart interval. The other six cap each
refinement batch at 128 extension attempts. One keeps the bound strict, three
allow fixed slack of 5%, 10% or 20%, one relaxes after two stalled batches,
and our adaptive rule increases slack during stalls and reduces it as the
budget runs out. All seven share the same validation and deadline checks
added on this branch. Only a strictly cheaper valid path replaces the best path.

### Results at one second

The primary comparison isolates the effect of adaptive slack by keeping the
restart rule the same. The second comparison measures the combined effect of
changing the bound and adding the restart cap.

| Task | Adaptive solved | Adaptive savings vs strict batches | Adaptive savings vs original |
|---|---:|---:|---:|
| Moonwalker | 60/60 | +0.23% [−0.29, +0.79] | −1.15% [−1.49, −0.87] |
| SE(2) piano | 60/60 | 0.00% [0.00, +0.35] | 0.00% [−0.32, 0.00] |
| PointMaze | 60/60 | 0.00% [−0.81, +0.27] | −0.72% [−1.23, −0.09] |
| Panda | 40/60 | 0.00% [0.00, 0.00] | 0.00% [0.00, 0.00] |

Each task used three held-out queries and 20 seeds per query. **Negative
savings mean the adaptive paths were more expensive.** We report the median of
`100 × (1 − adaptive cost / reference cost)` over pairs solved by both methods.
Brackets give 95% bootstrap intervals in percentage points, resampling whole
seeds 2,000 times. All four primary intervals include zero. A zero median
can hide individual wins and losses.

### What the experiments established

- **Individual improvements did not add up to a better final result.**
  On Moonwalker, shortcutting turned 123 of 3,403 candidates above the
  current bound into improvements for adaptive search. Fixed 10% slack
  increased median paired cost by 36.1% against strict batches on that task.
  We tested one restart cap, so we cannot generalize to other restart schedules.
- **The one-second Panda trials never activated adaptive slack.** We then
  added a separate exploratory comparison with a cap of 1,000 extensions.
  All three methods solved 45/60. Adaptive slack activated in 12/60 runs
  and produced no candidate above the strict bound. The local sphere model
  rejected every tested goal in `bookshelf_small` and `table_pick`, so the
  conclusions cover only three requests from `box` and `cage`.
- **The standard collision checks missed some conflicts.** Across all seven
  settings, 1,538 of 1,680 one-second trials returned a path. A
  [finer check](results/frozen/relaxation/geometry_summary.csv) rejected
  78 of those paths (5.1%) — 34 in PointMaze, 16 in the piano task and
  28 in Panda. The table retains the original scores. Restricting comparisons
  to paths that passed both checks left the recommendation unchanged.
  We did not change the collision model or establish continuous safety.

The [study](progress/duvan.md) covers **4,910 unique runs plus 180 exploratory
Panda runs**. We tested 100 ms and 1 s deadlines alongside separate extension
budgets. Ten workers shared one machine, so timing depends on load. Reusing
trees across batches and testing 5 s or 10 s deadlines remain open questions.
The [notebook](notebooks/05_bound_relaxation.ipynb) includes the other budgets,
plots and diagnostic counts. See the [paired results](results/frozen/relaxation/summary.csv),
[original comparison](results/frozen/relaxation/vs_original.csv) and
[reproduction instructions](experiments/README.md).

---

## 1. Setup

### Requirements

- Python **3.13** (declared in `.python-version`; `uv` can download it).
- [`uv`](https://docs.astral.sh/uv/) for environment and lock management.
- A C++ toolchain is **not** required for the default stack. VAMP and PyBullet
  are deliberately not used (VAMP needs CMake/Eigen, PyBullet has no cp313
  wheel); the 7-DoF backend is pure Python.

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
| `ompl` | `ompl` Python bindings | OMPL parity oracle, notebook 01 parity table |
| `gym` | `gymnasium-robotics`, `mujoco` | PointMaze task and its Gymnasium renderer |
| `viz3d` | `plotly` | interactive 3-D MotionBenchMaker scene |

### MotionBenchMaker smoke-test data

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

Notebooks 01–04 use this kernel. Notebook 05 can be rebuilt directly from
the committed tables with the command below.

---

## 2. Usage

### Tests, lint, types

```bash
uv run pytest                                  # all tests incl. optional markers
uv run pytest -m "not slow and not ompl and not mbm"   # fast core tests
uv run pytest -m ompl                          # OMPL parity tests
uv run pytest -m mbm                           # MotionBenchMaker smoke test
uv run ruff check .                            # lint
uv run ruff format --check .                   # formatting
uv run ty check src                            # type check
```

### Run a task from Python

```python
from planbench.core.planner import Budget
from planbench.envs import make_moonwalker_task
from planbench.eval import RunStore, run_many
from planbench.planners import AORRTC, RRTConnect

task = make_moonwalker_task(flat=False)          # terrain objective
store = RunStore("results")                      # content-addressed cache

frame = run_many(
    store,
    [
        {"cls": RRTConnect, "params": {"range": 0.5, "simplify": True}},
        {"cls": AORRTC, "params": {"range": 0.5}},
    ],
    task,
    seeds=[0, 1, 2],
    budget=Budget(max_time=1.0),
)
print(frame[["planner", "seed", "solved", "final_cost", "iterations"]])
```

`run_many` returns one row per run and writes
`results/runs/<run_id>/{config,meta,record}.json`, `events.jsonl`, and
`path.npz`. Re-running the same configuration hits the cache; changing a
planner/environment file invalidates it through the source hash.

Each run records both cost-estimator counters: `edge_cost_calls` (exact `c`
evaluations, including path costs and simplification) and `edge_bound_calls`
(cheap `c_hat` evaluations, including every candidate inside vectorised
nearest-neighbour filters), plus `integral_evals` for the terrain objective.

### Build or re-run the notebooks

```bash
uv run python scripts/build_notebooks.py
```

This rebuilds notebooks 01–04 with the `planbench` kernel, reusing cached
runs where possible. Curated figures and GIFs land in `results/frozen/`.

To rebuild notebook 05, its figures and an offline HTML copy from the
committed tables without rerunning the planners, use

```bash
uv run python scripts/analyze_relaxation.py
```

You can also execute one notebook manually:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=planbench notebooks/03_point_maze.ipynb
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

---

## 3. Module map

```
src/planbench/
  core/        interfaces and shared algorithms
  envs/        benchmark tasks
  planners/    Python planners and OMPL adapter
  eval/        run store, harness, metrics, statistics
  viz/         2-D/3-D plots, animations, Gymnasium renderer
scripts/       data fetch, experiment runners, audits and notebook builders
notebooks/     four task notebooks and the executed cost-bound study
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
| `objective.py` | `Objective`, `PathLengthObjective`, `TerrainObjective` (surface length + planar bound, Gauss–Legendre quadrature) |
| `task.py` | `Task`: space + objective + one start/goal query; JSON-serialisable `config()` |
| `planner.py` | `Planner` ABC, `Budget`, `BudgetTracker`, `Capabilities`, `SolutionEvent`, `RunResult`, `RunStats` |
| `tree.py` | `Tree`: states, costs-to-come, parent pointers, nearest and cost-augmented nearest |
| `metric.py` | `NeighborMetric(p, alpha)` for the cost-augmented space |
| `path.py` | `as_path`, `path_cost`, `simplify_path` (shortcutting), `densify_path` (animation) |
| `validate.py` | `validate_path`: independent validity and cost check (re-exported from `path.py`) |

### `envs/` — benchmark tasks

| Module | Task |
|---|---|
| `moonwalker.py` | 2-D point robot on `H(x,y)=3 exp(-x²/0.5² - y²/1.2²)`; flat control; terrain or path-length objective |
| `se2_piano.py` | `1.2 × 0.6` rectangle in an L-shaped corridor; wrapped angle, r-weighted SE(2) metric |
| `maze.py` | `PointMaze_UMaze-v3` fixed seed; walls extracted from Gymnasium, dynamics ignored |
| `mbm/` | Panda 7-DoF MotionBenchMaker backend: URDF parser/FK, primitive scene loader, analytic sphere-vs-primitive collision, task factory |

### `planners/`

| Module | Contents |
|---|---|
| `rrt_connect.py` | Bidirectional satisficing RRT-Connect (+ optional shortcutting) |
| `aorttc.py` | Anytime AORRTC with augmented NN, sampled cost budgets, parent resampling and informed rejection sampling. `AORRTCVanilla` stores `c_hat` (published pseudocode). `AORRTCTerrain` stores exact `c` (terrain patch). Bounds include `StrictBound`, `FixedRelaxation`, `StagnationRelaxation` and `AdaptiveRelaxation`. |
| `ompl_adapter.py` | Optional OMPL oracle wrapper (`RRTConnect`, `RRTstar`, `AORRTC`); not for timing comparisons |
| `common.py` | `steer`, valid sampling, path joining |

### `eval/`

| Module | Contents |
|---|---|
| `store.py` | `RunStore`, config hashing, source fingerprint, cache lookup |
| `runner.py` | `execute` (solve + independent validation), `run_many` |
| `metrics.py` | cost-vs-time curves, aggregation, summary tables, ECDF |
| `stats.py` | Clopper–Pearson intervals, bootstrap CIs, median/IQR |

### `viz/`

| Module | Contents |
|---|---|
| `planar.py` | environment/path/tree plots and 2-D animations |
| `anytime.py` | median + IQR cost-vs-time curves, solve-rate bars |
| `scene3d.py` | plotly 3-D Panda scene, obstacles, robot spheres, path |
| `gym_render.py` | GIF through Gymnasium's own MuJoCo renderer (PointMaze) |

### Other directories

| Path | Purpose |
|---|---|
| [`scripts/`](scripts/README.md) | Data fetch, notebook builders, experiment runner and audits |
| [`notebooks/`](notebooks/README.md) | Four task notebooks and the cross-task cost-bound study |
| `tests/` | geometry/cost/wrapping, planner invariants, store, MBM, OMPL parity |
| `docs/` | [protocol](docs/experiment-protocol.md), [decisions](docs/decisions.md) |
| `materials/` | paper/proposals; see [`materials/reference_implementations/README.md`](materials/reference_implementations/README.md) for provenance |
| `progress/` | per-person notes; see [`progress/README.md`](progress/README.md) |
| [`experiments/`](experiments/README.md) | Phase 4 cost-bound design and reproduction instructions |

---

## 4. Terrain-cost patch (where it lives)

`AORRTCTerrain` is the explicit implementation of the planner described in
`materials/AORRTC_Terrain_Cost_Proposal.pdf`; `AORRTCVanilla` is the published
pseudocode baseline. The patch is implemented in
[`planners/aorttc.py`](src/planbench/planners/aorttc.py):

| Proposal requirement | Implementation |
|---|---|
| store `G = G(parent) + c`, not `c_hat` (line 29) | `AORRTC._step_cost(..., cost_mode="exact")` used by `_extend_bounded` and parent resampling |
| accept only if the exact accumulated cost is below the active budget | `_extend_bounded`: `g_new >= budget -> TRAPPED`, with `budget` from the sampled target or the remaining global budget |
| use `c_hat` only as an admissible filter (line 46) | `Tree.nearest_augmented` with `Objective.edge_cost_bound_many` |
| truncated step: remaining global budget `cmax - h_hat(x_new)` | `_extend_bounded`: `budget_cap = cmax - distance(other_root, x_new)` |
| connecting tree: residual budget `cmax - G_a(x)` | `_connect_bounded(..., remaining=cmax - g_new)` |
| join only if `G_a(x) + G_b(x) < cmax` | `_bidirectional_search` checks the exact `objective.path_cost(path)` |
| simplify, keep the cheaper valid path, strict improvement | `_process_candidate` and `_accept` check endpoints, validity and cost before recording improvements |

`Objective` now counts exact and bound evaluations. `RunStats` exposes
`edge_cost_calls`, `edge_bound_calls`, and `integral_evals`, so the vanilla and
patched planners can be compared directly; notebook 01 reports the medians
(vanilla: ~22.6 M bound / 137 exact; patched: ~5.1 M bound / 18.5 k exact).

## 5. How to add a variant

Add a configuration knob or a small class at one of the four seams, never fork a
planner:

| Experimental axis | Seam |
|---|---|
| bound relaxation | `AORRTC(bound_policy="adaptive", batch_size=128)` supports strict, fixed, stagnation and adaptive bounds |
| neighbour ranking | `NeighborMetric(p, alpha)` |
| cost model (terrain, clearance) | `Objective` |
| geometry (SE(2), joint space) | `Space` |

Default settings must reproduce the ported baseline; this is checked by a
regression test. See [`AGENTS.md`](AGENTS.md) for the code conventions
(docstrings, comments for non-obvious math, explicit RNG, independent
validation).

---

## 6. Notebooks

| Notebook | Task | Planners / extras |
|---|---|---|
| [`notebooks/01_moonwalker.ipynb`](notebooks/01_moonwalker.ipynb) | 2-D height field (terrain cost) | RRT-Connect, AORRTC, planar control, OMPL parity |
| [`notebooks/02_se2_piano.ipynb`](notebooks/02_se2_piano.ipynb) | SE(2) L-corridor | RRT-Connect, AORRTC |
| [`notebooks/03_point_maze.ipynb`](notebooks/03_point_maze.ipynb) | PointMaze fixed seed | RRT-Connect, AORRTC, Gymnasium renderer |
| [`notebooks/04_mbm_panda.ipynb`](notebooks/04_mbm_panda.ipynb) | MotionBenchMaker Panda smoke test | RRT-Connect, AORRTC, plotly |
| [`notebooks/05_bound_relaxation.ipynb`](notebooks/05_bound_relaxation.ipynb) | Held-out cost-bound study across four environments | [Reproduction steps](experiments/README.md) |

Curated figures and animations are in `results/frozen/`; see
[`results/frozen/README.md`](results/frozen/README.md) for a one-page summary.
The maze animation (`maze_gym_path.gif`) uses Gymnasium's own MuJoCo renderer.

---

## 7. Known issues / troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: planbench` after adding `src/planbench` | Rebuild the editable install: `uv sync --reinstall-package planbench`. |
| OMPL AORRTC reports `Zero-length path` | OMPL 2.0.3 degenerates on an obstacle-free straight line; add a small obstacle for parity tasks. Oracle only. |
| `table_pick` goals are invalid in the Panda backend | In the spherized model the goal is a grasp pose and collides with the target object; use the `box` scene for the smoke test. |
| `AdroitHand... reward functions were updated` warning | Harmless import-time warning from `gymnasium-robotics`; unrelated to planning. |
| `vamp-planner` / PyBullet installation fails | Not used. VAMP needs CMake/Eigen; PyBullet has no cp313 wheel. |
| Notebook uses the wrong kernel | Reinstall `planbench` kernel (see Setup) or use `scripts/build_notebooks.py`. |

---

## 8. Experiment protocol

The [experiment protocol](docs/experiment-protocol.md) describes the project
targets. The [Phase 4 design](experiments/README.md) documents the actual
queries, seeds, budgets and comparisons. The optional OMPL RRT-Connect test
previously compared one simplified Python path with one raw OMPL path and
gave inconsistent results. We changed it to compare median costs over 30
unsimplified paths per implementation, retaining the 20% tolerance.
This smoke test uses different budget types and does not establish full
fixed-work parity. The seven-policy study uses only Python AORRTC.
Architecture decisions are recorded in [`docs/decisions.md`](docs/decisions.md).

---

## 9. Reference

T. S. Wilson, W. Thomason, Z. Kingston, J. D. Gammell.
_Almost-Surely Asymptotically Optimal Planning with RRT-Connect._
IEEE RA-L 10(12), 2025. [arXiv:2505.10542](https://arxiv.org/abs/2505.10542)

OMPL: <https://ompl.kavrakilab.org>. VAMP: <https://github.com/KavrakiLab/vamp>.
MotionBenchMaker: <https://github.com/KavrakiLab/motion_bench_maker>.
