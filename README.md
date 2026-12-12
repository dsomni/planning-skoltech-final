# planbench: AORRTC baselines and variants

Course project for **Planning Algorithms (Skoltech, Fall 2026)**.

We reproduce the AORRTC baseline, port it to Python, and study modifications of
the algorithm (cost model, bound policy, neighbour metric, space geometry) on
small, fully controllable tasks. The long-term goal is a fair, reproducible
comparison of AORRTC variants with RRT-Connect and RRT\* baselines, with an
optional MotionBenchMaker (Panda) smoke test.

**Status:** Phases 0–3 are implemented: four tasks, Python RRT-Connect and
AORRTC, the terrain-cost patch, an OMPL oracle, and four executed notebooks with
tables/plots. The [Phase 4 bound study](progress/duvan.md) compares seven
configurations with fixed work and time budgets. The neighbour-metric and
clearance sweeps remain separate work.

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

The generated notebooks declare this kernel. You can also let
`scripts/build_notebooks.py` use it directly.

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

This regenerates all four notebooks from `scripts/build_notebooks.py`, executes
them with the `planbench` kernel (using cached runs where possible), and writes
the executed notebooks back to `notebooks/`. To force a full rerun, remove
`results/runs/` first. Curated figures and GIFs land in `results/frozen/`.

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
scripts/       data fetch and notebook builder
notebooks/     four executed deliverable notebooks
tests/         analytic, planner, store and parity tests
docs/          experiment protocol, decisions
results/       generated runs (ignored) and frozen figures/summary
materials/     paper, proposals, reference-implementation provenance
progress/      per-person progress notes
experiments/   reserved for Phase-4 YAML experiment configs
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
| [`scripts/`](scripts/README.md) | `fetch_mbm.py`, `build_notebooks.py` |
| [`notebooks/`](notebooks/README.md) | four executed notebooks: moonwalker, SE(2), maze, MBM |
| `tests/` | geometry/cost/wrapping, planner invariants, store, MBM, OMPL parity |
| `docs/` | [protocol](docs/experiment-protocol.md), [decisions](docs/decisions.md) |
| `materials/` | paper/proposals; see [`materials/reference_implementations/README.md`](materials/reference_implementations/README.md) for provenance |
| `progress/` | per-person notes; see [`progress/README.md`](progress/README.md) |
| `experiments/` | reserved for Phase-4 YAML configs; current experiments are notebooks |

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
| simplify, keep the cheaper valid path, strict improvement | `_solve` simplifies each candidate and emits only strict improvements |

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
