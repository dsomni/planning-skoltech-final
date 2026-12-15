# Phase 4 · AORRTC cost-bound study

[Notebook 07](../notebooks/07_bound_relaxation.ipynb) · [PDF report](../report/relaxation_duvan/report.pdf) · [Design](bound_relaxation.yaml) · [Frozen results](../results/frozen/07_bound_relaxation/)

This experiment measures the effect of allowing a raw path to exceed the current
best cost before shortcutting. The primary contrast is adaptive versus strict
batches, both with a 128-extension cap per refinement search. The comparison
against the original uncapped schedule includes the effect of restarting.
All seven settings share the unbounded first search, range 0.5, 150 shortcut
iterations, the same parent search, admissible estimator and acceptance checks.
See the [implementation notes](../docs/decisions.md) for what changed on this branch.

## Shared inputs

[Query construction](../src/planbench/envs/relaxation_queries.py) follows notebooks
01–03. The tasks use the saved endpoints and obstacle geometry from the team.

| Input | Objective | Reference deadline |
|---|---|---:|
| Moonwalker, mountain, serpentine and labyrinth | Height-field surface length, 64 integration nodes | 10 s |
| SE(2) piano, slalom | Wrapped rotation, weight 6, estimator weight 1 | 10 s |
| Panda, table_pick request 2 | End-effector twist, rotation weight 2, 16 nodes, endpoint estimator | 12 s |

Each test cell contains 20 planner seeds, 100–119. Only the seeds are held
out. The five fixed queries do not measure performance on new maps. Short
deadlines are independent runs because adaptive slack uses the remaining
fraction of each horizon. The work limit counts extension attempts including
CONNECT. It does not fix wall time, motion checks or simplification effort.

| Stage | Design | Rows |
|---|---|---:|
| Reference | 5 tasks × 7 policies × 20 seeds | 700 |
| Short | Same design at 0.1 and 1 second | 1,400 |
| Work | Same design at 1,000 extensions | 700 |
| Pilot | 4 planar maps × 7 policies × seeds 0–2 × 1k, 3k and 10k extensions | 252 |
| Sensitivity | Mountain and Slalom × 9 adaptive settings × seeds 0–4 at 1k extensions | 90 |

The 3,142 rows represent 3,136 unique configurations. The grid reuses six
pilot trials. Development runs do not enter the test summaries. No setting
was selected from the test scores. The earlier four-environment export
remains in Git history at `1f63d6a`. Its collision model, queries and
objectives differ from this study.

## Reproduction

From the repository root, install the locked environment. The second command
downloads the pinned MotionBenchMaker data only if it is missing or changed.

```bash
uv sync --frozen --all-extras
.venv/bin/python scripts/fetch_mbm.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python scripts/check_relaxation.py --screen-panda
.venv/bin/python scripts/run_bound_relaxation.py --dry-run
.venv/bin/python scripts/run_bound_relaxation.py --workers 12
.venv/bin/python scripts/check_relaxation.py --replay
.venv/bin/python scripts/verify_relaxation_geometry.py
.venv/bin/python scripts/analyze_relaxation.py
.venv/bin/python scripts/build_bound_report.py
tectonic -X compile report/relaxation_duvan/report.tex
```

To inspect the stored data without running the planners, open the PDF or
read the CSV files. The analysis script rebuilds all charts and the notebook,
executes the cells and produces a self-contained HTML copy under
`results/runs/Duvan_Mendoza_AORRTC_07.html`. Use the last two commands to
regenerate the PDF tables and compile them in the IDA LaTeX layout. The text
interprets this recorded run. Revisit it after independent timing measurements.

The runner expands the YAML into jobs for the shared
`RunStore.run(AORRTCStar, ...)`. The cache key includes the query, planner,
seed, budget, parameters and a hash of the planning code. To resume, run the
same command again. Use `--stages pilot` for a development run or
`--export-only --partial` for a preview under `results/runs/preview/`.
Full exports replace the frozen tables. Use an independent checkout to
measure new wall-clock results without disturbing an existing cache.

## How to read the files

- `manifest.json`, `queries.json` and `runs.csv` identify every primary and
  pilot trial. `sensitivity.csv` holds the development grid. Raw RunStore
  folders stay local. The committed event table retains cost counters, work,
  time and geometric length. The reference export also stores final paths.
- `summary.csv` pairs against strict batches. `vs_original.csv` pairs
  against the uncapped reference. Positive savings favour the row method.
  Medians of paired ratios use only jointly solved seeds. Solve rates retain
  all attempts. The tables give 95% Clopper–Pearson solve intervals and
  percentile intervals from 2,000 seed bootstrap resamples.
- `convergence.csv` keeps unsolved trials at positive infinity until solved.
  Configuration length and objective cost have independent running minima.
  `accounting.csv` gives mean and sample SD of cost calls for all trials at
  the budget and for solved trials at the last accepted improvement.
- `geometry_checks.csv` rechecks the final path without replanning or fallback.
  The stricter comparison uses only pairs that pass on both sides.
  The Panda backend checks robot spheres against the scene and omits
  self-collision. A finer sampled check cannot certify continuous validity.
- `audit.json` records design coverage, matched first solutions, trace checks
  and replay of seed 100 for all seven policies on every work-limited test.
  `sign_checks.csv` contains supplementary two-sided sign tests, Holm-adjusted
  over the five adaptive versus strict reference comparisons.
- Timing used 12 concurrent processes on one shared Mac. Jobs were shuffled
  with seed 20261215. The initial process stopped after 1,940 unique trials.
  The remaining 1,196 ran from the cache checkpoint, including the expanded
  pilot grid. The planner fingerprint stayed the same across the restart.
  Absolute times and timed trajectories depend on hardware and load.
