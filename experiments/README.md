# Cost-bound relaxation

[Notebook 05](../notebooks/05_bound_relaxation.ipynb) contains the executed comparison.
The [design](bound_relaxation.yaml) specifies seven policies. The [query factory](../src/planbench/envs/relaxation_queries.py)
freezes obstacle geometry, start/goal pairs and benchmark request indices.

From the repository root with Python 3.13 and uv, install the locked environment.
The first command requires package access. The second downloads the two pinned
MotionBenchMaker files only if they are missing or have changed.

```bash
uv sync --frozen --all-extras
.venv/bin/python scripts/fetch_mbm.py
.venv/bin/python scripts/check_relaxation.py --screen-panda
.venv/bin/python scripts/run_bound_relaxation.py --dry-run
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python scripts/run_bound_relaxation.py --workers 10
.venv/bin/python scripts/run_bound_relaxation.py --workers 10 --panda-work
.venv/bin/python scripts/check_relaxation.py --replay
.venv/bin/python scripts/verify_relaxation_geometry.py
.venv/bin/python scripts/analyze_relaxation.py
```

To inspect the saved study without running the planners, use the last command
alone. It regenerates the executed notebook and figures using the frozen tables.
It also produces an offline HTML copy with embedded figures at
`results/runs/Duvan_Mendoza_AORRTC.html`. This generated copy is ignored by Git.

To run just the pilot, add `--stages pilot` to the runner. Partial designs
export to `results/runs/preview/` so they cannot overwrite the full study.
A full run reuses matching RunStore entries and regenerates the frozen export.
Use a fresh working copy for independent time measurements. Each job has its
own time horizon or extension limit. Job order is shuffled with seed 20261212.
The wall-clock experiment used ten concurrent processes on a shared machine.
Measure isolated latency separately if it matters.

| Stage | Tasks | Seeds per query | Budget | Rows |
|---|---|---:|---|---:|
| Pilot | 3 dev queries each for hill and piano | 5 | 1k, 3k, 10k attempts | 630 |
| Sensitivity | First dev query per environment, 3 × 3 adaptive settings | 5 | 1k attempts | 90 |
| Held-out work | 3 new queries each for hill and piano | 20 | 1k attempts | 840 |
| Held-out deadlines | 3 new queries each for hill, piano, PointMaze and Panda | 20 | 100 ms and 1 s | 3,360 |

Ten sensitivity rows reuse the same configurations as the pilot. The 4,920
design rows represent 4,910 unique runs. No parameters were chosen from the
held-out scores. The main effect compares adaptive with strict batches at
one second within each environment. Other contrasts are descriptive.

After observing zero adaptive activations on Panda at one second, we added an
exploratory work comparison in [panda_work](../results/frozen/relaxation/panda_work/).
It uses the same three requests and 20 seeds, 1,000 extensions and three settings
(`original`, `strict`, `adaptive`). These 180 extra runs bring the total to 5,090.
The `--panda-work` option leaves the main tables unchanged.

## Reading the results

The [frozen export](../results/frozen/relaxation/) includes per-run IDs and
metadata, accepted events, paired comparisons, bootstrap intervals, solve
counts, convergence and the sensitivity grid. The machine and planner source
fingerprint are in `manifest.json`. The branch was modified during development,
so the base Git SHA alone cannot identify the measured implementation.
The local `results/runs/<run_id>/` contains raw paths, events and configurations.

- `solved` means the planner emitted a valid solution within the horizon.
  The anytime loop may end with status `timeout` after having found solutions.
- `summary.csv` uses strict batches for paired savings. `vs_original.csv` repeats
  the analysis against the unbatched reference. Only jointly solved pairs enter
  these medians. A positive value means lower cost than the given reference.
- `collision_checks` counts planner motion queries. It excludes direct calls
  inside simplification and validation. `shortcut_time` measures simplification
  across the initial and refinement searches, including unsuccessful attempts.
- A relaxed candidate has raw cost above the incumbent by more than 1e-9.
  A conversion is a validated strict improvement obtained from that candidate.
- `geometry_checks.csv` separately records stricter checks of the last saved
  one-second paths. Failed checks remain visible. There is no fallback to an
  earlier path. Costs and savings in the primary tables use the original
  online objective and collision resolution.
- The [audit](../scripts/check_relaxation.py) checks pair coverage, equal initial
  work-limited solutions and event deadlines. Replay compares all seven policies
  for seed 100 on held-out query 0 in the hill and piano tasks. Timings can vary.
