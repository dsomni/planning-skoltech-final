# Bidirectional Dense Path Seeding — experiment add-on

This add-on targets the public `main` API of `dsomni/planning-skoltech-final`.
It contains new files only; original AORRTC, its default parameters, objective,
nearest-neighbour and collision checker are not edited. No upstream commit or
push has been made. The full upstream repository could not be downloaded in
ChatGPT's execution environment; the archive is an overlay, not a full clone.

## Install in your existing local clone

From the repository root, unzip the archive **without overwriting** existing
files, then run:

```bash
uv sync
uv run python scripts/fetch_mbm.py  # if Panda data is missing
uv run pytest -q tests/test_aorrtc_dense_seed.py
uv run python scripts/benchmark_dense_seed.py --list
```

If you do not already have a clone:

```bash
git clone https://github.com/dsomni/planning-skoltech-final.git
cd planning-skoltech-final
# unzip -n /absolute/path/to/planbench_dense_seed.zip
```

Use a new branch (e.g. `git switch -c exp/bidirectional-dense-seed`) or your
existing experiment branch. No changes need to be committed until the results
are accepted. Existing local changes and the older seeded implementation are
not overwritten by this overlay.

## Smoke test

```bash
uv run python scripts/benchmark_dense_seed.py --seeds 2 --work 300 --modes fresh half_sparse bi_eta --output results/dense_seed_smoke
```

## Full comparison

```bash
uv run python scripts/benchmark_dense_seed.py --seeds 20 --work 3000 --output results/dense_seed_work
uv run python scripts/benchmark_dense_seed.py --seeds 20 --seconds 5 --output results/dense_seed_time
```

Work is the upstream number of extension attempts, not an equal CPU budget;
seeding checks/cost evaluations are recorded separately and charged to elapsed
wall time. Use both protocols before selecting a winner. Defaults: all saved
Moonwalker and SE(2) maps, all seven Panda scene categories at index 2, strict
bound, exact objective, range 0.5. SE(2) uses unit rotation weight by default
(use `--rotation-weight 2` for the upstream weighted-cost notebook). Panda
uses joint-space path length. `--panda-indices 1 2 3` adds more queries per
category. `--env panda --task-filter box bookshelf_small` restricts the suite.
If a task fails preflight, select a valid index or filter explicitly; it will
not silently be dropped. A run with 13 tasks, 5 modes and 20 seeds yields 1300
trials per protocol. Results are saved incrementally; pick a new output folder
for a rerun.

The public main source exposes Moonwalker, SE(2) and Panda. Your local `umaze`
fixtures and exact `se2-2.00m` etc. configurations were not accessible, so the
script does not pretend to reproduce those tasks. To include those exact tasks,
create `local_seed_tasks.py` in the repository root, exporting
`TASKS = [(label, zero_argument_task_factory, extension_range), ...]` with
factories from your existing experiment. Run `--extra-tasks local_seed_tasks`
(with `--env` and no values before the next option to select only custom tasks).
The `half_sparse` mode is this add-on's reconstruction of half-path seeding;
it may not be byte-for-byte identical to your earlier seeded implementation.

Default modes: `fresh` (unmodified AORRTC), `half_sparse`, `half_eta`, `bi_eta`,
`bi_eta2`. Optional ablations: `bi_sparse`, `bi_eta4`. In a follow-up validation
choose a new seed range, e.g. `--seed-start 100 --seeds 30`, and freeze the
selected variant before inspecting results.

## Implementation

`AORRTCDenseSeed` inherits the original anytime loop, initial search, sampler,
metric, extension, connect and simplifier. For bounded restarts it builds two
rooted chains from the current incumbent. Each chain is cut at the first
invalid/non-promising subedge; exact costs are recomputed. The new bounded
search loop mirrors upstream and keeps the original return tolerance. The
inherited anytime loop accepts only strict incumbent improvements. In bi mode
both chains can span nearly all of the incumbent (opposite roots excluded).
The configuration space's own interpolation is used, including wrapped SE(2)
angles. Each seeded subedge is independently checked, since the upstream
checker is discretized. The new planner has no proven asymptotic optimality
claim. It assumes the same reversible geometric problems as the original.

## What to send back

For each output folder: `config.json`, `runs.csv`, `summary.csv`, and optionally
`events.jsonl` (full solution histories, including paths). The benchmark checks
all emitted paths outside timed search, discards events emitted after a time
limit, reports success counts separately from paired solved-only cost savings,
and computes a 95% paired bootstrap CI of the median saving. Positive saving is
better. CI values are descriptive, unadjusted for multiple comparisons. Do
not select a variant from tuning data and present that as independent evidence.
The script does not use a result cache.

Before pushing, require zero invalid paths, no material success-rate regression,
positive paired savings on held-out tasks/seeds, and no systematic wall-clock
regression. Review `git diff` and add only the intended files. For the report,
state that initial search is unchanged and compare the entire anytime trace;
no theoretical optimality guarantee for the modified planner is asserted.

## Verification status

The new Python files were compiled and isolated seeding logic was exercised
against a small interface mock in ChatGPT's environment. Full project tests
and Panda/SE(2) benchmarks must be run in the actual local clone. No measured
performance of the real project is claimed here.
