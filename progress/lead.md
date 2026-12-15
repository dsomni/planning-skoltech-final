# Lead status — Phase 0–3

## Done

- Repo tooling: `uv`, `ruff`, `ty`, pre-commit, protocol, AGENTS.
- Core interfaces: `Space`, `Objective`, `Task`, `Planner`, `Budget`,
  `SolutionEvent`; content-addressed `RunStore`; independent path validator.
- Environments: `moonwalker-2d` (terrain + flat control), editable SE(2) piano
  maps, and the MotionBenchMaker Panda backend with all seven scenes.
- Planners: Python RRT-Connect, AORRTC with the exact-cost patch, bound-policy
  and neighbour-metric seams; OMPL oracle adapter.
- Three executed cost notebooks (Moonwalker, SE(2) piano, Panda) with tables,
  anytime curves, path figures, and map-construction notebooks for Moonwalker
  and piano. The Panda notebook uses the `table_pick` task and the integral
  end-effector-twist objective with an admissible estimator.

## Findings

- On the three saved Moonwalker maps, the terrain-aware Python setups reach
  lower median surface cost than the planar references while taking longer
  configuration-space paths. The cost-accounting difference is large:
  `AORRTC*` keeps the cheap admissible filter and makes far fewer true/integral
  calls than `AORRTC-rs`. The count tables and bars in notebook 01 separate the
  whole-budget and final-best windows; the exact per-map numbers are in
  `results/frozen/README.md` and the frozen result directories.
- Python AORRTC matches OMPL AORRTC on the flat+obstacle parity task
  (8.096 vs 8.094).
- Parent resampling in the AORRTC port originally created unvalidated rewired
  edges; fixed by checking motion validity for every cheaper parent. This was
  caught by independent validation on SE(2).
- A piano experiment exposed a shortcutting truncation when the time budget
  expired inside greedy vertex reduction; the simplifier now keeps the
  untouched suffix and a regression test preserves the endpoint.
- Stock OMPL RRTConnect returns an approximate start-tree prefix on timeout.
  The adapter treats a path that does not reach the query as a timeout; the
  Panda development query was moved to index 2 to avoid OMPL AORRTC's
  zero-length simplification case at `table_pick` index 1.
- The piano task was redesigned from single-route corridors to the `slalom`
  map with competing door and bypass routes, so unit-weight and rotation-weighted
  objectives select different homotopy classes. The piano notebook keeps the
  stock OMPL `AORRTC-i` reference on the door route by passing a piano-only
  `validity_resolution=1e-3`; `AORRTC-r` is left as the published accounting
  variant and is not a clean unit-metric baseline.
- The named variants are explicit classes (`AORRTC-i`, `AORRTC-r`, `AORRTC-rs`,
  `AORRTC*`, plus `RRT-Connect-i`/`RRT-Connect` references); `RunStats` records
  `edge_cost_calls`, `edge_bound_calls`, and `integral_evals`, and each
  `SolutionEvent` snapshots those counters for the final-best window. The
  notebook experiments use `AORRTC-i` as the stock-OMPL path-length reference;
  `RRT-Connect-i` remains available in the adapter API but is not part of the
  notebook experiments.
- The Panda experiment was reduced to the single `table_pick` task with the
  end-effector objective only; result names no longer include the cost-setting
  name, and the old seven-scene/two-setting artifacts were removed. The final
  Panda comparison runs the four AORRTC variants at a 12 s budget, with both
  RRT-Connect references removed; the `AORRTC-i` single event is still shown as
  a star at the budget line when OMPL overruns the wall-clock limit.
- Merged the other member's AORRTC study into the shared layout: notebooks
  `04`–`06`, frozen outputs under `results/frozen/`, support code under
  `src/planbench/viz/aorrtc_ablation/`, and `sampler`/`resample` switches on the
  shared AORRTC with defaults that reproduce the existing planner. The cost
  experiments and their artifacts are unchanged.

## Next (Phase 4)

- Bound relaxation (`FixedRelaxation`, `StagnationRelaxation`) and
  neighbour-metric sweeps on the moonwalker and SE(2) tasks.
- Clearance objective on a 2-D obstacle task; report `(L, R)` pairs.
- 20+ seeds, held-out queries, Clopper-Pearson solve rates and bootstrap CIs.
- Extend the single-task Panda end-effector comparison to more scenes and seeds.
