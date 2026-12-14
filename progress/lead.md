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
  and piano. The Panda notebook compares a weighted-joint objective and an
  integral end-effector-twist objective, each with an admissible estimator.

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
- The hard piano map exposed a shortcutting truncation when the time budget
  expired inside greedy vertex reduction; the simplifier now keeps the
  untouched suffix and a regression test preserves the endpoint.
- Stock OMPL RRTConnect returns an approximate start-tree prefix on timeout.
  The adapter treats a path that does not reach the query as a timeout; the
  hard piano maps also trigger OMPL AORRTC's zero-length simplification case at
  some queries, so the Panda development query was moved to index 2.
- The named variants are explicit classes (`AORRTC-i`, `AORRTC-r`, `AORRTC-rs`,
  `AORRTC*`, plus `RRT-Connect-i`/`RRT-Connect` references); `RunStats` records
  `edge_cost_calls`, `edge_bound_calls`, and `integral_evals`, and each
  `SolutionEvent` snapshots those counters for the final-best window.

## Next (Phase 4)

- Bound relaxation (`FixedRelaxation`, `StagnationRelaxation`) and
  neighbour-metric sweeps on the moonwalker and SE(2) tasks.
- Clearance objective on a 2-D obstacle task; report `(L, R)` pairs.
- 20+ seeds, held-out queries, Clopper-Pearson solve rates and bootstrap CIs.
- Scale the seven-scene Panda cost comparison beyond development query 1.
