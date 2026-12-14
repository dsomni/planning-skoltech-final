# Lead status — Phase 0–3

## Done

- Repo tooling: `uv`, `ruff`, `ty`, pre-commit, protocol, AGENTS.
- Core interfaces: `Space`, `Objective`, `Task`, `Planner`, `Budget`,
  `SolutionEvent`; content-addressed `RunStore`; independent path validator.
- Environments: `moonwalker-2d` (terrain + flat control), SE(2) L-corridor,
  PointMaze fixed seed, MotionBenchMaker Panda (`box`, index 1).
- Planners: Python RRT-Connect, AORRTC with the exact-cost patch, bound-policy
  and neighbour-metric seams; OMPL oracle adapter.
- Four executed experiment notebooks with tables, anytime curves, path figures
  and animations, plus the Moonwalker map-construction notebook and the 3-D
  path-projection test notebook; Gymnasium's own MuJoCo renderer is used for the
  maze GIF.

## Findings

- The two saved maps show the same terrain-accounting story. On
  `1-3-separate`, `AORRTC*` reaches median surface cost 13.725 versus 13.739 for
  `AORRTC-rs`; on `2-2-merged` it is 13.853 versus 13.894. Stock OMPL AORRTC
  (`AORRTC-i`) is reported invalid on `2-2-merged` because its direct line is
  obstacle free and OMPL 2.0.3 hits the zero-length simplification degeneration.
- The accounting difference is large. On `1-3-separate`, `AORRTC-rs` makes
  ~467 k true/integral calls over 10 s (~223 k up to the final best) while
  `AORRTC*` makes ~61 k (~32 k up to final best). On `2-2-merged` the comparable
  values are ~278 k (~83 k) versus ~57 k (~18 k). The count tables and bars in
  notebook 01 separate the two windows.
- Python AORRTC matches OMPL AORRTC on the flat+obstacle parity task
  (8.096 vs 8.094).
- Parent resampling in the AORRTC port originally created unvalidated rewired
  edges; fixed by checking motion validity for every cheaper parent. This was
  caught by independent validation on SE(2) and the maze.
- The named variants are explicit classes (`AORRTC-i`, `AORRTC-r`, `AORRTC-rs`,
  `AORRTC*`, plus `RRT-Connect-i`/`RRT-Connect` references); `RunStats` records
  `edge_cost_calls`, `edge_bound_calls`, and `integral_evals`, and each
  `SolutionEvent` snapshots those counters for the final-best window.

## Next (Phase 4)

- Bound relaxation (`FixedRelaxation`, `StagnationRelaxation`) and
  neighbour-metric sweeps on the moonwalker and SE(2) tasks.
- Clearance objective on a 2-D obstacle task; report `(L, R)` pairs.
- 20+ seeds, held-out queries, Clopper-Pearson solve rates and bootstrap CIs.
- Only then consider a 7-DoF comparison beyond the smoke test.
