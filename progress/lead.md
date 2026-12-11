# Lead status — Phase 0–3

## Done

- Repo tooling: `uv`, `ruff`, `ty`, pre-commit, protocol, AGENTS.
- Core interfaces: `Space`, `Objective`, `Task`, `Planner`, `Budget`,
  `SolutionEvent`; content-addressed `RunStore`; independent path validator.
- Environments: `moonwalker-2d` (terrain + flat control), SE(2) L-corridor,
  PointMaze fixed seed, MotionBenchMaker Panda (`box`, index 1).
- Planners: Python RRT-Connect, AORRTC with the exact-cost patch, bound-policy
  and neighbour-metric seams; OMPL oracle adapter.
- Four executed notebooks with tables, anytime curves, path figures and
  animations; Gymnasium's own MuJoCo renderer used for the maze GIF.

## Findings

- Terrain-aware AORRTC reaches median surface cost 8.89 vs 11.48 for the
  vanilla pseudocode and 12.42 for the planar control on the same hill; the
  planar planner is better only in its own metric (8.00).
- The exact-cost patch changes the estimator usage dramatically: vanilla makes
  ~22.6 M bound (`c_hat`) calls and 137 exact (`c`) calls, while the patch makes
  ~5.1 M bound calls and 18.5 k exact calls (medians over 3 seeds).
- Python AORRTC matches OMPL AORRTC on the flat+obstacle parity task
  (8.066 vs 8.064).
- Parent resampling in the AORRTC port originally created unvalidated rewired
  edges; fixed by checking motion validity for every cheaper parent. This was
  caught by independent validation on SE(2) and the maze.
- `AORRTCVanilla` and `AORRTCTerrain` are now explicit classes; `RunStats`
  records `edge_cost_calls`, `edge_bound_calls`, and `integral_evals` so the
  cost-estimator comparison is reproducible.

## Next (Phase 4)

- Bound relaxation (`FixedRelaxation`, `StagnationRelaxation`) and
  neighbour-metric sweeps on the moonwalker and SE(2) tasks.
- Clearance objective on a 2-D obstacle task; report `(L, R)` pairs.
- 20+ seeds, held-out queries, Clopper-Pearson solve rates and bootstrap CIs.
- Only then consider a 7-DoF comparison beyond the smoke test.
