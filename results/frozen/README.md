# Frozen results: current milestone

All numbers below come from the executed notebooks in `notebooks/` and the
content-addressed runs in `results/runs/` (git-ignored). The notebooks contain
the full tables, anytime curves, and path figures.

## Moonwalker-2D (terrain cost)

Budget 1.5 s, seeds 0–2, start `(-4, 0)`, goal `(4, 0)`.

| Variant | Planner | Objective cost (median) | Terrain cost (median) |
|---|---|---|---|
| terrain | RRT-Connect | 12.355 | 12.355 |
| terrain | AORRTC (exact patch) | **8.894** | **8.894** |
| terrain | AORRTC vanilla (`c_hat` stored) | 11.483 | 11.483 |
| planar (control) | AORRTC | 8.000 | 12.422 |

The planar AORRTC optimises horizontal distance and is therefore *worse* when
scored by surface length. The terrain-aware AORRTC pays the exact surface cost
and finds a lower surface-cost path. Vanilla AORRTC stores the planar estimate
as its cost-to-come, so its search is optimistic and converges to a much worse
surface cost.

### Cost-estimator counters (medians over 3 seeds)

| Planner | exact `c` calls | bound `c_hat` calls | integral evaluations |
|---|---|---|---|
| RRT-Connect | 54 | 0 | 3,456 |
| AORRTC (exact patch) | 18,546 | 5,141,427 | 1,186,368 |
| AORRTC vanilla | 137 | 22,583,110 | 8,768 |
| planar AORRTC (control) | 88 | 0 | 0 |

The vanilla planner spends millions of cheap bound evaluations and almost no
exact integrals; the patch spends exact integrals on promising edges and far
fewer bound evaluations. This is the expected trade-off of the exact-cost
patch.

OMPL parity on the flat map with a circular obstacle (1 s, seed 0):

| Implementation | Cost |
|---|---|
| Python RRT-Connect | 9.165 |
| Python AORRTC | 8.066 |
| OMPL RRT-Connect | 8.850 |
| OMPL AORRTC | 8.063 |

## SE(2) piano mover

Budget 1.5 s, seeds 0–2; all returned paths pass independent validation.

| Planner | Median final length | Median iterations |
|---|---|---|
| RRT-Connect (+shortcut) | 7.273 | 23 |
| AORRTC | 7.180 | 855 |

## PointMaze (Gymnasium-Robotics, `UMaze`, seed 13)

Budget 1.0 s, seeds 0–2; all returned paths valid.

| Planner | Median final length | Median iterations |
|---|---|---|
| RRT-Connect (+shortcut) | 2.647 | 12 |
| AORRTC | 2.567 | 1054 |

The animation `maze_gym_path.gif` uses Gymnasium's own MuJoCo renderer: the
green point mass is driven along the planned path.

## MotionBenchMaker Panda smoke test (`box`, index 1)

Budget 2.0 s, seed 0; valid path found by both planners (joint-space length).

| Planner | Cost | Iterations |
|---|---|---|
| RRT-Connect (+shortcut) | 4.278 | 50 |
| AORRTC | 4.278 | 51 |

This is an integration test, not a performance comparison. The 7-DoF collision
checking is pure Python, so AORRTC performs few iterations in the budget.

## Files

| File | Content |
|---|---|
| `moonwalker_anytime.png` | cost-vs-time, terrain objective |
| `moonwalker_path.png` / `.gif` | best terrain path and animation |
| `se2_anytime.png`, `se2_path.png` / `.gif` | SE(2) curves, path, motion |
| `maze_anytime.png`, `maze_path.png`, `maze_gym_path.gif` | maze curves, geometry, Gymnasium animation |
| `aorrtc_search.gif` | one AORRTC search on a 2-D map, step by step |
| `panda_box.gif`, `maze.gif`, `moonwalker.gif`, `piano.gif` | paths of real runs, see `experiments/aorrtc_ablation/README.md` |
| `ablation/` | ablation study on the Panda: all runs, summary and figure |
| `mbm_box_scene.html` | interactive 3-D Panda scene and path |
