# Frozen results: current milestone

All numbers below come from the executed notebooks in `notebooks/` and the
content-addressed runs in `results/runs/` (git-ignored). The notebooks contain
the full tables, anytime curves, and path figures.

## Moonwalker-2D: editable saved maps

Budget **10 s**, seeds 0–2, setups from `notebooks/01_moonwalker.ipynb`, maps
loaded from `data/moonwalker/`. Both maps use the 10 × 10 domain with start
`(0.5, 0.5)` and goal `(9.5, 9.5)`. The two stock-OMPL references use their
path-length search; the Python RRT-Connect uses the true terrain objective for
accounting and shortcutting.

### `1-3-separate`

One broad hill and three circular obstacles. All 18 runs returned valid paths.

| Setup | Median surface cost | Median planar length |
|---|---:|---:|
| AORRTC-i | 14.986 | 12.734 |
| AORRTC-r | 14.819 | 12.771 |
| AORRTC-rs | 13.739 | 13.378 |
| AORRTC* | **13.725** | 13.391 |
| RRT-Connect-i | 15.100 | 12.922 |
| RRT-Connect | 14.853 | 12.763 |

### `2-2-merged`

Two rotated anisotropic hills and two circular obstacles. All runs are valid
except AORRTC-i: the direct start-goal line is collision free, so OMPL 2.0.3's
AORRTC falls into its known zero-length simplification degeneracy (3/3 runs
invalid). The setup remains in the quality table as a failed condition.

| Setup | Median surface cost | Median planar length |
|---|---:|---:|
| AORRTC-i | — | — |
| AORRTC-r | 15.712 | 12.729 |
| AORRTC-rs | 13.894 | 13.387 |
| AORRTC* | **13.853** | 13.514 |
| RRT-Connect-i | 15.721 | 12.756 |
| RRT-Connect | 15.746 | 12.728 |

In both maps, the terrain-aware setups use longer planar paths but achieve
lower surface cost. AORRTC* remains slightly better than AORRTC-rs in surface
cost while using the cheap admissible filter.

### Cost-accounting work for the two bar-plot setups

Means ± sample standard deviation over three seeds. Full tables are in the
per-map `total_counts.csv` and `best_counts.csv`.

| Map | Setup | Total true `c` / integral calls | Total integral nodes | At-best true calls | At-best nodes |
|---|---|---:|---:|---:|---:|
| 1-3-separate | AORRTC-rs | 466,804 ± 1,768 | 29,875,029 ± 113,152 | 223,637 ± 52,582 | 14,312,341 ± 3,365,250 |
| 1-3-separate | AORRTC* | 61,123 ± 2,718 | 3,911,851 ± 173,954 | 31,980 ± 8,676 | 2,046,720 ± 555,272 |
| 2-2-merged | AORRTC-rs | 277,544 ± 3,429 | 17,762,155 ± 219,602 | 83,484 ± 74,013 | 5,342,336 ± 4,736,724 |
| 2-2-merged | AORRTC* | 57,284 ± 1,630 | 3,666,197 ± 104,343 | 18,465 ± 2,691 | 1,181,781 ± 172,222 |

`AORRTC-rs` makes no cheap-bound calls because its estimator is the exact cost,
so all of its estimator work appears in the true/integral columns. OMPL's
internal cost calls are not instrumented; the `2-2-merged` AORRTC-i row has
only final-path scoring and is excluded from the count tables.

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
| `moonwalker_1-3-separate/`, `moonwalker_2-2-merged/` | per-map tables, terrain/planar curves, accounting bars, and per-setup 2-D/3-D path artifacts |
| `se2_anytime.png`, `se2_path.png` / `.gif` | SE(2) curves, path, motion |
| `maze_anytime.png`, `maze_path.png`, `maze_gym_path.gif` | maze curves, geometry, Gymnasium animation |
| `aorrtc_search.gif` | one AORRTC search on a 2-D map, step by step |
| `panda_box.gif`, `maze.gif`, `moonwalker.gif`, `piano.gif` | paths of real runs, see `experiments/aorrtc_ablation/README.md` |
| `ablation/` | ablation study on the Panda: all runs, summary and figure |
| `mbm_box_scene.html` | interactive 3-D Panda scene and path |
