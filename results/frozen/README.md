# Frozen results: current milestone

All numbers below come from the executed notebooks in `notebooks/` and the
content-addressed runs in `results/runs/` (git-ignored). The notebooks contain
the full tables, anytime curves, and path figures.

## Moonwalker-2D: editable saved maps

Budget **10 s**, seeds 0–2, setups from `notebooks/01_moonwalker_cost.ipynb`,
maps loaded from `data/moonwalker/`. All three maps use the 10 × 10 domain with
start `(0.5, 0.5)` and goal `(9.5, 9.5)`. The two stock-OMPL references use
their path-length search; the Python RRT-Connect uses the true terrain
objective for accounting and shortcutting. All 18 runs on each map returned
valid paths.

### `mountain`

One hill and one circular obstacle on the direct line.

| Setup | Median objective cost | Median space length |
|---|---:|---:|
| AORRTC-i | 14.495 | 12.734 |
| AORRTC-r | 14.393 | 12.763 |
| AORRTC-rs | 13.652 | 13.230 |
| AORRTC* | 13.641 | 13.281 |
| RRT-Connect-i | 14.875 | 13.230 |
| RRT-Connect | 14.393 | 12.763 |

### `serpentine`

Four rotated anisotropic hills and five circular obstacles.

| Setup | Median objective cost | Median space length |
|---|---:|---:|
| AORRTC-i | 16.513 | 12.754 |
| AORRTC-r | 15.815 | 12.771 |
| AORRTC-rs | 14.534 | 13.724 |
| AORRTC* | 14.408 | 13.870 |
| RRT-Connect-i | 17.932 | 13.563 |
| RRT-Connect | 16.030 | 12.782 |

### `labyrinth`

Seven rotated anisotropic hills and ten circular obstacles.

| Setup | Median objective cost | Median space length |
|---|---:|---:|
| AORRTC-i | 17.317 | 12.758 |
| AORRTC-r | 16.797 | 12.817 |
| AORRTC-rs | 14.633 | 14.195 |
| AORRTC* | 14.492 | 13.568 |
| RRT-Connect-i | 18.866 | 13.759 |
| RRT-Connect | 17.289 | 12.811 |

On all three maps, the terrain-aware setups take longer space paths but
achieve lower objective cost, and AORRTC* remains slightly better than
AORRTC-rs in objective cost while using the cheap admissible filter.

### Cost-accounting work for the two bar-plot setups

Means ± sample standard deviation over three seeds. Full tables are in the
per-map `total_counts.csv` and `best_counts.csv`.

| Map | Setup | Total true `c` / integral calls | Total integral nodes | At-best true calls | At-best nodes |
|---|---|---:|---:|---:|---:|
| mountain | AORRTC-rs | 472,331 ± 3,817 | 30,228,800 ± 244,342 | 167,787 ± 166,983 | 10,737,984 ± 10,686,805 |
| mountain | AORRTC* | 55,505 ± 8,748 | 3,552,341 ± 559,866 | 20,969 ± 14,169 | 1,342,037 ± 906,789 |
| serpentine | AORRTC-rs | 150,782 ± 705 | 9,649,685 ± 45,244 | 69,862 ± 65,663 | 4,470,763 ± 4,202,305 |
| serpentine | AORRTC* | 43,676 ± 4,400 | 2,795,264 ± 281,619 | 14,455 ± 5,859 | 925,141 ± 375,007 |
| labyrinth | AORRTC-rs | 92,372 ± 808 | 5,911,531 ± 51,802 | 52,491 ± 29,447 | 3,359,168 ± 1,884,562 |
| labyrinth | AORRTC* | 38,983 ± 5,690 | 2,494,912 ± 364,175 | 19,126 ± 12,805 | 1,224,085 ± 819,531 |

`AORRTC-rs` makes no cheap-bound calls because its estimator is the exact cost,
so all of its estimator work appears in the true/integral columns. OMPL's
internal cost calls are not instrumented and are excluded from the count
tables.

## SE(2) piano cost

The three editable piano maps (`easy`, `medium`, `hard`) force two, three, and
four rotations respectively at narrow alternating passages. The cost notebook
runs the six Moonwalker setups with true rotation weight 2 and the unit-weight
metric as the admissible estimator. Per-map artifacts are in
`piano_cost_<map>/`: `quality.csv`, `anytime_weighted.png`,
`anytime_unit.png`, and `paths/`. Cost-accounting tables and bars are
intentionally not produced for this task.

The committed outputs of this notebook were generated with the reduced
development execution budget (2 s); the notebook source keeps the final 10 s
protocol. Re-run `notebooks/02_piano_cost.ipynb` for final-budget numbers.
Stock OMPL `RRTConnect` returns approximate start-tree prefixes on timeout; the
adapter rejects those because they do not reach the query, so the OMPL
references can be unsolved rather than invalid on the narrow maps.

## Panda cost

The Panda cost notebook runs all seven MotionBenchMaker scenes at query index 2
under two rotation-aware settings:

- `joint_weighted`: wrist joints weighted 2, original joint path length as the
  admissible estimator;
- `end_effector`: integrated end-effector twist with rotation weight 2 m/rad,
  endpoint pose chord as the admissible estimator.

Results are in `panda_cost_<setting>_<map>/` with quality tables and
true-objective/original-length curves. Only the integral (`end_effector`)
setting directories also contain the cost-accounting tables and bars. The
edge-cost diagnostics `panda_cost_<setting>_cost_functions.png` compare the true
cost against the original path length and the estimator; the estimator stays
below the true cost for every sampled edge.

The committed outputs of this notebook were also generated with the reduced
development execution budget (2 s); the notebook source keeps the final 10 s
protocol.

## Files

| File | Content |
|---|---|
| `moonwalker_cost_mountain/`, `moonwalker_cost_serpentine/`, `moonwalker_cost_labyrinth/` | per-map tables, terrain/planar curves, accounting bars, and per-setup 2-D/3-D path artifacts |
| `piano_cost_easy/`, `piano_cost_medium/`, `piano_cost_hard/` | per-map tables, weighted/unit curves, and path artifacts |
| `panda_cost_<setting>_<map>/` | per-setting/per-scene tables and curves; integral-setting directories add accounting tables and bars |
| `panda_cost_<setting>_cost_functions.png` | true cost versus original path length and admissible estimator |
| `aorrtc_search.gif` | one AORRTC search on a 2-D map, step by step |
| `panda_box.gif`, `panda_table_pick.gif`, `maze.gif`, `moonwalker.gif`, `piano.gif` | paths of real runs, see `experiments/aorrtc_ablation/README.md` |
| `ablation/` | ablation study on the Panda: all runs, summary and figure |
| `moonwalker_comparison/` | six planners and the planner from scratch on the three Moonwalker maps with 20 seeds: all runs and three figures, see `experiments/aorrtc_ablation/3_moonwalker.ipynb` |
