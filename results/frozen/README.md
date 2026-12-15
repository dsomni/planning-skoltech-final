# Frozen results: current milestone

All numbers below come from the executed notebooks in `notebooks/` and the
content-addressed runs in `results/runs/` (git-ignored). The notebooks contain
the full tables, anytime curves, and path figures.

## Moonwalker-2D: editable saved maps

Budget **10 s**, seeds 0–2, setups from `notebooks/01_moonwalker_cost.ipynb`,
maps loaded from `data/moonwalker/`. All three maps use the 10 × 10 domain with
start `(0.5, 0.5)` and goal `(9.5, 9.5)`. The stock-OMPL `AORRTC-i` reference
uses its path-length search; the Python RRT-Connect uses the true terrain
objective for accounting and shortcutting. All 15 runs on each map returned
valid paths.

### `mountain`

One hill and one circular obstacle on the direct line.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                14.495 |              12.734 |
| AORRTC-r      |                14.393 |              12.763 |
| AORRTC-rs     |                13.652 |              13.230 |
| AORRTC\*      |                13.641 |              13.281 |
| RRT-Connect   |                14.393 |              12.763 |

### `serpentine`

Four rotated anisotropic hills and five circular obstacles.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                16.513 |              12.754 |
| AORRTC-r      |                15.815 |              12.771 |
| AORRTC-rs     |                14.534 |              13.724 |
| AORRTC\*      |                14.408 |              13.870 |
| RRT-Connect   |                16.030 |              12.782 |

### `labyrinth`

Seven rotated anisotropic hills and ten circular obstacles.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                17.317 |              12.758 |
| AORRTC-r      |                16.797 |              12.817 |
| AORRTC-rs     |                14.633 |              14.195 |
| AORRTC\*      |                14.492 |              13.568 |
| RRT-Connect   |                17.289 |              12.811 |

On all three maps, the terrain-aware setups take longer space paths but
achieve lower objective cost, and AORRTC\* remains slightly better than
AORRTC-rs in objective cost while using the cheap admissible filter.

### Cost-accounting work for the two bar-plot setups

Means ± sample standard deviation over three seeds. Full tables are in the
per-map `total_counts.csv` and `best_counts.csv`.

| Map        | Setup     | Total true `c` / integral calls | Total integral nodes | At-best true calls |           At-best nodes |
| ---------- | --------- | ------------------------------: | -------------------: | -----------------: | ----------------------: |
| mountain   | AORRTC-rs |                 472,331 ± 3,817 | 30,228,800 ± 244,342 |  167,787 ± 166,983 | 10,737,984 ± 10,686,805 |
| mountain   | AORRTC\*  |                  55,505 ± 8,748 |  3,552,341 ± 559,866 |    20,969 ± 14,169 |     1,342,037 ± 906,789 |
| serpentine | AORRTC-rs |                   150,782 ± 705 |   9,649,685 ± 45,244 |    69,862 ± 65,663 |   4,470,763 ± 4,202,305 |
| serpentine | AORRTC\*  |                  43,676 ± 4,400 |  2,795,264 ± 281,619 |     14,455 ± 5,859 |       925,141 ± 375,007 |
| labyrinth  | AORRTC-rs |                    92,372 ± 808 |   5,911,531 ± 51,802 |    52,491 ± 29,447 |   3,359,168 ± 1,884,562 |
| labyrinth  | AORRTC\*  |                  38,983 ± 5,690 |  2,494,912 ± 364,175 |    19,126 ± 12,805 |     1,224,085 ± 819,531 |

`AORRTC-rs` makes no cheap-bound calls because its estimator is the exact cost,
so all of its estimator work appears in the true/integral columns. OMPL's
internal cost calls are not instrumented and are excluded from the count
tables.

## SE(2) piano cost

The editable `slalom` piano map contains a short narrow-door route that
requires rotation and a longer horizontal bypass around the wall ends. The cost
notebook runs the six Moonwalker setups with true rotation weight 6 and the
unit-weight metric as the admissible estimator. Artifacts are in
`piano_cost_slalom/`: `quality.csv`, `anytime_weighted.png`,
`anytime_unit.png`, and `paths/`. Cost-accounting tables and bars are
intentionally not produced for this task. The committed outputs use the full
10 s protocol. `AORRTC-i` uses the piano-only `validity_resolution=1e-3`; the
adapter default `1e-4` starves OMPL's search on the narrow door.

Median final true-objective cost (three seeds, 10 s):

| Map      | AORRTC\* | AORRTC-rs | AORRTC-r | AORRTC-i |
| -------- | -------: | --------: | -------: | -------: |
| `slalom` |   11.259 |    11.243 |   16.156 |   13.364 |

The correct-accounting `AORRTC*` and `AORRTC-rs` agree at the bypass cost.
`AORRTC-i` now reaches the path-length door route, which is suboptimal under
the rotation-weighted objective. `AORRTC-r` is left as the published
accounting variant (`c_hat` stored, complete paths scored with the true
objective); it ends on the bypass with a higher true cost and is not used as a
clean unit-metric baseline.

Stock OMPL `RRTConnect` returns approximate start-tree prefixes on timeout; the
adapter rejects those because they do not reach the query, so the OMPL
references can be unsolved rather than invalid.

## Panda cost

The Panda cost notebook runs the single `table_pick` MotionBenchMaker scene at
query index 2 with the end-effector objective: integrated end-effector twist
with rotation weight 2 m/rad and the endpoint pose chord as its admissible
estimator. The original joint path length is displayed for reference. Only the
four AORRTC variants are run.

Results are in `panda_cost_table_pick/` with quality tables,
end-effector/original-length curves, cost-accounting tables and bars, and
per-setup path videos in `paths/<setup>.mp4`. The videos use the best stored
run of each setup and are rendered from the stored solution events without
replaying a planner. The edge-cost diagnostic
`panda_cost_table_pick_cost_functions.png` compares the true cost against the
original path length and the estimator; the estimator stays below the true cost
for every sampled edge.

Median final end-effector cost (three seeds, 12 s, query index 2):

| Setup | Median objective cost | Median original joint length |
|---|---:|---:|
| AORRTC-i | 7.066 | 4.078 |
| AORRTC-r | 6.116 | 4.707 |
| AORRTC-rs | 7.357 | 4.091 |
| AORRTC* | 6.087 | 4.679 |

`AORRTC-i` takes the shortest median joint path but pays a higher end-effector
cost; `AORRTC*` trades a longer joint path for a lower end-effector cost.
`AORRTC-i` is displayed as a single-event star at the budget line in the
cost-time plots even when OMPL's recorded event overruns the wall-clock budget.
The committed outputs use the 12 s protocol.

## AORRTC study

The AORRTC study consists of `notebooks/04_aorrtc_understanding.ipynb`,
`notebooks/05_panda_ablation.ipynb` and
`notebooks/06_moonwalker_comparison.ipynb`; see
[`docs/aorrtc_study.md`](../../docs/aorrtc_study.md) and
[`progress/wasupol.md`](../../progress/wasupol.md). Notebook 04 is a
study-local explanation; Notebooks 05 and 06 use the shared
`planbench.planners.AORRTC` with its `sampler` and `resample` parameters.

- `panda_ablation/` — the Panda ablation: `runs.csv`, `summary.csv` and
  `ablation.png`. The saved experiment cache is generated by Notebook 05 and is
  git-ignored.
- `moonwalker_comparison/` — the 20-seed comparison on the latest
  `mountain`, `serpentine` and `labyrinth` maps: `runs.csv`,
  `convergence.png`, `convergence_from_scratch.png` and `paths.png`.
- `aorrtc_understanding/` — the animations referenced by the study notebooks.

## Files

| File                                                                                     | Content                                                                                              |
| ---------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `moonwalker_cost_mountain/`, `moonwalker_cost_serpentine/`, `moonwalker_cost_labyrinth/` | per-map tables, terrain/planar curves, accounting bars, and per-setup 2-D/3-D path artifacts         |
| `piano_cost_slalom/`                                                                     | tables, weighted/unit curves, and path artifacts                                                     |
| `panda_cost_table_pick/`                                                                 | quality tables, end-effector/original curves, cost-accounting tables and bars, and path videos      |
| `panda_cost_table_pick_cost_functions.png`                                               | true cost versus original path length and admissible estimator                                       |
| `panda_ablation/` | Panda ablation: runs, summary and figure |
| `moonwalker_comparison/` | 20-seed moonwalker comparison on the latest maps |
| `aorrtc_understanding/` | animations of the AORRTC study notebooks |

## Cost-bound study on the shared tasks

The [combined export](07_bound_relaxation/) contains the run and event
tables, final reference trajectories, geometric checks, and comparisons
against both strict controls. Map-specific outputs follow the same naming
convention as the cost notebooks. See the [report](../../report/relaxation_duvan/report.pdf)
and [reproduction guide](../../experiments/README.md).
