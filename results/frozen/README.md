# Frozen results: current milestone

All numbers below come from the executed notebooks in `notebooks/` and the
content-addressed runs in `results/runs/` (git-ignored). The three cost
notebooks (01–03) were run again on 2026-12-18 with the CONNECT fix and 20
seeds; the numbers of the final paper are in [`connect_fix/`](connect_fix/). The notebooks contain
the full tables, anytime curves, and path figures.

## Moonwalker-2D: editable saved maps

Budget **10 s**, seeds 0–19, setups from `notebooks/01_moonwalker_cost.ipynb`,
maps loaded from `data/moonwalker/`. All three maps use the 10 × 10 domain with
start `(0.5, 0.5)` and goal `(9.5, 9.5)`. The stock-OMPL `AORRTC-i` reference
uses its path-length search; the Python RRT-Connect uses the true terrain
objective for accounting and shortcutting. All 100 runs on each map returned
valid paths.

### `mountain`

One hill and one circular obstacle on the direct line.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                14.494 |              12.735 |
| AORRTC-r      |                13.687 |              13.286 |
| AORRTC-rs     |                13.655 |              13.254 |
| AORRTC\*      |                13.640 |              13.274 |
| RRT-Connect   |                14.406 |              12.762 |

### `serpentine`

Four rotated anisotropic hills and five circular obstacles.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                16.513 |              12.755 |
| AORRTC-r      |                14.460 |              13.988 |
| AORRTC-rs     |                14.521 |              13.808 |
| AORRTC\*      |                14.412 |              13.893 |
| RRT-Connect   |                16.448 |              12.783 |

### `labyrinth`

Seven rotated anisotropic hills and ten circular obstacles.

| Setup         | Median objective cost | Median space length |
| ------------- | --------------------: | ------------------: |
| AORRTC-i      |                17.315 |              12.758 |
| AORRTC-r      |                14.654 |              13.559 |
| AORRTC-rs     |                14.677 |              13.937 |
| AORRTC\*      |                14.486 |              13.614 |
| RRT-Connect   |                17.250 |              12.810 |

On all three maps, the terrain-aware setups take longer space paths but
achieve lower objective cost, and AORRTC\* has the lowest median, ahead of
AORRTC-rs while using the cheap admissible filter. With the CONNECT fix,
AORRTC-r is close behind; before the fix it often stopped improving.

### Cost-accounting work for the two bar-plot setups

Means ± sample standard deviation over 20 seeds. Full tables are in the
per-map `total_counts.csv` and `best_counts.csv`.

| Map | Setup | Total true `c` / integral calls | Total integral nodes | At-best true calls | At-best nodes |
|---|---|---:|---:|---:|---:|
| mountain | AORRTC-rs | 300,622 ± 4,371 | 19,239,462 ± 279,756 | 127,027 ± 66,597 | 8,129,347 ± 4,262,171 |
| mountain | AORRTC\* | 44,623 ± 6,477 | 2,855,875 ± 414,505 | 21,216 ± 13,613 | 1,357,827 ± 871,246 |
| serpentine | AORRTC-rs | 102,741 ± 2,145 | 6,575,053 ± 137,302 | 62,090 ± 23,425 | 3,973,328 ± 1,499,159 |
| serpentine | AORRTC\* | 35,737 ± 3,236 | 2,287,168 ± 207,112 | 18,794 ± 8,748 | 1,202,835 ± 559,864 |
| labyrinth | AORRTC-rs | 63,548 ± 1,321 | 4,066,710 ± 84,598 | 38,959 ± 14,302 | 2,492,998 ± 915,282 |
| labyrinth | AORRTC\* | 31,203 ± 2,305 | 1,996,954 ± 147,541 | 22,430 ± 8,236 | 1,435,488 ± 527,113 |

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

Median final true-objective cost (20 seeds, 10 s):

| Map      | AORRTC\* | AORRTC-rs | AORRTC-r | AORRTC-i |
| -------- | -------: | --------: | -------: | -------: |
| `slalom` |   11.402 |    11.341 |   12.865 |   13.740 |

The correct-accounting `AORRTC*` and `AORRTC-rs` agree at the bypass cost.
`AORRTC-i` reaches the path-length door route, which is suboptimal under
the rotation-weighted objective. `AORRTC-r` is left as the published
accounting variant (`c_hat` stored, complete paths scored with the true
objective); its median true cost is about 13% higher, and it is not used as a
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

Median final end-effector cost (20 seeds, 12 s, query index 2):

| Setup | Median objective cost | Median original joint length |
|---|---:|---:|
| AORRTC-i | 7.107 | 4.123 |
| AORRTC-r | 6.118 | 4.509 |
| AORRTC-rs | 7.078 | 4.076 |
| AORRTC* | 6.084 | 4.376 |

`AORRTC-rs` and `AORRTC-i` take the shortest median joint paths but pay the
highest end-effector costs; `AORRTC*` and `AORRTC-r` trade a longer joint path
for a lower end-effector cost.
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
| `connect_fix/` | all results of the final paper, after the CONNECT fix (`scripts/rerun_connect_fix.py`) |

## Cost-bound study on the shared tasks

The [combined export](07_bound_relaxation/) contains the run and event
tables, final reference trajectories, geometric checks, and comparisons
against both strict controls. Map-specific outputs follow the same naming
convention as the cost notebooks. See the [report](../../report/relaxation_duvan/report.pdf)
and [reproduction guide](../../experiments/README.md).
