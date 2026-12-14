# Notebooks

Three executed cost experiments (Moonwalker, SE(2) piano, Panda) and two map
construction notebooks (Moonwalker and piano). Each cost notebook contains its
query set, results tables, anytime curves, and environment visualisations.
Outputs are committed so the deliverable can be read without rerunning anything.

| Notebook | Task | Required extras |
|---|---|---|
| `001_moonwalker_construct.ipynb` | Editable 10 × 10 Moonwalker map: multiple rotated anisotropic hills, obstacles, heatmap, 3-D view, and `map.json`/`2d.png`/`3d.html` bundle save | `viz3d` |
| `01_moonwalker_cost.ipynb` | Three saved 10 × 10 Moonwalker maps; six setups, 10 s runs, generic cost-time/path/accounting helpers, per-map result objects, curves, count bars, path/GIF/3-D artifacts | `ompl`, `viz3d` |
| `002_piano_construct.ipynb` | Three editable SE(2) piano maps (`easy`, `medium`, `hard`) with 2/3/4 narrow passages; map previews and `map.json`/`2d.png` bundles | — |
| `02_piano_cost.ipynb` | The three saved piano maps; six setups, true rotation weight 2, unit-weight estimator, cost-time and path artifacts | `ompl` |
| `03_panda_cost.ipynb` | All seven MotionBenchMaker Panda scenes at query index 2; two rotation-aware cost settings, six setups, cost-time curves and integral-setting cost accounting | `ompl`, `viz3d` + MBM data |

## Run

Install the kernel once:

```bash
uv sync --all-extras
uv run python -m ipykernel install --user --name planbench --display-name "planbench"
uv run python scripts/fetch_mbm.py
```

Then either open a notebook and select the **planbench** kernel, or execute one
from the command line:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=planbench notebooks/03_panda_cost.ipynb
```

To regenerate and execute all five from source:

```bash
uv run python scripts/build_notebooks.py
```

Pass notebook names to rebuild only selected ones, and set
`PLANBENCH_NOTEBOOK_BUDGET` to execute a notebook with a smaller development
budget while the written source keeps the 10 s protocol:

```bash
PLANBENCH_NOTEBOOK_BUDGET=2 uv run python scripts/build_notebooks.py 03_panda_cost.ipynb
```

The builder reuses cached runs from `results/runs/`; delete that directory to
force a full rerun. A cold Panda run takes the longest because every planner
uses the pure-Python 7-DoF collision checker. The committed `02_piano_cost` and
`03_panda_cost` outputs were produced with `PLANBENCH_NOTEBOOK_BUDGET=2` for
development; their cell source keeps the final 10 s protocol.

## Outputs

- `results/frozen/moonwalker_cost_<map>/` — per-map tables, terrain/planar
  curves, accounting bars, and per-setup path PNG/GIF/3-D artifacts.
- `results/frozen/piano_cost_<map>/` — per-map quality tables, weighted/unit
  curves, and per-setup path PNG/GIF artifacts (no accounting artifacts).
- `results/frozen/panda_cost_<setting>_<map>/` — per-setting/per-scene quality
  tables and curves; the integral (`end_effector`) directories also contain
  accounting tables and bars.
- `results/frozen/panda_cost_<setting>_cost_functions.png` — true-cost versus
  original-cost and admissible-estimator diagnostics.
- `results/frozen/README.md` — one-page numerical summary.

Notebook outputs are intentionally kept for the experiment and map-construction
notebooks.

## Notes

- `01_moonwalker_cost` loads `mountain`, `serpentine`, and `labyrinth` from
  `data/moonwalker/<name>/map.json`. Path rendering is requested from the task
  interface; `MoonwalkerTask` overrides it with the map-specific renderers.
- `001_moonwalker_construct` constructs, serializes, and visualises editable
  Moonwalker maps from rotated anisotropic hills and circular obstacles.
- `002_piano_construct` constructs the `easy`, `medium`, and `hard` piano maps
  under `data/piano/<name>/`. Alternating full-span walls have narrow gaps
  (0.85-1.0 m), narrower than the 1.2 m rectangle, so the rectangle must rotate
  at each passage: two rotations in `easy`, three in `medium`, four in `hard`.
- `02_piano_cost` uses true rotation weight 2 and the unit-weight
  configuration-space metric as the admissible estimator. The six planner
  setups match the Moonwalker experiment; cost-accounting work is omitted.
- Stock OMPL `RRTConnect` can return an approximate start-tree prefix on
  timeout; the adapter rejects it because it does not reach the query, so
  OMPL reference runs can be unsolved rather than invalid on a hard piano map.
- `03_panda_cost` uses all seven MotionBenchMaker environments at query index
  2. The default `make_mbm_task` behavior remains the original joint-space path
  length; the two experimental settings are `joint_weighted` (wrist joints
  weighted 2, original path length as estimator) and `end_effector` (integrated
  end-effector twist with rotation weight 2 m/rad, endpoint pose chord as
  estimator). Only the integral setting reports cost accounting.
- The MotionBenchMaker cylinder dimensions now follow the dataset's
  `[length, radius]` convention, so all seven scenes have valid start and goal
  configurations at the development query.
