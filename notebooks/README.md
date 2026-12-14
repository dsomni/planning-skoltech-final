# Notebooks

Three executed cost experiments (Moonwalker, SE(2) piano, Panda) and two map
construction notebooks (Moonwalker and piano). Each cost notebook contains its
query set, results tables, anytime curves, and environment visualisations.
Outputs are committed so the deliverable can be read without rerunning anything.

| Notebook | Task | Required extras |
|---|---|---|
| `001_moonwalker_construct.ipynb` | Three editable 10 × 10 Moonwalker maps, generated and saved sequentially: multiple rotated anisotropic hills, obstacles, heatmap, 3-D view, and `map.json`/`2d.png`/`3d.html` bundle save | `viz3d` |
| `01_moonwalker_cost.ipynb` | Three saved 10 × 10 Moonwalker maps; five setups, 10 s runs, generic cost-time/path/accounting helpers, per-map result objects, curves, count bars, path/GIF/3-D artifacts | `ompl`, `viz3d` |
| `002_piano_construct.ipynb` | The editable SE(2) piano map (`slalom`) with short door routes and a longer bypass route; map previews and `map.json`/`2d.png` bundles | — |
| `02_piano_cost.ipynb` | The saved `slalom` piano map; five setups, true rotation weight 6, unit-weight estimator, piano-only OMPL validity resolution, cost-time and path artifacts | `ompl` |
| `03_panda_cost.ipynb` | One MotionBenchMaker Panda task (`table_pick`) at query index 2; end-effector cost, four AORRTC setups, 12 s runs, cost-time curves, cost accounting and path videos | `ompl`, `viz3d` + MBM data |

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
uses the pure-Python 7-DoF collision checker. The committed cost notebooks use
their full protocol budgets: 10 s for Moonwalker and piano, 12 s for Panda.

## Outputs

- `results/frozen/moonwalker_cost_<map>/` — per-map tables, terrain/planar
  curves, accounting bars, and per-setup path PNG/GIF/3-D artifacts.
- `results/frozen/piano_cost_slalom/` — quality table, weighted/unit curves,
  and per-setup path PNG/GIF artifacts (no accounting artifacts).
- `results/frozen/panda_cost_table_pick/` — quality tables, end-effector/original
  curves, cost-accounting tables and bars, and per-setup `paths/*.mp4` videos.
- `results/frozen/panda_cost_table_pick_cost_functions.png` — true-cost versus
  original-cost and admissible-estimator diagnostics.
- `results/frozen/README.md` — one-page numerical summary.

Notebook outputs are intentionally kept for the experiment and map-construction
notebooks.

## Notes

- `01_moonwalker_cost` loads `mountain`, `serpentine`, and `labyrinth` from
  `data/moonwalker/<name>/map.json`. Path rendering is requested from the task
  interface; `MoonwalkerTask` overrides it with the map-specific renderers.
- `001_moonwalker_construct` constructs, previews, and saves all three editable
  Moonwalker maps (`labyrinth`, `mountain`, `serpentine`) sequentially from
  rotated anisotropic hills and circular obstacles.
- `002_piano_construct` constructs the `slalom` piano map under
  `data/piano/slalom/`. The map has a short narrow-door route that requires
  rotation and a longer horizontal bypass around the wall ends. The two
  homotopy classes make the unit-weight objective prefer the door and the
  heavier rotation objective prefer the bypass.
- `02_piano_cost` uses true rotation weight 6 and the unit-weight
  configuration-space metric as the admissible estimator. The five planner
  setups match the Moonwalker experiment; cost-accounting work is omitted.
  `AORRTC-i` is passed `validity_resolution=1e-3` only here, because the
  adapter default `1e-4` starves OMPL's search on the narrow door.
- `03_panda_cost` uses a single MotionBenchMaker environment, `table_pick`, at
  query index 2 with the end-effector objective: integrated end-effector twist
  with rotation weight 2 m/rad and the endpoint pose chord as the admissible
  estimator. It runs only the four AORRTC variants. The default
  `make_mbm_task` behavior remains the original joint-space path length.
  `AORRTC-i` is shown as a single-event star at the budget line even when OMPL's
  recorded solution event overruns the wall-clock budget. Per-setup MuJoCo path
  videos are rendered from the stored runs (best run per setup) and saved under
  `paths/`; this renderer is specific to `table_pick`. Video rendering needs
  MuJoCo and an ffmpeg binary.
- The MotionBenchMaker cylinder dimensions now follow the dataset's
  `[length, radius]` convention, so all seven scenes have valid start and goal
  configurations at the development query.
