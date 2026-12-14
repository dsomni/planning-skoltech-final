# Notebooks

Four executed experiment notebooks, one per task, plus a Moonwalker map
construction notebook and a small 3-D path-projection test notebook. Each
experiment notebook contains its query definition, results table, anytime curve,
and path visualisation. Outputs are committed so the deliverable can be read
without rerunning anything.

| Notebook | Task | Required extras |
|---|---|---|
| `001_moonwalker_construct.ipynb` | Editable 10 × 10 Moonwalker map: multiple rotated anisotropic hills, obstacles, heatmap, 3-D view, and `map.json`/`2d.png`/`3d.html` bundle save | `viz3d` |
| `002_moonwalker_3d_path_test.ipynb` | Dense surface projection of a stored or fallback path on `labyrinth` | `viz3d` |
| `01_moonwalker_cost.ipynb` | Three saved 10 × 10 Moonwalker maps; six setups, 10 s runs, generic cost-time/path/accounting helpers, per-map result objects, curves, count bars, path/GIF/3-D artifacts | `ompl`, `viz3d` |
| `02_se2_piano.ipynb` | `1.2 x 0.6` rectangle in an L-corridor; angle wrapping | — |
| `03_point_maze.ipynb` | `PointMaze_UMaze-v3`, seed 13; Gymnasium-rendered GIF | `gym` |
| `04_mbm_panda.ipynb` | MotionBenchMaker Panda `box`, index 1; 3-D plotly scene | `viz3d` + MBM data |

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
  --ExecutePreprocessor.kernel_name=planbench notebooks/03_point_maze.ipynb
```

To regenerate and execute all six from source:

```bash
uv run python scripts/build_notebooks.py
```

The builder reuses cached runs from `results/runs/`; delete that directory to
force a full rerun. A cold run takes a few minutes (the Panda notebook dominates
because the 7-DoF collision check is pure Python).

## Outputs

- `results/frozen/moonwalker_<experiment-name>/` — per-map tables, cost curves,
  accounting bars, and per-setup path PNG/GIF/3-D artifacts.
- `results/frozen/*.png` — other anytime curves and path figures.
- `results/frozen/*.gif` — other motion animations
  (`maze_gym_path.gif` uses Gymnasium's own MuJoCo renderer).
- `results/frozen/mbm_box_scene.html` — interactive 3-D scene (plotly, CDN JS).
- `results/frozen/README.md` — one-page numerical summary.

Notebook outputs are intentionally kept for the experiment, map-construction,
and 3-D path-test notebooks.

## Notes

- `01_moonwalker_cost` loads `mountain`, `serpentine`, and `labyrinth` from
  `data/moonwalker/<name>/map.json`. It imports `Setup`, `Experiment`, and
  `run_experiment` from `planbench.eval`, and the cost-time/path/accounting
  result helpers from `planbench.viz.report`. The notebook only supplies the
  Moonwalker task wrapper, labels, and setup list. Path rendering is requested
  from the task interface (`plot_path`, `animate_path`, `plot_path_3d`); the
  Moonwalker task overrides these with its map-specific renderers. OMPL
  state-validity checking uses a fine resolution to avoid paths that merely
  graze an obstacle boundary.
- `001_moonwalker_construct` constructs, serializes, and visualises editable
  Moonwalker maps from rotated anisotropic hills and circular obstacles. Each
  saved map is a directory with `map.json`, `2d.png`, and `3d.html`.
- `002_moonwalker_3d_path_test` checks that sparse planner paths are densified
  and projected onto the terrain surface before 3-D rendering.
- `03_point_maze` treats the environment as a kinematic map; MuJoCo is used only
  to place the point mass and to render the scene.
- `04_mbm_panda` uses `box`. `table_pick` looked invalid only because the
  cylinder dimensions were swapped; with the fix its goals are collision-free.
  The stored outputs of this notebook are from before the fix.
