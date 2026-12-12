# Notebooks

The first four notebooks cover one task each. Each contains its query definition, a
results table, an anytime curve, and a path visualisation. Outputs are committed
so the deliverable can be read without rerunning anything.

| Notebook | Task | Required extras |
|---|---|---|
| `01_moonwalker.ipynb` | 2-D Gaussian height field; terrain vs planar cost; vanilla vs patched estimator counters; OMPL parity | `ompl` |
| `02_se2_piano.ipynb` | `1.2 x 0.6` rectangle in an L-corridor; angle wrapping | — |
| `03_point_maze.ipynb` | `PointMaze_UMaze-v3`, seed 13; Gymnasium-rendered GIF | `gym` |
| `04_mbm_panda.ipynb` | MotionBenchMaker Panda `box`, index 1; 3-D plotly scene | `viz3d` + MBM data |
| [05_bound_relaxation.ipynb](05_bound_relaxation.ipynb) | Seven AORRTC policies across all tasks and a Panda follow-up | [Frozen data and instructions](../experiments/README.md) |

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

To regenerate and execute notebooks 01–04 from source:

```bash
uv run python scripts/build_notebooks.py
```

The builder reuses cached runs from `results/runs/`; delete that directory to
force a full rerun. A cold run takes a few minutes (the Panda notebook dominates
because the 7-DoF collision check is pure Python).

Run `uv run python scripts/analyze_relaxation.py` to regenerate notebook 05
and its figures from the frozen RunStore exports.

## Outputs

- `results/frozen/*.png` — anytime curves and path figures.
- `results/frozen/*.gif` — motion animations (`maze_gym_path.gif` uses
  Gymnasium's own MuJoCo renderer).
- `results/frozen/mbm_box_scene.html` — interactive 3-D scene (plotly, CDN JS).
- `results/frozen/README.md` — one-page numerical summary.

Notebook outputs are intentionally kept; the `nbstripout` pre-commit hook
excludes these four files (see `.pre-commit-config.yaml`).

## Notes

- `01_moonwalker` uses a small circular obstacle for the OMPL parity section:
  OMPL 2.0.3's AORRTC simplification degenerates on an obstacle-free straight
  line. The hill experiment itself has no obstacle.
- `03_point_maze` treats the environment as a kinematic map; MuJoCo is used only
  to place the point mass and to render the scene.
- `04_mbm_panda` uses `box`, not `table_pick`: in the spherized model the
  `table_pick` goal is a grasp pose that collides with the target object.
