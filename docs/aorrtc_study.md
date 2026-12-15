# AORRTC study: explanation, ablation on the Panda, and the moonwalker maps

AORRTC (Algorithm 1 of the paper) is explained from scratch in Notebook 04. The
ablation on the Panda and the moonwalker comparison use the shared
`planbench.planners.AORRTC` implementation with its experimental switches
(`sampler`, `resample`, `metric_alpha`, `simplify`). The results and their
limits are in [progress/wasupol.md](../progress/wasupol.md).

![AORRTC on a 2-D map](../results/frozen/aorrtc_understanding/aorrtc_search.gif)

## Notebooks

| Notebook | Content |
|---|---|
| [04_aorrtc_understanding.ipynb](../notebooks/04_aorrtc_understanding.ipynb) | Start here: AORRTC explained, built and checked step by step (Parts 0 to 5) |
| [05_panda_ablation.ipynb](../notebooks/05_panda_ablation.ipynb) | What each ingredient is worth on the Panda, and the configuration we choose |
| [06_moonwalker_comparison.ipynb](../notebooks/06_moonwalker_comparison.ipynb) | The six team planners on the three moonwalker maps, and the shared AORRTC with the surface length as its cost. 20 seeds |

## Folders

```
src/planbench/planners/aorttc.py        the shared AORRTC implementation
src/planbench/viz/aorrtc_ablation/
  aorrtc.py                              study-local reference implementation (Notebook 04 only)
  checks.py                              checks of every reference function
  helpers.py                             problems, plots and the study experiment runner
  ablation.py                            tables and figures of Notebook 05
  moonwalker_runs.py                     runner, tables and figures of Notebook 06
  rotate3d.py                            interactive 3-D picture
  search_player.py                       interactive search, step by step
  animations/
    path_video.py                        Panda paths
    task_videos.py                       moonwalker and piano animations
    panda_meshes/                        3-D model of the arm (Franka Emika, Apache 2.0)
  ruff.toml                              keeps Ruff away from this study folder
results/frozen/panda_ablation/            frozen outputs of Notebook 05
results/frozen/panda_ablation/cache/      saved results of the long Notebook 05 experiments
results/frozen/moonwalker_comparison/     frozen outputs of Notebook 06
results/frozen/aorrtc_understanding/      the animations below
```

- The study-local `aorrtc.py` is the step-by-step implementation explained in
  Notebook 04. The experiment notebooks do not duplicate it: they call the
  shared `planbench` planner. Its new switches default to the original shared
  planner behaviour (`sampler="rejection"`, `resample=True`,
  `resample_in_connect=True`), so existing experiments are unchanged.
- Changing the shared AORRTC implementation or `helpers.py` starts the
  experiments of Notebook 05 again (about 20 minutes). `cache/pilot.pkl` holds
  the pilot runs that Notebook 05 mentions.
- The runs of Notebook 06 are stored in `results/runs/`, which is not in git.
  They take about 10 minutes.
- The moonwalker animations use the saved `mountain` map and the piano animation
  uses the saved `slalom` map, both from the latest `data/` definitions.

## Run it

```bash
uv sync --all-extras
uv run python scripts/fetch_mbm.py    # Panda problems
uv run python -m ipykernel install --user --name planbench
```

Then open a notebook with the kernel `planbench`.

## Animations

Run the commands in `src/planbench/viz/aorrtc_ablation/animations/`. The GIFs
are in `results/frozen/aorrtc_understanding/`.

| File | Content | Command |
|---|---|---|
| `aorrtc_search.gif` | One search, step by step | |
| `panda_box.gif` | Panda, `box/1`: three paths, each cheaper | `python path_video.py box` |
| `panda_table_pick.gif` | Panda, `table_pick/2` of `notebooks/03_panda_cost.ipynb`: three paths of AORRTC* with the end-effector cost | `python path_video.py table_pick` |
| `moonwalker.gif` | `mountain` map: terrain cost against flat distance | `python task_videos.py moonwalker` |
| `piano.gif` | `slalom` map: the two trees in (x, y, theta) | `python task_videos.py piano` |

The scripts write `.mp4` files, which git ignores; the GIFs are smaller copies. They
need MuJoCo (`uv pip install mujoco`), ffmpeg and the DejaVu Sans font (tested on Ubuntu).
