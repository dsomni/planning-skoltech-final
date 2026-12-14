# AORRTC from scratch, ablation on the Panda, and the moonwalker maps

AORRTC (Algorithm 1 of the paper) written from scratch in Python, in three notebooks:
the first explains and checks every step, the second compares the full planner with
versions where one ingredient is changed, and the third compares planners on the
moonwalker maps, where the cost is the length on the surface. The results and their
limits are in
[progress/wasupol.md](../../progress/wasupol.md).

![AORRTC on a 2-D map](../../results/frozen/aorrtc_search.gif)

| File | Content |
|---|---|
| `1_understanding_aorrtc.ipynb` | Start here: AORRTC explained, built and checked step by step (Parts 0 to 5) |
| `2_ablation.ipynb` | What each ingredient is worth on the Panda, and the configuration we choose |
| `3_moonwalker.ipynb` | Dmitry's six planners on his three moonwalker maps, and the planner of the first two notebooks with the surface length as its cost. 20 seeds |
| `aorrtc.py` | The planner |
| `checks.py` | Tests of every function |
| `maze.py` | The maze of Notebooks 1 and 2. `planbench` no longer has one |
| `helpers.py`, `part6.py` | Plots, experiment runner, tables and figures. "Part 6" in the code comments is Notebook 2 |
| `moonwalker_runs.py` | Runner, tables and figures of Notebook 3. The runs are stored in `results/runs/` (not in git; about 10 minutes) |
| `rotate3d.py`, `search_player.py` | Interactive pictures in the notebook |
| `path_video.py`, `task_videos.py`, `panda_meshes/` | The scripts and meshes behind the animations below |
| `cache/` | Saved runs. Changing `aorrtc.py` or `helpers.py` starts them again (about 20 minutes) |

## Run it

```bash
uv sync --all-extras
uv run python scripts/fetch_mbm.py    # Panda problems
uv run python -m ipykernel install --user --name planbench
```

Then open a notebook with the kernel `planbench`.

## Animations

| File in `results/frozen/` | Content | Made from |
|---|---|---|
| `aorrtc_search.gif` | One search, step by step | |
| `panda_box.gif` | Panda, `box/1`: three paths, each cheaper | `path_video.demo("box/1")` |
| `panda_table_pick.gif` | Panda, `table_pick/2` of `notebooks/03_panda_cost.ipynb`: three paths of AORRTC* with the end-effector cost (`planbench` planner) | `path_video.table_pick()` |
| `maze.gif` | Maze: paths 1, 2 and 9 | `path_video.demo("maze")` |
| `moonwalker.gif` | Hill: terrain cost against flat distance (`planbench` planner) | `python task_videos.py moonwalker` |
| `piano.gif` | Rectangle in a corridor and the two trees in (x, y, theta). The corridor is narrower (1.2 m) than in the project's task | `python task_videos.py piano` |

The scripts write `.mp4` files, which git ignores; the GIFs are smaller copies. They
need MuJoCo (`uv pip install mujoco`), ffmpeg and the DejaVu Sans font (tested on Ubuntu).
