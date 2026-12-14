# AORRTC from scratch, ablation on the Panda, and the moonwalker maps

AORRTC (Algorithm 1 of the paper) written from scratch in Python, in three notebooks.
The results and their limits are in [progress/wasupol.md](../../progress/wasupol.md).

![AORRTC on a 2-D map](../../results/frozen/aorrtc_search.gif)

## Notebooks

| Notebook | Content |
|---|---|
| [1_understanding_aorrtc.ipynb](1_understanding_aorrtc.ipynb) | Start here: AORRTC explained, built and checked step by step (Parts 0 to 5) |
| [2_ablation.ipynb](2_ablation.ipynb) | What each ingredient is worth on the Panda, and the configuration we choose |
| [3_moonwalker.ipynb](3_moonwalker.ipynb) | Dmitry's six planners on his three moonwalker maps, and the planner of the first two notebooks with the surface length as its cost. 20 seeds |

## Folders

```
src/                     code, imported by the notebooks
  aorrtc.py              the planner
  checks.py              tests of every function
  helpers.py             problems, plots and experiment runner
  ablation.py            tables and figures of Notebook 2
  moonwalker_runs.py     runner, tables and figures of Notebook 3
  maze.py                the maze of Notebooks 1 and 2 (planbench no longer has one)
  rotate3d.py            interactive 3-D picture
  search_player.py       interactive search, step by step
animations/              scripts behind the GIFs below
  path_video.py          Panda and maze
  task_videos.py         moonwalker and piano
  panda_meshes/          3-D model of the arm (Franka Emika, Apache 2.0)
cache/                   saved results of the long experiments of Notebook 2
```

- "Part 6" in the comments of `aorrtc.py` means Notebook 2.
- Changing `aorrtc.py` or `helpers.py` starts the experiments of Notebook 2 again (about
  20 minutes). For this reason `ruff.toml` keeps Ruff away from this folder.
- `cache/pilot.pkl` holds the pilot runs that Notebook 2 mentions.
- The runs of Notebook 3 are stored in `results/runs/`, which is not in git. They take
  about 10 minutes.

## Run it

```bash
uv sync --all-extras
uv run python scripts/fetch_mbm.py    # Panda problems
uv run python -m ipykernel install --user --name planbench
```

Then open a notebook with the kernel `planbench`.

## Animations

Run the commands in `animations/`. The GIFs are in `results/frozen/`.

| File | Content | Command |
|---|---|---|
| `aorrtc_search.gif` | One search, step by step | |
| `panda_box.gif` | Panda, `box/1`: three paths, each cheaper | `python path_video.py box` |
| `panda_table_pick.gif` | Panda, `table_pick/2` of `notebooks/03_panda_cost.ipynb`: three paths of AORRTC* with the end-effector cost (`planbench` planner) | `python path_video.py table_pick` |
| `maze.gif` | Maze: paths 1, 2 and 9 | `python path_video.py maze` |
| `moonwalker.gif` | Hill: terrain cost against flat distance (`planbench` planner) | `python task_videos.py moonwalker` |
| `piano.gif` | Rectangle in a corridor and the two trees in (x, y, theta). The corridor is narrower (1.2 m) than in the project's task | `python task_videos.py piano` |

The scripts write `.mp4` files, which git ignores; the GIFs are smaller copies. They
need MuJoCo (`uv pip install mujoco`), ffmpeg and the DejaVu Sans font (tested on Ubuntu).
