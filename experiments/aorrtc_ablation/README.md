# AORRTC from scratch and ablation on the Panda

AORRTC (Algorithm 1 of the paper) written from scratch in Python, with a notebook
that explains and checks every step, and a comparison of the full planner with
versions where one ingredient is changed. The results and their limits are in
[progress/wasupol.md](../../progress/wasupol.md).

![AORRTC on a 2-D map](../../results/frozen/aorrtc_search.gif)

| File | Content |
|---|---|
| `main.ipynb` | Start here: explanation, checks, experiment, results |
| `aorrtc.py` | The planner |
| `checks.py` | Tests of every function |
| `helpers.py`, `part6.py` | Plots, experiment runner, tables and figures of Part 6 |
| `rotate3d.py`, `search_player.py` | Interactive pictures in the notebook |
| `path_video.py`, `task_videos.py`, `panda_meshes/` | The scripts and meshes behind the animations below |
| `cache/` | Saved runs. Changing `aorrtc.py` or `helpers.py` starts them again (about 20 minutes) |

## Run it

```bash
uv sync --all-extras
uv run python scripts/fetch_mbm.py    # Panda problems
uv run python -m ipykernel install --user --name planbench
```

Then open `main.ipynb` with the kernel `planbench`.

## Animations

| File in `results/frozen/` | Content | Made from |
|---|---|---|
| `aorrtc_search.gif` | One search, step by step | |
| `panda_box.gif` | Panda, `box/1`: three paths, each cheaper | `path_video.demo("box/1")` |
| `maze.gif` | Maze: paths 1, 2 and 9 | `path_video.demo("maze")` |
| `moonwalker.gif` | Hill: terrain cost against flat distance (`planbench` planner) | `python task_videos.py moonwalker` |
| `piano.gif` | Rectangle in a corridor and the two trees in (x, y, theta). The corridor is narrower (1.2 m) than in the project's task | `python task_videos.py piano` |

The scripts write `.mp4` files, which git ignores; the GIFs are smaller copies. They
need ffmpeg and the DejaVu Sans font (tested on Ubuntu).
