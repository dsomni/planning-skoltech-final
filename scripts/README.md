# Scripts

Standalone utilities, run from the repository root.

## `fetch_mbm.py`

Downloads the MotionBenchMaker Panda data used by the 7-DoF smoke test:

```bash
uv run python scripts/fetch_mbm.py          # idempotent; verifies SHA-256
uv run python scripts/fetch_mbm.py --force  # re-download and re-extract
```

- Source: VAMP, pinned commit `7a5052da0565ac17825af217ea82978ad46b28f6`.
- Files: `resources/panda/problems.tar.bz2` (330 KB) and
  `resources/panda/panda_spherized.urdf` (18 KB).
- Destination: `data/mbm/panda/` (git-ignored); the script also writes
  `data/mbm/PROVENANCE.md`.
- The archive contains the 7 MotionBenchMaker scenes as MoveIt
  scene/request YAML files. `box` is used for the smoke test.

## `build_notebooks.py`

Generates the six notebooks from source strings and executes them with the
`planbench` Jupyter kernel:

```bash
uv run python scripts/build_notebooks.py
```

It writes `notebooks/001_moonwalker_construct.ipynb`,
`notebooks/002_moonwalker_3d_path_test.ipynb`, `notebooks/01_moonwalker_cost.ipynb`,
`02_se2_piano.ipynb`, `03_point_maze.ipynb`, and `04_mbm_panda.ipynb` with their
outputs. Cached runs are reused through `RunStore`; remove `results/runs/` to
force recomputation.

Keep this script as the single source of truth for notebook content: editing a
generated notebook directly is fine for exploration, but changes should be
ported back here before the next rebuild.
