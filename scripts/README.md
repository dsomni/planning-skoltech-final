# Scripts

Standalone utilities, run from the repository root.

## `fetch_mbm.py`

Downloads the MotionBenchMaker Panda data used by the Panda task:

```bash
uv run python scripts/fetch_mbm.py          # idempotent; verifies SHA-256
uv run python scripts/fetch_mbm.py --force  # re-download and re-extract
```

- Source: VAMP, pinned commit `7a5052da0565ac17825af217ea82978ad46b28f6`.
- Files: `resources/panda/problems.tar.bz2` (330 KB) and
  `resources/panda/panda_spherized.urdf` (18 KB).
- Destination: `data/mbm/panda/` (git-ignored); the script also writes
  `data/mbm/PROVENANCE.md`.
- The archive contains the seven MotionBenchMaker Panda scenes as MoveIt
  scene/request YAML files. `03_panda_cost` uses `table_pick` at query index 2.

## `build_notebooks.py`

Generates the five notebooks from source strings and executes them with the
`planbench` Jupyter kernel:

```bash
uv run python scripts/build_notebooks.py
```

It writes `001_moonwalker_construct.ipynb`, `01_moonwalker_cost.ipynb`,
`002_piano_construct.ipynb`, `02_piano_cost.ipynb`, and
`03_panda_cost.ipynb` with their outputs. Pass notebook names to rebuild only
some of them. Cached runs are reused through `RunStore`; remove `results/runs/`
to force recomputation. `PLANBENCH_NOTEBOOK_BUDGET` sets a smaller execution
budget for development runs while leaving the written source at the 10 s
protocol.

Keep this script as the single source of truth for notebook content: editing a
generated notebook directly is fine for exploration, but changes should be
ported back here before the next rebuild.

### Cost-bound comparison

The [reproduction guide](../experiments/README.md) lists the stages in order.
`run_bound_relaxation.py` executes and resumes jobs. `check_relaxation.py`
verifies their records and deterministic replays. `verify_relaxation_geometry.py`
checks final trajectories. `analyze_relaxation.py` rebuilds notebook 07 and
the figures. `build_bound_report.py` derives the LaTeX tables from these exports.
