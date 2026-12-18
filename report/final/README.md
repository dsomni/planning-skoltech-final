# Final report (IEEE conference style)

- `main.tex`, `references.bib`, `figures/`, `IEEEtran.cls`, `IEEEtran.bst`: zip these files and upload them to Overleaf (New Project > Upload Project), compiler pdfLaTeX.
- `scripts/make_figures.py`: draws the figures from the saved results of the team repository.
- `scripts/check_tables.py`: compares every number in the result tables with the saved results.

Run these commands from the repository root:

```bash
.venv/bin/python report/final/scripts/check_tables.py
.venv/bin/python report/final/scripts/make_figures.py
```

All results in the tables and in the text come from `results/frozen/connect_fix/`, unless the text says otherwise. They were computed with `scripts/rerun_connect_fix.py` after two
fixes in the shared planner: CONNECT stops when a step repeats, and a run no longer ends early when 1000 samples in a row
are useless. Apart from the three cost notebooks below, the older folders in `results/frozen/` (and the notebooks that show them) still contain the results from
before these fixes.

The figures over time in the appendix (`accounting_*.png`, `anytime_*.png`, `labyrinth_path_*.png`, `piano_path_*.png`) and
the two Slalom panels of `paths.pdf` come from notebooks `01_moonwalker_cost`, `02_piano_cost` and `03_panda_cost`, run
again with the fixed planner and 20 seeds (results in `results/frozen/moonwalker_cost_*`, `piano_cost_slalom` and
`panda_cost_table_pick`). They are copies of the notebook figures; rerun the notebooks and copy them again to update.
The cheap-bound and true-cost counts of the main-text table come from the terrain runs of `connect_fix`
(`connect_fix/terrain/calls.csv`). `audit.png` does not involve a planner.

The PyBullet numbers come from `notebooks/08_panda_pybullet_metric_slack.ipynb`; the script does not check them.
