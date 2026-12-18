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
are useless. The older folders in `results/frozen/` (and the notebooks that show them) still contain the results from
before these fixes.

Three items still come from the older cost notebooks: the two Slalom example paths in `paths.pdf`, the count of 94 million
cheap evaluations on Mountain (`moonwalker_cost_mountain/total_counts.csv`), and `audit.png`, which does not involve a planner.

The PyBullet numbers come from `notebooks/08_panda_pybullet_metric_slack.ipynb`; the script does not check them.
