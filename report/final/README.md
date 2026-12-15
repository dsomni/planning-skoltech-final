# Final report (IEEE conference style)

- `main.tex`, `references.bib`, `figures/`: upload `final_report_overleaf.zip` to Overleaf (New Project > Upload Project), compiler pdfLaTeX.
- `scripts/make_figures.py`: draws the figures from the saved results of the team repository.
- `scripts/check_tables.py`: compares every number in the result tables with the saved results.

Run these commands from the repository root:

```bash
.venv/bin/python report/final/scripts/check_tables.py
.venv/bin/python report/final/scripts/make_figures.py
```

All results come from `results/frozen/connect_fix/`. They were computed with `scripts/rerun_connect_fix.py` after two
fixes in the shared planner: CONNECT stops when a step repeats, and a run no longer ends early when 1000 samples in a row
are useless. The older folders in `results/frozen/` (and the notebooks that show them) still contain the results from
before these fixes.

The PyBullet numbers come from `notebooks/08_panda_pybullet_metric_slack.ipynb`; the script does not check them.
