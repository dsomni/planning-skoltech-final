# Final report (IEEE conference style)

- `main.tex`, `references.bib`, `figures/`: upload `final_report_overleaf.zip` to Overleaf (New Project > Upload Project), compiler pdfLaTeX.
- `scripts/make_figures.py`: draws the figures from the saved results of the team repository.
- `scripts/check_tables.py`: compares every number in the result tables with the saved results.

Run these commands from the repository root. Both scripts read the saved results
in the current checkout, including [the bound-relaxation study](../../results/frozen/07_bound_relaxation/).

```bash
.venv/bin/python report/final/scripts/check_tables.py
.venv/bin/python report/final/scripts/make_figures.py
```

Before submitting: replace the red `\todo{...}` texts (names and contributions).
