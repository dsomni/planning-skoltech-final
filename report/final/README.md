# Final report (IEEE conference style)

- `main.tex`, `references.bib`, `figures/`: upload `final_report_overleaf.zip` to Overleaf (New Project > Upload Project), compiler pdfLaTeX.
- `scripts/make_figures.py`: draws the figures from the saved results of the team repository.
- `scripts/check_tables.py`: compares every number in the result tables with the saved results.

Run the scripts in `scripts/` with `env -u PYTHONPATH ../../planning-skoltech-final/.venv/bin/python`. The bound-relaxation
data are read from the branch `origin/Duvan`.

Before submitting: replace the red `\todo{...}` texts (names and contributions).
