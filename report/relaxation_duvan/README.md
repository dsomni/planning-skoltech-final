# Cost bounds in AORRTC* · Duvan Mendoza

[Read the report](report.pdf) · [Results and diagnostics](../../results/frozen/07_bound_relaxation/) · [Reproduction steps](../../experiments/README.md)

The report covers the five shared queries at the deadlines from notebooks 01–03.
It separates the effect of relaxing the cost bound from the cost of imposing
a restart cap. The analysis and supplementary tests are in
[notebook 07](../../notebooks/07_bound_relaxation.ipynb) and
[the table generator](../../scripts/build_bound_report.py).

From the repository root, `tectonic -X compile report/relaxation_duvan/report.tex`
builds the PDF using the committed tables and PNG figures. To edit in a separate
LaTeX project, keep `report.tex` and `tables.tex` together. Create a `figs`
subdirectory next to them and copy the four images from the combined results
directory into it (`maps.png`, `savings.png`, `convergence.png` and `paths.png`).
Use XeLaTeX or Tectonic.
