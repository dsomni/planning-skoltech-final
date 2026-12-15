"""Analyse the shared AORRTC study from its frozen RunStore records.

Run with Python from the project root. Planner execution is separate so the
published tables and figures can be audited without repeating timed searches.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import nbformat
import numpy as np
import pandas as pd
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/07_bound_relaxation"
sys.path.insert(0, str(ROOT / "src"))
from planbench.eval import aggregate_curves, best_cost_at, clopper_pearson  # noqa: E402
from planbench.viz import relaxation as plots  # noqa: E402

GROUP = ["stage", "split", "environment", "map", "query", "mode", "budget"]
PAIR = [*GROUP, "seed"]
COUNTERS = ["edge_bound_calls", "edge_cost_calls", "integral_evals"]
DRAWS = 2000


def load_runs(path: Path) -> pd.DataFrame:
    """Check run identity, group coverage and deadline-aware outcomes."""
    data = pd.read_csv(path, dtype={"run_id": str, "source_hash": str, "git_sha": str})
    if data.empty or data.run_id.duplicated().any() or data.duplicated([*PAIR, "variant"]).any():
        raise ValueError(f"{path} needs one distinct record per map, seed, method and budget.")
    if not set(data["map"]) <= plots.MAPS.keys():
        raise ValueError("Unknown map in the frozen run export")
    if not data.solved.isin([True, False]).all() or not data.valid_path[data.solved].all():
        raise ValueError("Found an inconsistent solve flag")
    if not np.isfinite(data.loc[data.solved, "final_cost"]).all():
        raise ValueError("A solved run has no finite validated cost")
    data.loc[~data.solved, ["final_cost", "first_solution_time", "first_solution_work"]] = np.nan
    # Integration pilots are logged but never used to estimate test performance.
    data = data[data.stage != "pilot"].reset_index(drop=True)
    if not data.groupby(PAIR).variant.agg(set).eq(set(plots.LABELS)).all():
        raise ValueError("Every seed must include all seven policies")
    return data


def summaries(runs: pd.DataFrame, reference: str = "strict") -> pd.DataFrame:
    """Compute median paired savings and solve counts for every map and limit."""
    control = runs[runs.variant == reference][[*PAIR, "final_cost"]]
    data = runs.merge(
        control.rename(columns={"final_cost": "reference_cost"}), on=PAIR, validate="m:1"
    )
    if len(data) != len(runs):
        raise ValueError(f"Incomplete pair coverage for {reference}")
    # Missing costs remain absent from paired comparisons and count as solve failures.
    data["saving_pct"] = 100 * (
        1 - data.final_cost / data.reference_cost.where(data.reference_cost > 0)
    )
    rows = []
    rng = np.random.default_rng(20261215)
    for keys, block in data.groupby(GROUP):
        assert isinstance(keys, tuple)
        count = block.seed.nunique()
        # One seed is one sampling unit for this fixed map. Use the same draws
        # for every policy and statistic, retaining the original seed pairing.
        draws = rng.integers(count, size=(DRAWS, count))
        for variant, group in block.groupby("variant"):
            group = group.sort_values("seed")
            solved = int(group.solved.sum())
            lo, hi = clopper_pearson(solved, count)
            paired = group.saving_pct.dropna()
            wins, losses = int((paired > 1e-8).sum()), int((paired < -1e-8).sum())
            row = dict(zip(GROUP, keys, strict=True))
            row.update(
                variant=variant,
                control=reference,
                runs=count,
                seeds=count,
                solved=solved,
                failures=count - solved,
                solve_rate=solved / count,
                solve_low=lo,
                solve_high=hi,
                pairs=len(paired),
                wins=wins,
                ties=len(paired) - wins - losses,
                losses=losses,
                activations=int(group.relaxation_activations.sum()),
                candidates=int(group.relaxed_candidates.sum()),
                converted=int(group.relaxed_improvements.sum()),
                activated_runs=int((group.relaxation_activations > 0).sum()),
                all_trial_cost=float(group.final_cost.fillna(np.inf).median()),
            )
            if row["converted"] > row["candidates"]:
                raise ValueError("A shortcut conversion requires an over-bound candidate")
            for column in [
                "final_cost",
                "saving_pct",
                "first_solution_time",
                "first_solution_work",
                "shortcut_time",
                "iterations",
                "collision_checks",
            ]:
                values = group[column].to_numpy(dtype=float)
                if np.isfinite(values).any():
                    # A resample can have no jointly solved pairs. Such draws
                    # do not contribute a conditional median.
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                        medians = np.nanmedian(values[draws], axis=1)
                    bounds = np.nanquantile(medians, [0.025, 0.975])
                    row[column] = np.nanmedian(values)
                    row[column + "_low"], row[column + "_high"] = bounds
                else:
                    row[column] = row[column + "_low"] = row[column + "_high"] = np.nan
            rows.append(row)
    return _ordered(pd.DataFrame(rows))


def _ordered(frame):
    # Keep notebook, CSV and figure ordering identical across all budgets.
    return (
        frame.assign(
            map_index=frame["map"].map({m: i for i, m in enumerate(plots.MAPS)}),
            method_index=frame.variant.map({v: i for i, v in enumerate(plots.LABELS)}),
        )
        .sort_values(["stage", "budget", "map_index", "method_index"])
        .drop(columns=["map_index", "method_index"])
        .reset_index(drop=True)
    )


def load_events(path: Path, runs: pd.DataFrame) -> pd.DataFrame:
    """Check the final cost in every exported trace before reconstructing curves."""
    traces = pd.read_csv(path, dtype={"run_id": str})
    traces = traces[traces.run_id.isin(runs.run_id)]
    last = traces.groupby("run_id").last()
    solved = runs[runs.solved].set_index("run_id")
    if set(last.index) != set(solved.index):
        raise ValueError("Trace coverage differs from solved runs")
    np.testing.assert_allclose(last.cost, solved.loc[last.index].final_cost, rtol=1e-12)
    return traces


def accounting(runs, traces):
    """Report mean and sample SD of each counter at both accounting windows."""
    last = traces.groupby("run_id").last()[COUNTERS]
    rows = []
    for keys, group in runs.groupby([*GROUP, "variant"]):
        best = last.reindex(group.run_id).dropna()
        # Every trial has whole-budget counts. The last accepted solution
        # defines a second, earlier snapshot only in successful trials.
        for window, subset in [("budget", group), ("best", best)]:
            row = dict(zip([*GROUP, "variant"], keys, strict=True))
            row.update(window=window, n=len(subset))
            for col in COUNTERS:
                row[col + "_mean"] = subset[col].mean()
                row[col + "_std"] = subset[col].std(ddof=1)
            rows.append(row)
    return _ordered(pd.DataFrame(rows))


def convergence(runs: pd.DataFrame, traces: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct all-trial cost and shortest configuration-length curves."""
    by_id = {rid: frame for rid, frame in traces.groupby("run_id")}
    rows = []
    for keys, group in runs.groupby([*GROUP, "variant"]):
        assert isinstance(keys, tuple)
        row = dict(zip([*GROUP, "variant"], keys, strict=True))
        grid = np.linspace(0, row["budget"], 101)
        # Keep every unsolved trial as positive infinity at each checkpoint.
        matrix = {key: [] for key in ["cost", "path_length"]}
        for rid in group.run_id:
            trace = by_id.get(rid)
            for metric, curves in matrix.items():
                if trace is None:
                    curves.append(np.full_like(grid, np.inf))
                    continue
                # A lower objective may increase the geometric length. Compute
                # minima before sampling so an intermediate short path is not
                # lost when several events fall in one checkpoint interval.
                series = trace[[row["mode"], metric]].copy()
                series.columns = ["time", "cost"]
                series["cost"] = series["cost"].cummin()
                curves.append(best_cost_at(series, grid))
        stats = aggregate_curves(matrix, grid)
        table = pd.DataFrame({"checkpoint": grid, **row})
        table["runs"] = len(group)
        table["solved"] = np.isfinite(np.vstack(matrix["cost"])).sum(axis=0)
        for metric, prefix in [("cost", ""), ("path_length", "length_")]:
            for statistic in ("median", "q25", "q75"):
                # Linear interpolation at the finite/infinite boundary can
                # produce NaN. With finite event costs this represents censoring.
                values = stats[metric][statistic]
                table[prefix + statistic] = np.where(np.isnan(values), np.inf, values)
            finite = table[prefix + "median"].replace(np.inf, np.nan).dropna()
            if (finite.diff() > 1e-12).any():
                raise ValueError("All-trial median increased")
        np.testing.assert_allclose(
            table["median"].iloc[-1], group.final_cost.fillna(np.inf).median()
        )
        rows.append(table)
    return pd.concat(rows, ignore_index=True)


def sensitivity(grid: pd.DataFrame) -> pd.DataFrame:
    """Summarize the small development sweep in a separate seed sample."""
    rng = np.random.default_rng(20261216)
    rows = []
    for keys, block in grid.groupby(["map", "budget", "epsilon", "saturation"]):
        assert isinstance(keys, tuple)
        scores = block.loc[block.solved, "final_cost"].to_numpy()
        if len(scores):
            draws = rng.choice(scores, size=(DRAWS, len(scores)), replace=True)
            estimate = np.median(scores)
            lo, hi = np.quantile(np.median(draws, axis=1), [0.025, 0.975])
        else:
            estimate = lo = hi = np.nan
        rows.append(
            dict(zip(["map", "budget", "epsilon", "saturation"], keys, strict=True))
            | dict(
                runs=len(block), solved=len(scores), median_cost=estimate, cost_low=lo, cost_high=hi
            )
        )
    return pd.DataFrame(rows)


def _interval(row, column, digits=2):
    values = [row[column + s] for s in ("", "_low", "_high")]
    if not np.isfinite(values[0]):
        return "—"
    mid, lo, hi = (f"{v:.{digits}f}" for v in values)
    return f"{mid} [{lo}, {hi}]"


def comparison(summary):
    """Report conditional cost medians beside unconditional solve intervals."""
    return pd.DataFrame(
        [
            {
                "Map": plots.MAPS[r["map"]],
                "Policy": plots.LABELS[r.variant],
                "Solved": f"{r.solved}/{r.runs}",
                "Solve % [95% CI]": f"{r.solve_rate:.1%} [{100 * r.solve_low:.1f}, {100 * r.solve_high:.1f}]",
                "Cost [95% CI]": _interval(r, "final_cost", 3),
                "Savings % [95% CI]": _interval(r, "saving_pct", 3),
                "Paired W/T/L": f"{r.wins}/{r.ties}/{r.losses}",
            }
            for _, r in summary.iterrows()
        ]
    )


def adaptive_comparison(strict, original):
    """Separate bound effects from the change to a fixed restart cap."""
    rows = []
    for _, r in strict[strict.variant == "adaptive"].iterrows():
        other = original[
            (original.variant == "adaptive")
            & (original["map"] == r["map"])
            & (original.stage == r.stage)
            & (original.budget == r.budget)
        ].iloc[0]
        rows.append(
            {
                "Map": plots.MAPS[r["map"]],
                "Cap": f"{r.budget:g} s" if r["mode"] == "time" else f"{r.budget:,.0f} ext.",
                "Solved": f"{r.solved}/{r.runs}",
                "vs strict batches % [95% CI]": _interval(r, "saving_pct", 3),
                "Pairs": r.pairs,
                "vs original % [95% CI]": _interval(other, "saving_pct", 3),
                "Pairs vs original": other.pairs,
                "Activated": f"{r.activated_runs}/{r.runs}",
            }
        )
    return pd.DataFrame(rows)


def diagnostics(summary):
    """Describe activation, conversion, and timing for each policy."""
    return pd.DataFrame(
        [
            {
                "Map": plots.MAPS[r["map"]],
                "Policy": plots.LABELS[r.variant],
                "Activated runs": f"{r.activated_runs}/{r.runs}",
                "Relaxed batches": r.activations,
                "Conversions / candidates": f"{r.converted:,} / {r.candidates:,}",
                "First solution (s)": _interval(r, "first_solution_time", 3),
                "Shortcuts (s)": _interval(r, "shortcut_time", 3),
                "Extensions": _interval(r, "iterations", 0),
            }
            for _, r in summary.iterrows()
        ]
    )


def counts_table(counts):
    """Display the common accounting protocol using mean and sample SD."""
    labels = ["Bound calls", "Cost calls", "Integration nodes"]
    data = counts[["map", "variant", "window", "n"]].copy()
    data["map"] = data["map"].map(plots.MAPS)
    data["variant"] = data.variant.map(plots.LABELS)
    for column, title in zip(COUNTERS, labels, strict=True):
        data[title] = [
            f"{a:,.0f} ± {b:,.0f}" if np.isfinite(b) else f"{a:,.0f}" if np.isfinite(a) else "—"
            for a, b in zip(counts[column + "_mean"], counts[column + "_std"], strict=True)
        ]
    return data


def findings(strict, original):
    """Explain comparisons only where paired observations are available."""
    for control, table in [("strict batches", strict), ("the original schedule", original)]:
        paired = table[(table.variant == "adaptive") & (table.pairs > 0)]
        positive = paired[paired.saving_pct_low > 0]
        negative = paired[paired.saving_pct_high < 0]
        print(f"Adaptive vs {control} ({len(paired)} queries with solved pairs)")
        for label, group in [("Interval above zero", positive), ("Interval below zero", negative)]:
            print("  ", label, "·", ", ".join(group["map"].map(plots.MAPS)) or "none")
        print("   Intervals including zero ·", len(paired) - len(positive) - len(negative))
    for row in strict[strict.variant == "adaptive"].itertuples():
        if not row.activated_runs:
            print(f"{plots.MAPS[row.map]} never used adaptive slack at the reference deadline.")


def show_table(frame):
    """Render a compact, index-free notebook table."""
    from IPython.display import HTML, display

    with pd.option_context("display.max_colwidth", None):
        display(HTML(frame.to_html(index=False, border=0, classes="dataframe", na_rep="—")))


def _execute(notebook):
    # Capturing rich outputs directly through IPython avoids network sockets
    # and exercises exactly the cells a notebook reader would run.
    shell = InteractiveShell.instance()
    execution = 0
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        execution += 1
        with capture_output() as capture:
            result = shell.run_cell(cell.source, store_history=False)
        result.raise_error()
        cell.execution_count = execution
        if capture.stdout:
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stdout", text=capture.stdout)
            )
        if capture.stderr:
            raise RuntimeError(f"Unexpected notebook stderr in cell {execution}: {capture.stderr}")
        for output in capture.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata)
            )
    nbformat.validate(notebook)


def build_notebook():
    """Generate an executable analysis with an opt-in RunStore regeneration step."""
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md("""# Does a looser search bound improve AORRTC?
**Duvan Mendoza · Planning Algorithms · Skoltech**

If a longer candidate can be shortened below the incumbent by shortcutting, allowing it into
the search could be useful. We compare seven policies on the five fixed queries from notebooks
01–03. These are separate experiments. Their costs have different meanings and are never pooled.

| Policy | Search bound given an incumbent of cost C |
|---|---|
| Original | C, without a fixed restart cap |
| Strict batches | C, with a cap of 128 extension attempts per refinement batch |
| Fixed 5%, 10%, 20% | (1 + ε) × C for the stated ε |
| Stagnation | 1.10 × C for one batch after two consecutive stalled batches |
| Adaptive | C × [1 + 0.20 × min(s/5, 1) × (1 − f)] |

Here s counts stalled batches and f is the fraction of time or work already spent. Every variant
except Original shares the same cap. The shared AORRTC* implementation keeps the initial search
unbounded, evaluates the full objective and accepts only cheaper, validated paths by the deadline.
An improvement can end a batch before the cap. We make no asymptotic claim for capped searches."""),
        md("""## 1. Queries and run provenance

For Moonwalker, cost is the distance on the lifted terrain. The slalom task charges piano rotation
at weight 6. Panda uses table_pick request 2, integrating the tool twist at rotation weight 2.
The maps are the team's shared benchmarks. Only the test seeds are held out. We use 20 seeds (100–119)
per map and policy, paired across all seven policies. Each budget starts a fresh search.
The main deadlines are 10 s for Moonwalker and the piano, and 12 s for Panda.

The default reads the frozen RunStore records without running any planner. With the optional
Panda assets installed, the opt-in commands below reuse cached runs or schedule missing ones.
See experiments/README.md for the full execution protocol."""),
        code("""import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))
from scripts import analyze_relaxation as analysis

folder = root / "results/frozen/07_bound_relaxation"
rerun = False
if rerun:
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for script in ["run_bound_relaxation.py", "verify_relaxation_geometry.py", "analyze_relaxation.py"]:
        subprocess.run([sys.executable, str(root / "scripts" / script)], cwd=root, check=True, env=env)

manifest = json.loads((folder / "manifest.json").read_text())
runs = analysis.load_runs(folder / "runs.csv")
events = analysis.load_events(folder / "events.csv.gz", runs)
print("Machine", manifest["machine"])
print("Planner fingerprint", manifest["source_hash"])
print("Base commits", runs.git_sha.unique().tolist(), "modified during development", runs.git_dirty.any())
print("Shared parameters", manifest["config"]["common"])
print("All stages", manifest["planned_rows"], "design rows and", manifest["unique_runs"], "unique runs")
print("Test set", len(runs), "runs")
analysis.show_table(runs.groupby(["map", "mode", "budget"]).agg(
    policies=("variant", "nunique"), seeds=("seed", "nunique"), attempts=("run_id", "size"),
    solved=("solved", "sum")).reset_index())"""),
        md("""Coordinates below use metres and radians, rounded to three decimals. The files queries.json
and manifest.json contain the unrounded configurations and the full design."""),
        code("""queries = json.loads((folder / "queries.json").read_text())
analysis.show_table(pd.DataFrame([
    {"Task": name, "Start": str([round(v, 3) for v in q["start"]]),
     "Goal": str([round(v, 3) for v in q["goal"]])}
    for name, q in queries.items()
]))"""),
        md("""## 2. Adaptive slack against both controls

The primary comparison holds the restart cap fixed. The second comparison with Original
measures the combined change in slack and restarts. For pairs in which both searches solved,
**savings = 100 × (1 − policy cost / reference cost)**. A positive value favors the tested policy.
The summary uses the median of those paired values. A zero median can contain both wins and losses.

Brackets show 95% percentile bootstrap intervals. Within each map and budget, 2,000 resamples
of whole seed pairs preserve the matching. Intervals describe seed variability on these fixed
queries. They do not account for multiple comparisons or different hardware loads. A dash
indicates no jointly solved observations. An interval crossing zero leaves the direction uncertain."""),
        code("""strict = analysis.summaries(runs, "strict")
original = analysis.summaries(runs, "original")
reference = strict[strict.stage == "reference"]
reference_original = original[original.stage == "reference"]
analysis.show_table(analysis.adaptive_comparison(reference, reference_original))
display(Image(filename=str(folder / "savings.png"), width=960, alt="Paired median adaptive savings with bootstrap intervals for both controls."))
analysis.findings(reference, reference_original)"""),
        md("""## 3. Complete comparison by map

The solve denominator includes every run. Failed or late paths contribute no finite final cost.
Final-cost medians and their intervals below are conditional on success. Solve intervals are
Clopper–Pearson binomial intervals. Savings use strict batches as the control. W/T/L counts
wins, ties within 10⁻⁸ percentage points, and losses for jointly solved seeds."""),
        code("analysis.show_table(analysis.comparison(reference))"),
        md("""## 4. Progress during search

At each of 101 checkpoints, the last accepted cost is carried forward. Every trial is included
with infinite cost until its first accepted path. Only finite parts of the median and interquartile
bands are drawn. No curve can rise as additional seeds solve. Work counts extension attempts,
so equal work need not imply equal shortcut time. The three focal methods are shown below.
The convergence table also reports all seven methods and the shortest configuration-space
length found up to each checkpoint. That length can come from an earlier path."""),
        code("""display(Image(filename=str(folder / "convergence.png"), width=980, alt="Median costs and interquartile bands by elapsed time on five queries."))
display(Image(filename=str(folder / "convergence_work.png"), width=980, alt="Median costs and interquartile bands by extension attempts."))"""),
        md("""## 5. Where did the budget go?

An activation is a refinement batch that permitted slack. A conversion counts an over-bound
raw candidate that yielded an accepted improvement after shortcutting. Such an improvement
can still leave a method behind its control. First-solution time is conditional on success.
Shortcut time includes unsuccessful attempts. The intervals in these columns use the same
seed bootstrap as the final-cost table."""),
        code("analysis.show_table(analysis.diagnostics(reference))"),
        md("""Cost counters below show the mean ± sample standard deviation over the full budget
for every trial, and separately up to the final accepted event for solved trials.
An integration node is one objective quadrature evaluation. The piano cost has no integral."""),
        code("""counts = analysis.accounting(runs[runs.stage == "reference"], events)
analysis.show_table(analysis.counts_table(counts))"""),
        md("""## 6. Other budgets

The 0.1 s, 1 s and 1,000-extension comparisons are separate trials. The adaptive rule depends
on the remaining allowance, so truncating a longer trajectory would answer a different question.
The files summary.csv and vs_original.csv include every method at these limits."""),
        code(
            "analysis.show_table(analysis.adaptive_comparison(strict[strict.stage != 'reference'], original))"
        ),
        md("""## 7. Geometric sensitivity

After planning, every reference-deadline final path was checked again without substituting an
earlier path. The hill check uses exact line-to-circle distances and shorter integration panels.
The piano check samples the rotating footprint eight times as densely. Panda uses four times the
resolution on the same sphere model and doubles the objective quadrature order.
These extra samples cannot certify continuous safety or account for Panda self-collision.
Each savings column uses only pairs that passed on both sides. The previous sections retain
the original scores, so any disagreement remains visible."""),
        code("""checked = pd.read_csv(folder / "geometry_summary.csv")
analysis.show_table(checked[["map","variant","attempted","solved","passed","rescored_median",
                             "pairs","paired_saving_pct","original_pairs","vs_original_pct"]].round(4))
print("Rejected by finer checks", int((checked.solved - checked.passed).sum()),
      "out of", int(checked.solved.sum()), "returned paths")"""),
        md("""## 8. Selected trajectories

For visual inspection only, the figure shows the lowest original cost among passing paths for each
of the three focal methods, which may come from different seeds. Endpoints use circles and diamonds.
The piano trace is its center. The Panda trace projects the tool onto the tabletop. A projected
overlap need not imply a collision. The table identifies the selected runs."""),
        code("""display(Image(filename=str(folder / "paths.png"), width=980, alt="Lowest-cost passing paths for the three focal schedules on the five tasks."))
analysis.show_table(pd.read_csv(folder / "plotted_paths.csv").round(5))"""),
        md("""## 9. Development sensitivity

The exploratory grid varies maximum slack and the number of stalled batches needed to reach it.
Each setting uses five development seeds (0–4) on mountain and slalom, capped at 1,000 extensions.
The integration pilot crosses all four planar maps with 1,000, 3,000 and 10,000 extensions
and seeds 0–2. Six grid rows reuse pilot runs at ε = 0.20 and saturation 5 on mountain and
slalom. Neither development stage
enters the test comparisons. These small samples cannot establish a generally optimal setting."""),
        code("""grid = pd.read_csv(folder / "sensitivity.csv")
analysis.show_table(analysis.sensitivity(grid).round(4))"""),
    ]
    # Stable IDs keep diffs focused on changes to the protocol.
    for index, cell in enumerate(cells):
        cell["id"] = f"bound-study-{index:02d}"
    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}
        },
    )


def _reading_copy(notebook, destination):
    from bs4 import BeautifulSoup
    from nbconvert import HTMLExporter

    html, _ = HTMLExporter(template_name="classic", exclude_input=True).from_notebook_node(notebook)
    page = BeautifulSoup(html, "html.parser")
    for tag in page.select("script, link[rel=stylesheet]"):
        tag.decompose()
    title = page.title
    if title is not None:
        title.string = "AORRTC cost bounds on shared tasks | Duvan Mendoza"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(str(page), encoding="utf-8")


def export(folder: Path) -> None:
    """Regenerate tables and figures once all runs and geometric checks are available."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if not manifest["complete"] or not (folder / "geometry_summary.csv").exists():
        raise ValueError("Run the complete experiment and geometry audit before publishing")
    runs = load_runs(folder / "runs.csv")
    if set(runs.source_hash) != {manifest["source_hash"]}:
        raise ValueError("Frozen runs and manifest disagree")
    events = load_events(folder / "events.csv.gz", runs)
    reference = runs[runs.stage == "reference"]
    tables = {
        "summary": summaries(runs),
        "vs_original": summaries(runs, "original"),
        "accounting": accounting(runs, events),
        "convergence": convergence(runs, events),
        "sensitivity_summary": sensitivity(pd.read_csv(folder / "sensitivity.csv")),
    }
    folders = {}
    for map_name in reference["map"].unique():
        task = {"slalom": "piano", "table_pick": "panda"}.get(map_name, "moonwalker")
        subdir = folder.parent / f"{task}_bound_relaxation_{map_name}"
        subdir.mkdir(exist_ok=True, parents=True)
        folders[map_name] = subdir
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", index=False)
        for map_name, subdir in folders.items():
            subset = table[table["map"] == map_name]
            if not subset.empty and name != "convergence":
                subset.to_csv(subdir / f"{name}.csv", index=False)
    plots.map_overview(folder)
    plots.savings(tables["summary"], tables["vs_original"], folder)
    plots.convergence(tables["convergence"], folder, folders)
    plots.trajectories(reference, folder, folders)
    print(
        f"Analysis used {len(runs)} test runs, including {len(reference)} at the reference deadline"
    )


def main():
    """Publish frozen assets and a readable HTML copy after exercising all notebook cells."""
    export(OUT)
    notebook = build_notebook()
    nbformat.validate(notebook)
    # Keep outputs in the offline HTML and the frozen folders, as required by
    # the team's notebook protocol. The committed notebook stays executable.
    nbformat.write(notebook, ROOT / "notebooks/07_bound_relaxation.ipynb")
    _execute(notebook)
    _reading_copy(notebook, ROOT / "results/runs/Duvan_Mendoza_AORRTC_07.html")


if __name__ == "__main__":
    main()
