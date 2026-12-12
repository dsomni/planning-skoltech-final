"""Rebuild frozen relaxation figures, statistics and an executed notebook without rerunning planners.

From the repository root, run: python scripts/analyze_relaxation.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/relaxation"
sys.path.insert(0, str(ROOT / "src"))
from planbench.eval.stats import clopper_pearson  # noqa: E402

LABELS = {
    "original": "Original",
    "strict": "Strict batches",
    "fixed05": "Fixed 5%",
    "fixed10": "Fixed 10%",
    "fixed20": "Fixed 20%",
    "stagnation": "Stagnation",
    "adaptive": "Adaptive",
}
COLORS = dict(
    zip(
        LABELS,
        ["#758394", "#1a3457", "#d9a14e", "#c56e27", "#9d3f32", "#8057b6", "#00836f"],
        strict=True,
    )
)
ENV = {
    "moonwalker": "Moonwalker",
    "se2": "SE(2) piano",
    "maze": "PointMaze",
    "panda": "Franka Panda",
}
GROUP = ["split", "environment", "mode", "budget"]
PAIR = [*GROUP, "query", "seed"]
DRAWS = 2000


def load_runs(path: Path, reference: str = "strict") -> pd.DataFrame:
    """Check independent-run keys and pair with the requested strict control."""
    data = pd.read_csv(path, dtype={"run_id": str, "source_hash": str, "git_sha": str})
    if data.empty or data.duplicated([*PAIR, "variant"]).any():
        raise ValueError(f"{path} must contain one row per query, seed, method and budget.")
    if not set(data.variant) <= LABELS.keys() or not set(data.environment) <= ENV.keys():
        raise ValueError("Unknown algorithm or environment in the frozen run export.")
    if not data.solved.isin([True, False]).all():
        raise ValueError("Each row needs a deadline-aware boolean solved flag.")
    if not np.isfinite(data.loc[data.solved, "final_cost"]).all():
        raise ValueError("A solved run has no finite validated cost.")
    data.loc[~data.solved, "final_cost"] = np.nan
    control = data.loc[data.variant == reference, [*PAIR, "final_cost"]]
    if len(control) != len(data[PAIR].drop_duplicates()):
        raise ValueError(f"Missing control rows for {reference}")
    data = data.merge(
        control.rename(columns={"final_cost": "strict_cost"}), on=PAIR, how="left", validate="m:1"
    )
    # Positive savings mean a lower cost than the control for that exact query and seed.
    data["saving_pct"] = 100 * (1 - data.final_cost / data.strict_cost.where(data.strict_cost > 0))
    return data


def _median_ci(values, resamples):
    # Query geometry stays fixed. Resample whole seed rows, preserving the same
    # query/seed matches across policies and conditioning only cost on success.
    if not np.isfinite(values).any():
        return np.nan, np.nan, np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        draws = np.nanmedian(values[resamples], axis=(1, 2))
    bounds = np.nanquantile(draws, [0.025, 0.975])
    return np.nanmedian(values), *bounds


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize every variant at each budget, preserving unsuccessful pairs in coverage."""
    rows = []
    rng = np.random.default_rng(20261212)
    for keys, block in data.groupby(GROUP, sort=True):
        assert isinstance(keys, tuple)
        seeds = np.sort(block.seed.unique())
        draws = rng.integers(len(seeds), size=(DRAWS, len(seeds)))
        for variant, group in block.groupby("variant"):
            count = len(group)
            solved = int(group.solved.sum())
            lo, hi = clopper_pearson(solved, count)
            paired = group.saving_pct.dropna()
            wins, losses = int((paired > 1e-8).sum()), int((paired < -1e-8).sum())
            row = dict(zip(GROUP, keys, strict=True))
            row.update(
                variant=variant,
                runs=count,
                seeds=group.seed.nunique(),
                queries=group["query"].nunique(),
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
            )
            if row["converted"] > row["candidates"]:
                raise ValueError("A shortcut conversion requires an over-bound candidate.")
            for column in [
                "final_cost",
                "saving_pct",
                "first_solution_time",
                "shortcut_time",
                "collision_checks",
            ]:
                matrix = group.pivot(index="seed", columns="query", values=column).reindex(seeds)
                if column == "first_solution_time":
                    matrix = matrix.where(
                        group.pivot(index="seed", columns="query", values="solved")
                    )
                median, low, high = _median_ci(matrix.to_numpy(dtype=float), draws)
                row[column], row[column + "_low"], row[column + "_high"] = median, low, high
            rows.append(row)
    result = pd.DataFrame(rows)
    result["variant"] = pd.Categorical(result.variant, categories=list(LABELS), ordered=True)
    return result.sort_values([*GROUP, "variant"]).reset_index(drop=True)


def focus_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Choose one comparable horizon for the main figures, with a work-only pilot fallback."""
    # Prefer the largest time budget on held-out queries. A pilot-only export
    # instead shows the largest available development work budget, explicitly labeled.
    selected = data[data.split == ("test" if "test" in set(data.split) else "dev")]
    selected = selected[selected["mode"] == ("time" if "time" in set(selected["mode"]) else "work")]
    return selected[selected.budget == selected.budget.max()]


def setting(frame):
    """Format the split and common budget of a selected block."""
    row = frame.iloc[0]
    split = "Held-out" if row.split == "test" else "Development"
    budget = f"{row.budget:g} s" if row["mode"] == "time" else f"{row.budget:,.0f} extensions"
    return f"{split}  /  {budget}"


def _panels(frame, height=3.0):
    names = [name for name in ENV if name in set(frame.environment)]
    cols = min(2, len(names))
    rows = (len(names) + cols - 1) // cols
    fig, grid = plt.subplots(
        rows, cols, figsize=(5.65 * cols, height * rows), squeeze=False, layout="constrained"
    )
    for unused in grid.flat[len(names) :]:
        unused.remove()
    return fig, list(zip(names, grid.flat, strict=False))


def _finish(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=155, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def boxplots(selected, directory):
    """Show every policy's conditional costs in the same order, including empty groups."""
    fig, panels = _panels(selected, 3.45)
    for env, ax in panels:
        part = selected[selected.environment == env]
        methods = [v for v in LABELS if v in set(part.variant)]
        series = [part.loc[part.variant == v, "final_cost"].dropna().to_numpy() for v in methods]
        labels = [
            f"{LABELS[v]}  ({len(values)})" for v, values in zip(methods, series, strict=True)
        ]
        bp = ax.boxplot(
            series,
            orientation="horizontal",
            patch_artist=True,
            tick_labels=labels,
            medianprops={"color": "#101c30", "linewidth": 1.6},
            flierprops={"markersize": 3, "markeredgecolor": "#8592a4"},
        )
        for box, v in zip(bp["boxes"], methods, strict=True):
            box.set(facecolor=COLORS[v], alpha=0.7, edgecolor=COLORS[v])
        ax.invert_yaxis()
        ax.set_title(ENV[env], loc="left")
        ax.set_xlabel("Validated path cost   /   lower is better")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle(f"{setting(selected)}  •  Cost among solved runs (n)", fontweight="bold")
    _finish(fig, directory, "cost_distributions")


def convergence(selected, directory):
    """Compute median and interquartile bands by reading events up to the stated budget."""
    archive = directory / "events.csv.gz"
    if not archive.exists():
        return False
    events = pd.read_csv(archive, dtype={"run_id": str})
    selected_events = events[events.run_id.isin(selected.run_id)]
    event_groups = {rid: trace for rid, trace in selected_events.groupby("run_id")}
    mode = selected.iloc[0]["mode"]
    limit = selected.iloc[0].budget
    grid = np.linspace(0.0, limit, 101)[1:]
    fig, panels = _panels(selected, 3.45)
    rows = []
    for env, ax in panels:
        part = selected[selected.environment == env]
        for variant in ["original", "strict", "fixed10", "stagnation", "adaptive"]:
            subset = part[part.variant == variant]
            if not len(subset):
                continue
            matrix = np.full((len(subset), len(grid)), np.nan)
            for i, record in enumerate(subset.itertuples()):
                if not record.solved:
                    continue
                trace = event_groups[record.run_id]
                # The last improvement no later than the checkpoint is the current incumbent.
                index = np.searchsorted(trace[mode].to_numpy(), grid, side="right") - 1
                ok = index >= 0
                matrix[i, ok] = trace.cost.to_numpy()[index[ok]]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="All-NaN slice encountered")
                q1, med, q3 = np.nanquantile(matrix, [0.25, 0.5, 0.75], axis=0)
            for j, at in enumerate(grid):
                rows.append(
                    dict(
                        environment=env,
                        variant=variant,
                        split=part.iloc[0].split,
                        mode=mode,
                        budget=limit,
                        checkpoint=at,
                        solved=np.isfinite(matrix[:, j]).sum(),
                        runs=len(subset),
                        q25=q1[j],
                        median=med[j],
                        q75=q3[j],
                    )
                )
            ax.fill_between(grid, q1, q3, color=COLORS[variant], alpha=0.075, linewidth=0)
            ax.plot(
                grid,
                med,
                color=COLORS[variant],
                label=LABELS[variant],
                linewidth=2 if variant == "adaptive" else 1.45,
                linestyle="--" if variant == "original" else "-",
            )
        ax.set(
            xlabel="Elapsed time (s)" if mode == "time" else "Extension attempts",
            ylabel="Median path cost",
            xlim=(0, limit),
        )
        ax.set_title(ENV[env], loc="left")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"{setting(selected)}  •  Cost after the first solution", fontweight="bold")
    pd.DataFrame(rows).to_csv(directory / "convergence.csv", index=False)
    _finish(fig, directory, "convergence")
    return True


def heatmap(directory):
    """Render the separate adaptive-policy development sweep without tuning on test queries."""
    path = directory / "sensitivity.csv"
    if not path.exists():
        return False
    data = pd.read_csv(path)
    if data.duplicated(["environment", "query", "seed", "epsilon", "saturation"]).any():
        raise ValueError("Duplicate adaptive sensitivity result")
    if data.empty:
        return False
    data.loc[~data.solved, "final_cost"] = np.nan
    # For each setting, use the same paired-seed uncertainty calculation as the main study.
    rows = []
    rng = np.random.default_rng(20261212)
    for keys, block in data.groupby([*GROUP, "query"]):
        assert isinstance(keys, tuple)
        seeds = np.sort(block.seed.unique())
        draws = rng.integers(len(seeds), size=(DRAWS, len(seeds)))
        for setting_key, cell in block.groupby(["epsilon", "saturation"]):
            assert isinstance(setting_key, tuple)
            eps, sat = setting_key
            panel = cell.set_index("seed").reindex(seeds)[["final_cost"]].to_numpy(dtype=float)
            med, low, high = _median_ci(panel, draws)
            n = int(cell.solved.sum())
            solve_low, solve_high = clopper_pearson(n, len(cell))
            rows.append(
                dict(zip([*GROUP, "query"], keys, strict=True))
                | {
                    "epsilon": eps,
                    "saturation": sat,
                    "runs": len(cell),
                    "solved": n,
                    "solve_low": solve_low,
                    "solve_high": solve_high,
                    "median_cost": med,
                    "cost_low": low,
                    "cost_high": high,
                }
            )
    pd.DataFrame(rows).to_csv(directory / "sensitivity_summary.csv", index=False)
    fig, panels = _panels(data, 3.25)
    for env, ax in panels:
        part = data[data.environment == env]
        table = part.groupby(["epsilon", "saturation"]).final_cost.median().unstack()
        image = ax.imshow(table, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(table.columns)), [f"{s:g}" for s in table.columns])
        ax.set_yticks(range(len(table.index)), [f"{s:.0%}" for s in table.index])
        ax.set(xlabel="Stalled batches to saturation", ylabel="Maximum relaxation")
        ax.set_title(ENV[env], loc="left")
        for (i, j), value in np.ndenumerate(table.to_numpy()):
            label = f"{value:.3f}" if np.isfinite(value) else "—"
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if image.norm(value) > 0.57 else "#17324d",
                fontsize=11,
            )
        fig.colorbar(image, ax=ax, shrink=0.84, format="%.3f")
    fig.suptitle(f"{setting(data)}  •  Median adaptive cost", fontweight="bold")
    _finish(fig, directory, "sensitivity")
    return True


def trajectories(selected, directory):
    """Plot one common query and seed with its actual space, obstacles and endpoints."""
    path = directory / "trajectories.json"
    if not path.exists():
        return False
    from planbench.envs.relaxation_queries import make_query

    paths = {r["run_id"]: r["path"] for r in json.loads(path.read_text()) if r.get("path")}
    chosen = selected[
        selected.run_id.isin(paths) & selected.environment.isin(["moonwalker", "se2"])
    ]
    chosen = chosen[chosen.variant.isin(["original", "strict", "adaptive"])]
    failed = set()
    if (directory / "geometry_checks.csv").exists():
        checks = pd.read_csv(directory / "geometry_checks.csv", dtype={"run_id": str})
        failed = set(checks.loc[checks.solved & ~checks.passed, "run_id"])
    if not len(chosen):
        return False
    fig, panels = _panels(chosen, 4.65)
    for env, ax in panels:
        subset = chosen[chosen.environment == env].sort_values(["query", "seed"])
        first = subset.iloc[0]
        task = make_query(env, first.split, int(first["query"]))
        draw = getattr(task.space, "draw_background", None)
        if not callable(draw):
            raise TypeError("The plotted task needs a background renderer")
        draw(ax)
        subset = subset[(subset["query"] == first["query"]) & (subset.seed == first.seed)]
        for row in subset.itertuples():
            states = np.array(paths[row.run_id])
            ax.plot(
                *states[:, :2].T,
                color=COLORS[row.variant],
                lw=2.2,
                zorder=5,
                linestyle={"strict": "--", "original": ":", "adaptive": "-"}[row.variant],
                label=f"{LABELS[row.variant]}  {row.final_cost:.3f}"
                + ("  (fails finer check)" if row.run_id in failed else ""),
            )
        ax.scatter(*task.start[:2], s=45, c="#113451", edgecolor="white", zorder=7)
        ax.scatter(*task.goal[:2], s=52, marker="D", c="#dd833c", edgecolor="white", zorder=7)
        ax.set_title(f"{ENV[env]}  /  query {first['query']}, seed {first.seed}", loc="left")
        ax.set(xlabel="x (m)", ylabel="y (m)")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.95)
    fig.suptitle(f"{setting(chosen)}  •  One matched example", fontweight="bold")
    _finish(fig, directory, "paths")
    return True


def _interval(row, column, digits=2, scale=1):
    values = [row[column + s] * scale for s in ("", "_low", "_high")]
    if not np.isfinite(values[0]):
        return "—"
    mid, lo, hi = (f"{v:.{digits}f}" for v in values)
    return f"{mid} [{lo}, {hi}]"


def comparison(summary):
    """Format the two primary endpoints with their denominators and intervals."""
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "Task": ENV[row.environment],
                "Method": LABELS[row.variant],
                "Solved": f"{row.solved}/{row.runs}",
                "Rate % [95% CI]": f"{100 * row.solve_rate:.1f} [{100 * row.solve_low:.1f}, {100 * row.solve_high:.1f}]",
                "Cost [95% CI]": _interval(row, "final_cost", 3),
                "Paired savings % [95% CI]": _interval(row, "saving_pct"),
                "Win / tie / loss": f"{row.wins} / {row.ties} / {row.losses}",
            }
        )
    return pd.DataFrame(rows)


def findings(summary, complete):
    """Describe the primary comparison without interpreting incomplete exports as final."""
    if not complete:
        return "Partial export. Wait for all scheduled runs before interpreting these differences."
    sentences = []
    for _, row in summary[summary.variant == "adaptive"].iterrows():
        if not row.pairs:
            sentences.append(f"{ENV[row.environment]} has no jointly solved pairs.")
            continue
        if row.saving_pct_low > 0:
            inference = "The interval favors adaptive relaxation."
        elif row.saving_pct_high < 0:
            inference = "The interval favors strict batches."
        else:
            inference = "The interval includes zero."
        sentences.append(
            f"{ENV[row.environment]} had {row.pairs} jointly solved pairs. "
            f"Median adaptive savings were {row.saving_pct:+.3f}% "
            f"(95% interval {row.saving_pct_low:+.3f}% to {row.saving_pct_high:+.3f}%). "
            f"{inference}"
        )
    return "\n".join(sentences)


def recommendation(focus, switch, checked):
    """Relate the matched restart comparison to the practical baseline choice."""
    for table, control in [(focus, "strict batches"), (switch, "the original schedule")]:
        adaptive = table[(table.variant == "adaptive") & (table.pairs > 0)]
        better = adaptive[adaptive.saving_pct_low > 0]
        worse = adaptive[adaptive.saving_pct_high < 0]
        print(
            f"Against {control}, the adaptive savings interval lies above zero in "
            f"{len(better)} of {len(adaptive)} tasks and below zero in {len(worse)}."
        )
        if control == "the original schedule" and len(adaptive) and better.empty:
            print("Keep the original schedule as the default for these budgets.")
    for row in focus[focus.variant == "adaptive"].itertuples():
        if row.activated_runs == 0:
            print(f"{ENV[row.environment]} never activated adaptive slack. Its effect is untested.")
    failed = int((checked.solved - checked.passed).sum())
    print(f"The finer checks rejected {failed} of {checked.solved.sum()} returned paths.")


def diagnostics(summary):
    """Report separate counts for triggering the rule and converting a raw candidate."""
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            {
                "Task": ENV[row.environment],
                "Method": LABELS[row.variant],
                "Runs activated": f"{row.activated_runs}/{row.runs}",
                "Relaxed batches": row.activations,
                "Conversions / candidates": f"{row.converted}/{row.candidates}"
                if row.candidates
                else "—",
                "First solution, ms [95% CI]": _interval(row, "first_solution_time", 1, 1000),
                "Shortcuts, ms [95% CI]": _interval(row, "shortcut_time", 1, 1000),
                "Collision checks [95% CI]": _interval(row, "collision_checks", 0),
            }
        )
    return pd.DataFrame(rows)


def design(data):
    """Display actual coverage, independent of how many stages have finished."""
    rows = []
    for (split, env, mode), group in data.groupby(["split", "environment", "mode"]):
        seeds = sorted(int(x) for x in group.seed.unique())
        sequence = (
            f"{seeds[0]}–{seeds[-1]}"
            if len(seeds) > 1 and seeds[-1] - seeds[0] + 1 == len(seeds)
            else ", ".join(map(str, seeds))
        )
        rows.append(
            {
                "Split": split,
                "Task": ENV[env],
                "Query IDs": ", ".join(map(str, sorted(group["query"].unique()))),
                "Seeds": f"{len(seeds)} ({sequence})",
                "Budget": ", ".join(f"{n:g}" for n in sorted(group.budget.unique()))
                + (" s" if mode == "time" else " extensions"),
                "Policies": group.variant.nunique(),
                "Runs": len(group),
                "Unsolved": int((~group.solved).sum()),
            }
        )
    return pd.DataFrame(rows)


def query_table(tasks):
    """Show the input configurations exported alongside the run records."""
    rows = []
    for name, spec in sorted(tasks.items()):
        meta, space = spec["meta"], spec["space"]
        env = meta["environment"]
        if env == "moonwalker":
            detail = f"hill obstacles {space['obstacles']}"
        elif env == "se2":
            detail = f"{space['width']} × {space['height']} m, obstruction {space['obstacles']}"
        elif env == "maze":
            detail = f"{space['env_id']}, reset {space['seed']}"
        else:
            detail = f"{meta['problem']} / {meta['scene']} / {meta['request']}"
        rows.append(
            {
                "Query": name,
                "Start": str(np.round(spec["start"], 3).tolist()),
                "Goal": str(np.round(spec["goal"], 3).tolist()),
                "Geometry": detail,
            }
        )
    return pd.DataFrame(rows)


def show_table(frame):
    """Display a compact HTML table with no synthetic row index."""
    from IPython.display import HTML, display

    with pd.option_context("display.max_colwidth", None):
        display(HTML(frame.to_html(index=False, border=0, classes="dataframe")))


def _execute(notebook):
    # IPython's in-process display publisher captures actual rich outputs without
    # a network service or a separately installed Jupyter kernel.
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
            cell.outputs.append(
                nbformat.v4.new_output("stream", name="stderr", text=capture.stderr)
            )
        for output in capture.outputs:
            cell.outputs.append(
                nbformat.v4.new_output("display_data", data=output.data, metadata=output.metadata)
            )
    nbformat.validate(notebook)


def build_notebook(figures):
    """Execute the notebook from exported artifacts and leave every analysis cell rerunnable."""
    md, code = nbformat.v4.new_markdown_cell, nbformat.v4.new_code_cell
    cells = [
        md(r"""# When does a looser search bound pay off?
**AORRTC · Planning Algorithms · Duvan Mendoza**

Allowing a search to return a longer path can help if simplification saves more than the excess cost.
This experiment measures both how often that happens and whether the best validated cost improves
under the same budget.

**Primary comparison.** Compare adaptive bounds with strict batches to separate relaxation from
tree restarts. Compare strict batches with the unbatched strict reference to measure the effect of
batching itself. Every policy shares the initial unbounded search, exact edge costs, and simplifier.
Only lower evaluated costs can replace the incumbent.

| Policy | Search limit for a current best cost *C* |
|---|---|
| Original | *C*, without a batch cap |
| Strict batches | *C*, at most 128 extension attempts per batch |
| Fixed | (1 + ε) × *C*, with ε equal to 5%, 10% or 20% |
| Stagnation | One batch at 1.10 × *C* after two stalled batches, then return to *C* |
| Adaptive | *C* × [1 + 0.20 × min(1, *s*/5) × (1 − *f*)] |

Here *s* counts stalled batches and *f* is the fraction of time or work already spent.
The last three policies use the same batch cap as the strict control. Each horizon has a separate run
because its length enters the adaptive rule. All variants use the same path validation and deadline
checks in this branch. The original label denotes the original search policy with those shared checks.
Finite batches may restrict exploration. No asymptotic guarantee is assumed here."""),
        md("""## 1. Experiment coverage
The inputs are frozen exports of the project's RunStore. Running these cells only reads the exports.
The configuration and source fingerprint identify the local implementation, including uncommitted changes."""),
        code("""import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Image, display

root = Path.cwd()
if root.name == "notebooks":
    root = root.parent
sys.path.insert(0, str(root))
from scripts import analyze_relaxation as analysis

folder = root / "results/frozen/relaxation"
runs = analysis.load_runs(folder / "runs.csv")
summary = analysis.summarize(runs)
manifest = json.loads((folder / "manifest.json").read_text())
print("Machine", manifest["machine"])
print("Git revision(s)", runs.git_sha.unique().tolist(), "dirty =", runs.git_dirty.any())
print("Source fingerprint", manifest["source_hash"])
print("Complete export for selected stages", manifest["complete"])
print("Shared settings", manifest["config"]["common"])
analysis.show_table(analysis.design(runs))"""),
        md("""The start and goal of each fixed query are shown below, rounded to three decimals.
Coordinates use meters and radians. Full geometry and unrounded values are available in `queries.json`."""),
        code("""queries = json.loads((folder / "queries.json").read_text())
analysis.show_table(analysis.query_table(queries))"""),
        md("""## 2. Matched cost and solve rate
Every run contributes to the solve-rate denominator. A deadline miss or invalid path is a failure.
Cost medians use valid solutions only. For each query and seed solved by both methods,
**savings = 100 × (1 − variant cost / strict-batch cost)**. Positive values favor the variant.
A win or loss requires a difference above 10⁻⁸ percentage points. The paired counts show exactly
how many comparisons were possible.

Brackets show 95% intervals. The percentile bootstrap resamples whole seeds 2,000 times, preserving
their fixed queries and method pairs. Thus the intervals describe seed variation on the tested queries.
Clopper–Pearson solve intervals are descriptive binomial intervals. Shared seeds and task heterogeneity
limit their interpretation. Compare methods within the same environment and budget."""),
        code("""focus = analysis.focus_rows(summary)
print(analysis.setting(focus))
print(analysis.findings(focus, manifest["complete"]))
analysis.show_table(analysis.comparison(focus))"""),
        md("""### Is switching from the original schedule worthwhile?
The secondary comparison below pairs each adaptive run directly with the unbatched strict reference.
This changes both the batch cap and the search bound. It measures the overall change a user
would see when switching policies. All following sections return to the batched control."""),
        code("""unbatched = analysis.load_runs(folder / "runs.csv", reference="original")
switch = analysis.focus_rows(analysis.summarize(unbatched))
analysis.show_table(analysis.comparison(switch[switch.variant == "adaptive"]))"""),
    ]
    if "cost_distributions" in figures:
        cells.extend(
            [
                md("""Boxes span the middle half of solved costs. Whiskers extend to points within 1.5 interquartile
ranges and the remaining points are shown individually. Parentheses give the number of solved runs."""),
                code(
                    'display(Image(filename=str(folder / "cost_distributions.png"), width=980, alt="Final path cost distributions for seven policies in four environments."))'
                ),
            ]
        )
    if "convergence" in figures:
        cells.extend(
            [
                md("""## 3. Progress within a run
The curves sample the latest accepted improvement at 100 checkpoints within the displayed budget.
Each line is the median across runs already solved at that checkpoint. Bands span the middle 50%.
The set of solved runs can change, so the median may rise even when individual costs only fall.
The figure includes one representative fixed policy. Per-checkpoint denominators are in `convergence.csv`."""),
                code(
                    'display(Image(filename=str(folder / "convergence.png"), width=980, alt="Median accepted cost over one second with interquartile bands by task."))'
                ),
            ]
        )
    cells.extend(
        [
            md("""## 4. What happened during refinement?
An activation is a batch with a relaxed bound. A conversion occurs when simplification turns an
over-bound raw candidate into a strict improvement. A dash means no such candidates appeared.
Timing and collision counts are medians. First-solution time is conditional on success.
Shortcut time includes simplification across the full run."""),
            code("analysis.show_table(analysis.diagnostics(focus))"),
        ]
    )
    if "paths" in figures:
        cells.extend(
            [
                md("""### Matched paths
Dots mark the start and diamonds the goal. The SE(2) plot shows the center of the rotating rectangle.
These examples use a fixed query and seed for illustration. A label flags any path that failed
the finer check in section 7. The tables aggregate all available seeds."""),
                code(
                    'display(Image(filename=str(folder / "paths.png"), width=980, alt="Matched paths around the hill and the L-shaped corner for query 0, seed 100."))'
                ),
            ]
        )
    if "sensitivity" in figures:
        cells.extend(
            [
                md("""## 5. Adaptive sensitivity on development queries
This exploratory grid varies the maximum relaxation and the number of stalled batches to reach it.
Each panel uses its own color scale. Cells show median cost among valid runs. Lower is better.
The grid covers one query per environment. Its 95% intervals are in `sensitivity_summary.csv`.
The grid cannot establish a generally optimal parameter setting.
A setting shared with the main pilot can reuse the same RunStore records."""),
                code("""sweep = pd.read_csv(folder / "sensitivity.csv")
print("Query IDs", sorted(sweep["query"].unique().tolist()), "seeds", sorted(sweep.seed.unique().tolist()))
print("Solved", int(sweep.solved.sum()), "of", len(sweep))
display(Image(filename=str(folder / "sensitivity.png"), width=980, alt="Median cost for nine adaptive settings on Moonwalker and the piano task."))"""),
            ]
        )
    cells.extend(
        [
            md("""## 6. Other budgets and interpretation
Check whether the direction of the adaptive effect changes between development and held-out queries
or between time and work limits. A work budget counts extensions. It does not fix simplification or
collision-checking time. Wall-clock scores depend on the machine and concurrent workload.
Intervals that straddle zero leave the direction uncertain. Comparisons are descriptive across several
policies and environments. A high conversion count alone cannot show that the extra searches paid off.

The table below keeps only the adaptive policy, paired against strict batches at every budget.
The full seven-policy breakdown is in `summary.csv`."""),
            code("""adaptive = summary[summary.variant == "adaptive"]
compact = analysis.comparison(adaptive)
compact.insert(0, "Split", adaptive.split.tolist())
compact.insert(1, "Limit", [f"{r.budget:g} s" if r.mode == "time" else f"{r.budget:,.0f} ext." for r in adaptive.itertuples()])
analysis.show_table(compact.drop(columns=["Method"]))"""),
        ]
    )
    if (OUT / "geometry_summary.csv").exists() and (OUT / "panda_endpoints.csv").exists():
        cells.extend(
            [
                md("""## 7. Geometry checks after the experiment
The tables above use the repository's original geometry and cost resolution. For the one-second
test we also rechecked the last path from every solved run, with no replanning or fallback to an earlier path.
Moonwalker uses 32-point quadrature on panels of at most 0.125 m, checked against 0.25 m panels.
The piano check samples the rotating rectangle eight times as densely. PointMaze uses exact line
distance to every wall rectangle. Panda adds midpoints to the sphere model's collision checks.
The sampled checks cannot certify continuous collision freedom. Positive savings favor the method
over strict batches among pairs passing both checks. The last two columns repeat the comparison
against the unbatched original. Each reference has its own set of passing pairs."""),
                code("""checked = pd.read_csv(folder / "geometry_summary.csv")
analysis.show_table(checked[["environment", "variant", "attempted", "solved", "passed", "rescored_median",
                             "pairs", "paired_saving_pct", "original_pairs", "vs_original_pct"]].round(4))
print("Maximum terrain panel discrepancy", checked.max_panel_difference.max())"""),
                md("""The endpoint screen covers 100 requests in each of four Panda families. The existing
sphere backend rejected every goal in bookshelf_small and table_pick. The held-out test therefore
uses box 2 and cage 3 and 4. These are three requests within two families. Excluded requests do
not enter solve rates, and this subset does not reproduce the full manipulation benchmark."""),
                code("""screen = pd.read_csv(folder / "panda_endpoints.csv")
analysis.show_table(screen.groupby("family")[["valid_start", "valid_goal", "both_valid"]].sum().reset_index())"""),
                md("""## 8. Decision for the tested budgets
The matched control measures what relaxation adds after imposing restarts. The original reference
measures whether the whole change pays off. An interval containing zero leaves the direction
uncertain. Results apply to these queries and this machine. A longer budget would be needed to
study policies that rarely reach refinement."""),
                code("analysis.recommendation(focus, switch, checked)"),
            ]
        )
    if (OUT / "panda_work/geometry_summary.csv").exists():
        cells.extend(
            [
                md("""## 9. Exploratory follow-up on Panda
The one-second experiment ended before adaptive slack activated. To test whether refinement
would occur given more work, we then compared three policies with a cap of 1,000 extension attempts.
The three requests and seeds 100–119 are the same. This follow-up was chosen after seeing
the initial results. Its 180 runs are separate from the main study. The first table uses
strict batches as the control. The final table applies the denser geometry check.

The cap is an upper limit. A search stops early with `sampling_stalled` if it finds no usable sample
in 1,000 draws and makes no extension progress. Such a run retains any earlier solution.
The `timeout` status here indicates exhaustion of the extension allowance."""),
                code("""supplement = folder / "panda_work"
panda_runs = analysis.load_runs(supplement / "runs.csv")
panda = analysis.summarize(panda_runs)
analysis.show_table(analysis.comparison(panda))
analysis.show_table(analysis.diagnostics(panda))
stops = pd.crosstab(panda_runs.variant, panda_runs.status)
stops["Median extensions"] = panda_runs.groupby("variant").iterations.median()
analysis.show_table(stops.reset_index())
analysis.show_table(pd.read_csv(supplement / "geometry_summary.csv").round(4))"""),
            ]
        )
    notebook = nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "language": "python", "display_name": "Python 3"}
        },
    )
    _execute(notebook)
    nbformat.write(notebook, ROOT / "notebooks/05_bound_relaxation.ipynb")
    _reading_copy(notebook)


def _reading_copy(notebook):
    """Make a local, script-free HTML copy with embedded plots and alternative text."""
    from bs4 import BeautifulSoup
    from nbconvert import HTMLExporter

    html, _ = HTMLExporter(template_name="classic", exclude_input=True).from_notebook_node(notebook)
    page = BeautifulSoup(html, "html.parser")
    # The static tables and images need none of the template's JS libraries.
    for tag in page.select("script, link[rel=stylesheet]"):
        tag.decompose()
    title = page.title
    if title is not None:
        title.string = "AORRTC cost bounds | Duvan Mendoza"
    destination = ROOT / "results/runs/Duvan_Mendoza_AORRTC.html"
    destination.parent.mkdir(exist_ok=True, parents=True)
    destination.write_text(str(page), encoding="utf-8")


def main():
    """Compute tables and render figures from a complete or partial RunStore export."""
    data = load_runs(OUT / "runs.csv")
    manifest = json.loads((OUT / "manifest.json").read_text())
    if manifest["main_runs"] != len(data) or set(data.source_hash) != {manifest["source_hash"]}:
        raise ValueError("Run table and manifest disagree. Export a consistent snapshot first.")
    summary = summarize(data)
    summary.to_csv(OUT / "summary.csv", index=False)
    unbatched = summarize(load_runs(OUT / "runs.csv", reference="original"))
    unbatched.to_csv(OUT / "vs_original.csv", index=False)
    supplement = OUT / "panda_work"
    if (supplement / "runs.csv").exists():
        for reference, filename in [("strict", "summary.csv"), ("original", "vs_original.csv")]:
            runs = load_runs(supplement / "runs.csv", reference=reference)
            if set(runs.source_hash) != {manifest["source_hash"]}:
                raise ValueError("The Panda follow-up uses a different planner revision")
            summarize(runs).to_csv(supplement / filename, index=False)
    selected = focus_rows(data)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#17324d",
            "axes.edgecolor": "#a4b1bf",
            "axes.labelcolor": "#435567",
            "text.color": "#17324d",
            "xtick.color": "#435567",
            "ytick.color": "#435567",
        }
    )
    figures = {"cost_distributions"}
    boxplots(selected, OUT)
    if convergence(selected, OUT):
        figures.add("convergence")
    if heatmap(OUT):
        figures.add("sensitivity")
    if trajectories(selected, OUT):
        figures.add("paths")
    build_notebook(figures)
    print(f"Analyzed {len(data)} runs / {len(summary)} cells. Figures: {sorted(figures)}")


if __name__ == "__main__":
    main()
