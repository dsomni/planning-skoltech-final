"""Generate the LaTeX table inputs for the IDA-style cost-bound report."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frozen/07_bound_relaxation"
REPORT = ROOT / "report/relaxation_duvan"
MAPS = {
    "mountain": "Mountain",
    "serpentine": "Serpentine",
    "labyrinth": "Labyrinth",
    "slalom": "Slalom",
    "table_pick": "Table pick",
}
POLICIES = ["original", "strict", "fixed05", "fixed10", "fixed20", "stagnation", "adaptive"]


def _cell(value: float, digits: int = 2, signed: bool = False) -> str:
    """Keep missing pairs and censored medians distinct from zero."""
    if pd.isna(value):
        return "---"
    if np.isposinf(value):
        return r"$\infty$"
    value = round(value, digits)
    if value == 0:
        value = 0.0
    prefix = "+" if value > 0 and signed else ""
    return "$" + prefix + f"{value:.{digits}f}" + "$"


def _interval(row: pd.Series) -> str:
    """Show the signed point estimate and seed-bootstrap endpoints."""
    if not row.pairs:
        return "---"
    return (
        _cell(row.saving_pct, signed=True)
        + " ["
        + _cell(row.saving_pct_low)
        + ", "
        + _cell(row.saving_pct_high)
        + "]"
    )


def sign_checks(primary: pd.DataFrame) -> pd.DataFrame:
    """Supplement the paired median with exact two-sided win/loss tests across five tasks."""
    table = primary[primary.variant == "adaptive"].copy()
    table = table[["map", "pairs", "wins", "ties", "losses", "saving_pct"]]
    # The sign test conditions on non-ties. With no non-ties there is no
    # directional evidence, so the conservative p-value for that map is one.
    raw = np.array(
        [
            binomtest(r.wins, r.wins + r.losses, p=0.5).pvalue if r.wins + r.losses else 1.0
            for r in table.itertuples()
        ]
    )
    order = np.argsort(raw)
    adjusted = np.empty_like(raw)
    # Holm's step-down correction controls familywise error without assuming
    # independence between maps that share the same planner seeds.
    adjusted[order] = np.minimum(1, np.maximum.accumulate(raw[order] * np.arange(len(raw), 0, -1)))
    table["p_two_sided"] = raw
    table["p_holm"] = adjusted
    return table


def _reference(table: pd.DataFrame) -> pd.DataFrame:
    subset = table[table.stage == "reference"]
    if len(subset) != len(MAPS) * len(POLICIES) or not subset.runs.eq(20).all():
        raise ValueError("Expected 20 trials for each map and policy")
    indexed = subset.set_index(["map", "variant"])
    if not indexed.index.is_unique:
        raise ValueError("Duplicate policy summary for one task")
    return indexed


def main() -> None:
    """Write all quantitative tables from a complete, verified run export."""
    manifest = json.loads((OUT / "manifest.json").read_text())
    audit = json.loads((OUT / "audit.json").read_text())
    if not manifest["complete"] or audit["source_hash"] != manifest["source_hash"]:
        raise ValueError("Check the run export before building the report")
    runs = pd.read_csv(OUT / "runs.csv", dtype={"run_id": str})
    table = pd.read_csv(OUT / "summary.csv")
    strict = _reference(table)
    original = _reference(pd.read_csv(OUT / "vs_original.csv"))
    checks = pd.read_csv(OUT / "geometry_summary.csv").set_index(["map", "variant"])
    tests = sign_checks(strict.reset_index())
    tests.to_csv(OUT / "sign_checks.csv", index=False)
    tests = tests.set_index("map")
    if len(checks) != 35 or not checks.solved.sort_index().equals(strict.solved.sort_index()):
        raise ValueError("Geometry and analysis solve counts disagree")
    for index, row in strict.iterrows():
        assert isinstance(index, tuple)
        name, variant = index
        sample = runs[
            (runs.stage == "reference") & (runs.variant == variant) & (runs["map"] == name)
        ]
        if len(sample) != 20 or sample.solved.sum() != row.solved:
            raise ValueError("Analysis does not match the underlying sample")
        np.testing.assert_allclose(np.median(sample.final_cost.fillna(np.inf)), row.all_trial_cost)
    data = {
        "CostRows": [],
        "EffectRows": [],
        "BudgetRows": [],
        "CheckRows": [],
        "MechanismRows": [],
    }
    by_budget = table[table.variant == "adaptive"].set_index(["map", "stage", "budget"])
    for key, label in MAPS.items():
        a = strict.loc[(key, "adaptive")]
        b = original.loc[(key, "adaptive")]
        costs = [_cell(strict.loc[(key, v)].all_trial_cost, 3) for v in POLICIES]
        data["CostRows"].append([label, *costs])
        p = tests.loc[key, "p_holm"]
        data["EffectRows"].append(
            [
                label,
                f"{int(a.solved)}/20",
                _interval(a),
                _interval(b),
                f"{int(a.wins)}/{int(a.ties)}/{int(a.losses)}",
                _cell(p, 3) if p >= 0.001 else "$<0.001$",
            ]
        )

        def effect(stage, budget, name=key):
            point = by_budget.loc[(name, stage, budget)]
            return f"{_cell(point.saving_pct, signed=True)} ({int(point.pairs)})"

        data["BudgetRows"].append(
            [
                label,
                effect("short", 0.1),
                effect("short", 1.0),
                effect("reference", a.budget),
                effect("work", 1000),
            ]
        )
        data["MechanismRows"].append(
            [
                label,
                f"{int(a.activated_runs)}/20",
                f"{int(a.activations):,}",
                f"{int(a.candidates):,}",
                f"{int(a.converted):,}",
                _cell(a.shortcut_time, 3),
            ]
        )
        c = checks.loc[key]
        active = c.loc["adaptive"]
        data["CheckRows"].append(
            [
                label,
                f"{int(c.solved.sum())}/140",
                f"{int(c.passed.sum())}/{int(c.solved.sum())}",
                f"{int(active.passed)}/20",
                f"{int(active.pairs)}",
                _cell(active.paired_saving_pct, signed=True),
                _cell(active.vs_original_pct, signed=True),
            ]
        )
    lines = ["% Generated from RunStore exports by scripts/build_bound_report.py"]
    for macro, rows in data.items():
        lines.append(rf"\newcommand{{\{macro}}}{{%")
        lines.extend(" & ".join(row) + r" \\" for row in rows)
        lines.append("}")
    for macro, value in {
        "RunTotal": audit["unique_runs"],
        "SolvedTotal": checks.solved.sum(),
        "PassTotal": checks.passed.sum(),
        "RejectedTotal": (checks.solved - checks.passed).sum(),
        "PairsChecked": audit["paired_work_groups"],
        "ReplayCount": audit["work_traces_replayed"],
        "Workers": manifest["machine"]["workers"],
    }.items():
        lines.append(rf"\newcommand{{\{macro}}}{{{int(value):,}}}")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "tables.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
