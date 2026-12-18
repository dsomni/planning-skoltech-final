"""Compare every number in the result tables of main.tex with the saved result files of the team repository."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from make_figures import BOUND, FIXED

tex = (Path(__file__).resolve().parents[1] / "main.tex").read_text()


def rows(label):
    body = (
        tex.split(rf"\label{{{label}}}")[1]
        .split(r"\midrule", 1)[1]
        .split(r"\bottomrule")[0]
        .replace(r"\midrule", "")
    )
    out = {}
    for line in body.split(r"\\"):
        cells = [
            re.sub(r"\\textbf\{(.*?)\}", r"\1", c)
            .replace("$", "")
            .replace(r"\%", "")
            .replace(r"\,s", "")
            .replace("---", "--")
            .strip()
            for c in line.split("&")
        ]
        if len(cells) > 1:
            out[cells[0].replace(r"\astar{}", "AORRTC*").replace(r"\astar", "AORRTC*")] = cells[1:]
    return out


bad = checked = 0


def check(where, shown, value):
    global bad, checked
    checked += 1
    digits = len(shown.split(".")[1]) if "." in shown else 0
    if abs(float(shown) - value) > 0.5 * 10**-digits + 1e-3:
        bad += 1
        print("MISMATCH", where, shown, value)


maps = ("mountain", "serpentine", "labyrinth")
g = pd.read_csv(FIXED / "terrain" / "runs.csv")
best = g.groupby("map").cost.min()
for planner, cells in rows("tab:terrain").items():
    for i, m in enumerate(maps[:2]):
        median = g[(g.map == m) & (g.planner == planner)].cost.median()
        check((planner, m), cells[2 * i], median)
        check((planner, m, "gap"), cells[2 * i + 1], 100 * (median / best[m] - 1))

lab = maps[2]
for planner, cells in rows("tab:labyrinth").items():
    median = g[(g.map == lab) & (g.planner == planner)].cost.median()
    check((planner, lab), cells[0], median)
    check((planner, lab, "gap"), cells[1], 100 * (median / best[lab] - 1))

pilots = (
    pd.read_csv(FIXED / "pilots.csv").groupby(["study", "planner"])[["cost", "length"]].median()
)
for planner, cells in rows("tab:pilots").items():
    for study, (cost, length) in (("slalom", cells[:2]), ("table_pick", cells[2:])):
        if cost != "--":
            check((study, planner, "cost"), cost, pilots.cost[study, planner])
            check((study, planner, "length"), length, pilots.length[study, planner])

a = pd.read_csv(FIXED / "ablation.csv")
a["cost"] = a.cost.fillna(np.inf)
medians = a.pivot_table(index="problem", columns="variant", values="cost", aggfunc="median")
above = (
    a.assign(gap=100 * (a.cost / a.groupby("problem").cost.transform("min") - 1))
    .groupby("variant")
    .gap.median()
)
key = {
    r"\quad not in \textsc{Connect} only": "official placement",
    r"\alpha=0.25": "alpha = 0.25",
    r"\alpha=4": "alpha = 4",
}
for variant, (pairs, change, loss, gap) in rows("tab:ablation").items():
    v = key.get(variant, variant)
    if pairs != "--":
        better, worse = pairs.split(" / ")
        check((variant, "better"), better, (medians[v] < medians.full - 1e-6).sum())
        check((variant, "worse"), worse, (medians[v] > medians.full + 1e-6).sum())
        check((variant, "change"), change, (100 * (medians[v] / medians.full - 1)).median())
        check((variant, "loss"), loss, (100 * (medians[v] / medians.full - 1)).max())
    check((variant, "gap"), gap, above[v])

d = pd.read_csv(BOUND / "runs.csv")
d = d[d.stage == "reference"]
m = (
    d.assign(cost=np.where(d.solved & d.valid_path, d.final_cost, np.inf))
    .groupby(["map", "variant"])
    .cost.median()
)
for task, cells in rows("tab:bound").items():
    for variant, shown in zip(
        ("original", "strict", "fixed05", "fixed10", "fixed20", "stagnation", "adaptive"),
        cells,
        strict=True,
    ):
        check((task, variant), shown, m[task.lower().replace(" ", "_"), variant])
s = pd.read_csv(FIXED / "seeding.csv")
s = s.assign(cost=s.final_cost.where(s.solved)).pivot(
    index=["case", "seed"], columns="mode", values="cost"
)
saving = (100 * (1 - s.div(s.fresh, axis=0))).groupby("case").median()
for task, cells in rows("tab:seeding").items():
    name = task.lower()
    case = (
        "se2/" + name.split()[-1]
        if name.startswith("se(2)")
        else next((x for x in saving.index if name.replace(" ", "_") in x), None)
    )
    if case is None:
        print("not checked:", task)
        continue
    for mode, shown in zip(
        ("half_sparse", "half_eta", "bi_sparse", "bi_eta", "bi_eta2", "bi_eta4"), cells, strict=True
    ):
        check((task, mode), shown, saving.loc[case, mode])

# Appendix: speed and work of the cost experiments (written by the terrain notebook).
eff = pd.read_csv(FIXED / "terrain" / "effort.csv", header=[0, 1])
eff = eff.set_index(eff.columns[0])
all_groups = ("first path [s]", "within 2% of the best [s]", "surface lengths computed")
for label, groups in (("tab:workfull", all_groups),):
    for planner, cells in rows(label).items():
        row = eff.loc[planner]
        for gi, group in enumerate(groups):
            for mi, m in enumerate(maps):
                shown = cells[3 * gi + mi]
                value = row[(group, m)]
                if shown in ("never", "--"):
                    expect = "not reported" if shown == "--" else "never"
                    if value != expect:
                        bad += 1
                        print("MISMATCH", (label, planner, group, m), shown, value)
                    checked += 1
                else:
                    check(
                        (label, planner, group, m),
                        shown.replace(",", ""),
                        float(str(value).replace(",", "")),
                    )

# Main text: cheap-bound and true-cost calls per run (same terrain runs, counters of each run record).
calls = pd.read_csv(FIXED / "terrain" / "calls.csv")
assert (
    calls.edge_cost_calls.values == g.set_index("run_id").cost_calls.loc[calls.run_id].values
).all()
calls = calls.groupby(["planner", "map"])[["edge_bound_calls", "edge_cost_calls"]].median()
for planner, cells in rows("tab:invocations").items():
    for mi, m in enumerate(maps):
        check(
            ("tab:invocations", planner, "c_hat", m),
            cells[mi],
            calls.loc[(planner, m), "edge_bound_calls"] / 1e6,
        )
        check(
            ("tab:invocations", planner, "c", m),
            cells[3 + mi].replace(",", ""),
            calls.loc[(planner, m), "edge_cost_calls"],
        )

print(f"{checked} numbers checked, {bad} mismatches")
