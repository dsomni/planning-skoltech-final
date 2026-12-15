"""Compare every number in the result tables of main.tex with the saved result files of the team repository."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from make_figures import BOUND, FROZEN

tex = (Path(__file__).resolve().parents[1] / "main.tex").read_text()


def rows(label):
    body = tex.split(rf"\label{{{label}}}")[1].split(r"\midrule")[1].split(r"\bottomrule")[0]
    out = {}
    for line in body.split(r"\\"):
        cells = [re.sub(r"\\textbf\{(.*?)\}", r"\1", c).replace("$", "").replace(r"\%", "").replace(r"\,s", "").strip() for c in line.split("&")]
        if len(cells) > 1:
            out[cells[0].replace(r"\astar", "AORRTC*")] = cells[1:]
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
g = pd.read_csv(FROZEN / "moonwalker_comparison" / "runs.csv")
best = g.groupby("map").cost.min()
for planner, cells in rows("tab:terrain").items():
    for i, m in enumerate(maps):
        median = g[(g.map == m) & (g.planner == planner)].cost.median()
        check((planner, m), cells[2 * i], median)
        check((planner, m, "gap"), cells[2 * i + 1], 100 * (median / best[m] - 1))

slalom = pd.read_csv(FROZEN / "piano_cost_slalom" / "quality.csv").set_index("label")
arm = pd.read_csv(FROZEN / "panda_cost_table_pick" / "quality.csv").set_index("label")
for planner, cells in rows("tab:pilots").items():
    for d, (a, b) in ((slalom, cells[:2]), (arm, cells[2:])):
        if a != "--":
            check((planner, "cost"), a, d.objective_cost_med[planner])
            check((planner, "length"), b, d.space_length_med[planner])

a = pd.read_csv(FROZEN / "panda_ablation" / "summary.csv").set_index("variant")
key = {r"\quad not in \textsc{Connect} only": "official placement", r"\alpha=0.25": "alpha = 0.25", r"\alpha=4": "alpha = 4"}
for variant, (pairs, change, first, gap) in rows("tab:ablation").items():
    r = a.loc[key.get(variant, variant)]
    values = dict(zip(a.columns, r))
    if pairs != "--":
        better, worse = pairs.split(" / ")
        check((variant, "better"), better, values["problems better"])
        check((variant, "worse"), worse, values["problems worse"])
        check((variant, "change"), change, float(values["typical change of the median cost [%]"]))
    check((variant, "first"), first, values["median first path time [s]"])
    check((variant, "gap"), gap, values["median cost above best known [%]"])

d = pd.read_csv(BOUND / "runs.csv")
d = d[d.stage == "reference"]
m = d.assign(cost=np.where(d.solved & d.valid_path, d.final_cost, np.inf)).groupby(["map", "variant"]).cost.median()
for task, cells in rows("tab:bound").items():
    for variant, shown in zip(("original", "strict", "fixed05", "fixed10", "fixed20", "stagnation", "adaptive"), cells):
        check((task, variant), shown, m[task.lower().replace(" ", "_"), variant])
print(f"{checked} numbers checked, {bad} mismatches")
