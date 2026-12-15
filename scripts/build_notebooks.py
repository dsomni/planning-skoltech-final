"""Build and execute the experiment and map-construction notebooks.

Usage:
    uv run python scripts/build_notebooks.py [notebook-name ...]

Without names, every notebook is rebuilt. Names can be passed to rebuild only
selected notebooks, which avoids rerunning unrelated experiments. The source
cells always contain the final 10 s protocol budget. Set
``PLANBENCH_NOTEBOOK_BUDGET`` to a smaller positive number to execute the same
source cells with a reduced development budget (the written cell source keeps
the 10 s default).
"""

from __future__ import annotations

import copy
import os
import sys
import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
KERNEL = "planbench"
DEFAULT_BUDGET = 10.0


def md(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(textwrap.dedent(text).strip())


def moonwalker_cost() -> nbformat.NotebookNode:
    cells = [
        md(
            r"""
            # Moonwalker-2D: three editable maps and the AORRTC gap

            This notebook runs the same five setups on the three saved maps

            * `data/moonwalker/mountain/map.json`
            * `data/moonwalker/serpentine/map.json`
            * `data/moonwalker/labyrinth/map.json`

            Setup set:

            * **AORRTC-i** — stock OMPL AORRTC, planar path length, no OMPL changes;
            * **AORRTC-r** — published pseudocode accounting (`G = G(parent) + c_hat`);
            * **AORRTC-rs** — edge estimator replaced by the exact cost;
            * **AORRTC*** — exact stored cost with the cheap admissible filter;
            * **RRT-Connect** — Python RRT-Connect with the true terrain objective for
              accounting and shortcutting.

            The reusable pieces live outside this notebook:

            * `planbench.eval` provides `Setup`, `Experiment`, and `run_experiment`;
            * `planbench.viz.report` (also exported from `planbench.viz`) provides the
              cost-time, path, and cost-accounting result helpers;
            * the environment interface provides path rendering through `Task.plot_path`,
              `Task.animate_path`, and `Task.plot_path_3d`.

            This notebook only defines the Moonwalker task wrapper and the experiment
            labels. To change the environment, construct any `Task`, provide a matching
            `Setup` tuple, and call `run_experiment`.
            """
        ),
        md(
            r"""
            ## Setup

            Protocol: 10 s wall-clock budget, seeds 0–2, range 0.5, range objective
            `terrain`. Cost-time curves use the authors' censored all-trial median:
            a trial without a valid solution at time `t` has infinite cost and stays
            in the median. The accounting bars compare only `AORRTC-rs` and
            `AORRTC*`, as configured by `ACCOUNTING_BAR_LABELS`; the count tables
            use `ACCOUNTING_TABLE_LABELS`.

            AORRTC parameters are grouped in the `AORRTCParams` dataclass. The
            `Setup` dataclass accepts either that object or a plain parameter dict,
            so the same experiment pattern works for planners with different
            configuration needs.
            """
        ),
        code(
            r"""
            from pathlib import Path

            from planbench.core.planner import Budget
            from planbench.eval import RunStore, Setup, run_experiment
            from planbench.envs import load_moonwalker_map, make_moonwalker_task_from_map
            from planbench.planners import (
                AORRTCI,
                AORRTCParams,
                AORRTCR,
                AORRTCRS,
                AORRTCStar,
                RRTConnect,
            )
            from planbench.viz import (
                plot_cost_accounting_results,
                plot_cost_time_results,
                plot_path_results,
            )

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            RESULTS = ROOT / "results"
            FROZEN = RESULTS / "frozen"
            FROZEN.mkdir(parents=True, exist_ok=True)
            store = RunStore(RESULTS)

            BUDGET = Budget(max_time=10.0)
            SEEDS = (0, 1, 2)
            RESULT_PREFIX = "moonwalker_"
            SINGLE_EVENT_LABELS = ("AORRTC-i",)
            ACCOUNTING_TABLE_LABELS = ("AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect")
            ACCOUNTING_BAR_LABELS = ("AORRTC-rs", "AORRTC*")

            SETUPS = (
                Setup("AORRTC-i", AORRTCI, {"range": 0.5}),
                Setup("AORRTC-r", AORRTCR, AORRTCParams(range=0.5)),
                Setup("AORRTC-rs", AORRTCRS, AORRTCParams(range=0.5)),
                Setup("AORRTC*", AORRTCStar, AORRTCParams(range=0.5)),
                Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
            )
            """
        ),
        md(
            r"""
            ## Running utility

            `run_experiment` is imported from `planbench.eval`. It accepts a `Task`,
            the `Setup` list, a `RunStore`, seeds, and a budget, and returns an
            `Experiment` with generic `objective_cost` and `space_length` columns plus
            quality and work-count tables. The notebook no longer defines the experiment
            runner itself, so another environment only needs to construct its own `Task`
            and pass it to the same function.
            """
        ),
        md(
            r"""
            ## Reusable result helpers

            `plot_cost_time_results`, `plot_path_results`, and
            `plot_cost_accounting_results` are imported from `planbench.viz`. They take
            the `Experiment` result and a `RunStore` and have no Moonwalker-specific
            logic. `plot_cost_accounting_results` receives the setup labels for which
            bars should be drawn. Path rendering comes from the task interface, so the
            helpers work with any environment whose tasks implement those methods.
            """
        ),
        md(
            r"""
            ## Single experiment entry point

            `run_map_experiment` is the only Moonwalker-specific wrapper in this
            notebook. It builds the map task and passes it to the generic
            `run_experiment`; everything else is reused from the package. The three
            result helpers can also be called independently, and the accounting call can
            be omitted when work accounting is not relevant.
            """
        ),
        code(
            r"""
            def run_map_experiment(map_name, setups, name=None):
                name = f"{name}_{map_name}" if name is not None else map_name
                map_path = ROOT / "data" / "moonwalker" / map_name / "map.json"
                map_config = load_moonwalker_map(map_path)
                task = make_moonwalker_task_from_map(map_config, objective="terrain")
                result = run_experiment(
                    task,
                    setups,
                    name,
                    store=store,
                    seeds=SEEDS,
                    budget=BUDGET,
                )
                print(
                    f"=== {result.name}: "
                    f"{len(map_config.hills)} hills, "
                    f"{len(map_config.obstacles)} obstacles ==="
                )
                plot_cost_time_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                    single_event_labels=SINGLE_EVENT_LABELS,
                    objective_curve_title="terrain objective: best surface cost over time",
                    secondary_curve_title="planar path length: best path length over time",
                    objective_filename="anytime_terrain.png",
                    secondary_filename="anytime_planar.png",
                )
                plot_path_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                    objective_label="terrain",
                    secondary_label="planar",
                    notebook_dir=ROOT / "notebooks",
                )
                plot_cost_accounting_results(
                    result,
                    ACCOUNTING_BAR_LABELS,
                    table_labels=ACCOUNTING_TABLE_LABELS,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                )
                return result
            """
        ),
        md(
            r"""
            ## Experiment 1: `mountain`
            """
        ),
        code(
            r"""
            experiment_1 = run_map_experiment(
                "mountain",
                SETUPS,
                name="cost"
            )
            """
        ),
        md(
            r"""
            ## Experiment 2: `serpentine`
            """
        ),
        code(
            r"""
            experiment_2 = run_map_experiment(
                "serpentine",
                SETUPS,
                name="cost"

            )
            """
        ),
        md(
            r"""
            ## Experiment 3: `labyrinth`
            """
        ),
        code(
            r"""
            experiment_3 = run_map_experiment(
                "labyrinth",
                SETUPS,
                name="cost"

            )
            """
        ),
        md(
            r"""
            ## Notes

            * The three maps are loaded from `data/moonwalker/<name>/map.json`; the same
              setup list is used for all experiments.
            * `Setup`, `Experiment`, `run_experiment`, and the three result helpers are
              imported from `planbench`. The notebook only defines the Moonwalker wrapper.
              To use another environment, construct its `Task` and call `run_experiment`;
              the same result helpers then work without copying their bodies.
            * AORRTC parameters are supplied as `AORRTCParams`. The named variants fix
              their `cost_mode`/`estimate_mode`; the remaining parameters come from the
              dataclass.
            * The result object uses generic `objective_cost` and `space_length` columns.
              The Moonwalker wrapper supplies the descriptive `terrain`/`planar` labels
              and the legacy plot filenames.
            * Path rendering is requested from the task interface: `task.plot_path`,
              `task.animate_path`, and `task.plot_path_3d`. `MoonwalkerTask` overrides
              those methods; the base `Task` provides generic 2-D rendering.
            * The cost-accounting call is optional: remove it if work accounting does not
              apply, and call the other two helpers independently when needed.
            * Each experiment is saved under
              `results/frozen/moonwalker_<experiment-name>/`.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("Moonwalker terrain cost"))


def piano_construct() -> nbformat.NotebookNode:
    cells = [
        md(
            r"""
            # SE(2) piano map construction

            This notebook builds one editable map for the rigid rectangle:
            `slalom`. A map is described by:

            - arena bounds (`low`, `high`);
            - rectangle dimensions (`width`, `height`);
            - axis-aligned obstacles `(x0, y0, x1, y1)`;
            - the start and goal poses `(x, y, theta)`.

            The saved bundle is `data/piano/<name>/` with `map.json` and `2d.png`.
            Like the Moonwalker constructor, the map can be loaded later into a
            planner task. Rotation cost is **not** part of the map: it is the
            `rotation_weight` parameter of the task objective, with default 1.
            """
        ),
        code(
            r"""
            from pathlib import Path

            import matplotlib.pyplot as plt
            import numpy as np

            from planbench.envs import (
                SE2PianoMap,
                load_se2_map,
                make_se2_task_from_map,
                save_se2_map,
            )
            from planbench.viz import plot_task

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            print("repo:", ROOT)
            """
        ),
        md(
            r"""
            ## The slalom map: competing door and bypass routes

            The map uses two offset partial horizontal walls, each with a narrow
            central door. The doors are 1.1 m wide, narrower than the rectangle's
            1.2 m long side, so the rectangle has to rotate to pass. The walls do
            not span the arena, so the longer route around the wall ends stays
            horizontal.

            That gives two homotopy classes with different costs: the short door
            route is unit-length optimal, while a heavier rotation objective can
            prefer the longer translation-only bypass. The `slalom` map has two
            offset walls and two doors.
            """
        ),
        code(
            r"""
            slalom = SE2PianoMap(
                name="slalom",
                low=(0.0, 0.0),
                high=(10.0, 10.0),
                width=1.2,
                height=0.6,
                start=(5.0, 1.0, 0.0),
                goal=(5.5, 9.0, 0.0),
                obstacles=(
                    (2.5, 3.5, 4.45, 3.9),
                    (5.55, 3.5, 7.5, 3.9),
                    (2.5, 6.5, 5.0, 6.9),
                    (6.1, 6.5, 7.5, 6.9),
                ),
            )
            PRESETS = {"slalom": slalom}
            for name, config in PRESETS.items():
                print(f"{name}: {len(config.obstacles)} obstacles")
            """
        ),
        md("## 2-D previews"),
        code(
            r"""
            for name, config in PRESETS.items():
                task = make_se2_task_from_map(config)
                fig = plot_task(
                    task,
                    title=f"{name}: rectangle, start (green), goal (red)",
                )
                plt.show()
            """
        ),
        md(
            r"""
            ## Save and reload

            Saving writes `data/piano/<name>/map.json` and `2d.png`. The reload
            check verifies that the bounds, rectangle dimensions, obstacles, and
            query survive the JSON round trip.
            """
        ),
        code(
            r"""
            saved = {}
            for name, config in PRESETS.items():
                map_dir = save_se2_map(config)
                fig = plot_task(make_se2_task_from_map(config), title=f"{name}: SE(2) piano map")
                fig.savefig(map_dir / "2d.png", dpi=160, bbox_inches="tight")
                plt.close(fig)
                loaded = load_se2_map(map_dir)
                assert loaded == config
                assert (map_dir / "map.json").is_file()
                saved[name] = map_dir
                print("saved:", map_dir)

            assert load_se2_map("slalom") == slalom
            """
        ),
        md("## Use with planner experiments"),
        code(
            r"""
            task = make_se2_task_from_map(slalom, rotation_weight=6.0)
            print(task)
            print("objective config:", task.objective.config())
            print("start valid:", task.space.is_valid(task.start))
            print("goal valid:", task.space.is_valid(task.goal))
            """
        ),
        md(
            r"""
            ## Notes

            * The map lives under `data/piano/`; the cost notebook loads it by
              short name.
            * Rotation weight is an objective parameter, not a map property.
              The configuration-space metric always uses weight 1, which is also
              the default admissible estimator for a heavier true cost.
            * `map.json` is tracked by git through the `data/piano/` exception in
              `.gitignore`; the rest of `data/` remains ignored.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("SE(2) piano map construction"))


def piano_cost() -> nbformat.NotebookNode:
    cells = [
        md(
            r"""
            # SE(2) piano: rotation-weighted cost on the slalom map

            This notebook runs the same five planner setups as the Moonwalker cost
            notebook on the single saved `slalom` map. The map has a short
            narrow-door route and a longer horizontal bypass. The true objective
            charges rotation six times as much as the configuration-space metric:

            `c_true(a, b) = sqrt(||p_b - p_a||^2 + (6 r dtheta_wrap)^2)`.

            The cheap estimate is the unit-weight metric

            `c_hat(a, b) = sqrt(||p_b - p_a||^2 + (r dtheta_wrap)^2) = space.distance(a, b)`,

            with `r` the rectangle's half-diagonal. Since `c_hat <= c_true` for
            every edge, the estimator is admissible. Stock OMPL (`AORRTC-i`) stays a path-length reference; the Python variants
            use the true cost in their accounting. Work accounting is deliberately
            not reported in this notebook.
            """
        ),
        md(
            r"""
            ## Setup

            Protocol: 10 s wall-clock budget, seeds 0-2, range 0.5, true rotation
            weight 6.0, estimator rotation weight 1.0. The five setups are identical
            to the Moonwalker experiment. `AORRTC-i` uses the piano-only
            `validity_resolution=1e-3`; the adapter default `1e-4` spends the whole
            budget in the Python collision checker and never reaches the narrow
            door. Results are written to `results/frozen/piano_cost_slalom/`.
            """
        ),
        code(
            r"""
            from pathlib import Path

            import numpy as np
            import pandas as pd
            from IPython.display import display

            from planbench.core.planner import Budget
            from planbench.eval import RunStore, Setup, run_experiment
            from planbench.envs import load_se2_map, make_se2_task_from_map
            from planbench.planners import (
                AORRTCI,
                AORRTCParams,
                AORRTCR,
                AORRTCRS,
                AORRTCStar,
                RRTConnect,
            )
            from planbench.viz import plot_cost_time_results, plot_path_results

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            RESULTS = ROOT / "results"
            FROZEN = RESULTS / "frozen"
            FROZEN.mkdir(parents=True, exist_ok=True)
            store = RunStore(RESULTS)

            BUDGET = Budget(max_time=10.0)
            SEEDS = (0, 1, 2)
            ROTATION_WEIGHT = 6.0
            ESTIMATOR_ROTATION_WEIGHT = 1.0
            RESULT_PREFIX = "piano_"
            MAP_NAMES = ("slalom",)
            SINGLE_EVENT_LABELS = ("AORRTC-i",)

            SETUPS = (
                # Piano-only setting: the default 1e-4 validity resolution
                # starves OMPL's search on the narrow door.
                Setup(
                    "AORRTC-i",
                    AORRTCI,
                    {"range": 0.5, "validity_resolution": 1e-3},
                ),
                Setup("AORRTC-r", AORRTCR, AORRTCParams(range=0.5)),
                Setup("AORRTC-rs", AORRTCRS, AORRTCParams(range=0.5)),
                Setup("AORRTC*", AORRTCStar, AORRTCParams(range=0.5)),
                Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
            )
            """
        ),
        md(
            r"""
            ## True, estimated, and original edge costs

            The table samples a few edges from the map. For this objective the
            estimate and the original unit-weight cost are the same function; the
            column `estimate <= true` checks admissibility.
            """
        ),
        code(
            r"""
            rng = np.random.default_rng(0)
            rows = []
            for map_name in MAP_NAMES:
                map_config = load_se2_map(ROOT / "data" / "piano" / map_name)
                task = make_se2_task_from_map(
                    map_config,
                    rotation_weight=ROTATION_WEIGHT,
                    estimator_rotation_weight=ESTIMATOR_ROTATION_WEIGHT,
                )
                for _ in range(4):
                    a = task.space.sample(rng)
                    b = task.space.sample(rng)
                    true = task.objective.edge_cost(a, b)
                    estimate = task.objective.edge_cost_bound(a, b)
                    original = task.space.distance(a, b)
                    rows.append(
                        {
                            "map": map_name,
                            "true (w=6)": true,
                            "estimate (w=1)": estimate,
                            "original (w=1)": original,
                            "estimate <= true": estimate <= true + 1e-12,
                        }
                    )

            print("objective config:", task.objective.config())
            display(pd.DataFrame(rows))
            """
        ),
        md(
            r"""
            ## Single experiment entry point

            `run_map_experiment` is the only piano-specific wrapper. It builds the
            task, calls the shared `run_experiment`, and reuses the generic
            cost-time and path helpers. The cost-accounting helper is intentionally
            not called.
            """
        ),
        code(
            r"""
            def run_map_experiment(map_name, setups, name=None):
                name = f"{name}_{map_name}" if name is not None else map_name
                map_path = ROOT / "data" / "piano" / map_name / "map.json"
                map_config = load_se2_map(map_path)
                task = make_se2_task_from_map(
                    map_config,
                    rotation_weight=ROTATION_WEIGHT,
                    estimator_rotation_weight=ESTIMATOR_ROTATION_WEIGHT,
                )
                result = run_experiment(
                    task,
                    setups,
                    name,
                    store=store,
                    seeds=SEEDS,
                    budget=BUDGET,
                )
                print(f"=== {result.name}: {len(map_config.obstacles)} obstacles ===")
                plot_cost_time_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                    single_event_labels=SINGLE_EVENT_LABELS,
                    objective_curve_title="rotation-weighted objective: best cost over time",
                    secondary_curve_title="unit-weight path length: best path length over time",
                    objective_filename="anytime_weighted.png",
                    secondary_filename="anytime_unit.png",
                )
                plot_path_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                    objective_label="rotation-weighted",
                    secondary_label="unit-weight",
                    notebook_dir=ROOT / "notebooks",
                )
                return result
            """
        ),
        md("## Experiment: `slalom`"),
        code(
            r"""
            experiment_slalom = run_map_experiment("slalom", SETUPS, name="cost")
            """
        ),
        md(
            r"""
            ## Notes

            * The true objective uses `rotation_weight=6.0`; the estimator uses
              `estimator_rotation_weight=1.0` and is exactly the configuration-space
              metric.
            * The map is designed with two homotopy classes: a short narrow-door
              route (unit-length optimal) and a longer horizontal bypass (true-cost
              optimal at weight 6). Correct-accounting `AORRTC*`/`AORRTC-rs` should
              reach the bypass; the stock path-length reference `AORRTC-i` should
              remain on the door route.
            * `AORRTC-r` is deliberately left as the published accounting variant
              (`c_hat` stored, complete paths still scored with the true objective),
              so it is not a clean unit-metric baseline and the notebook does not
              use it to demonstrate the door route.
            * `AORRTC-i` receives `validity_resolution=1e-3` only in this notebook so
              the narrow door is reachable within the time budget.
            * The same five setups and three seeds are used. The stock OMPL
              reference is path-length; its stored path is rescored with the true
              objective by the experiment helper.
            * Only the cost-time and path artifacts are written; no cost-accounting
              tables or bars are produced here.
            * Results live under `results/frozen/piano_cost_slalom/`.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("SE(2) piano cost"))


def panda_cost() -> nbformat.NotebookNode:
    cells = [
        md(
            r"""
            # Panda: end-effector cost on the `table_pick` task

            This notebook evaluates the four AORRTC variants on a single
            MotionBenchMaker Panda environment, `table_pick`, at query index 2.
            The task separates the path-length reference from the end-effector
            objective: the shortest joint path does not minimize the integrated
            end-effector twist cost.

            The true objective is the end-effector twist integrated along the
            joint straight edge:

            `c(a,b) = integral sqrt(||J_v d||^2 + (w ||J_w d||)^2) dt` with
            `w = 2 m/rad`. The cheap admissible estimator is the endpoint pose
            chord `sqrt(||p_b-p_a||^2 + (w theta(R_a,R_b))^2)`. The original
            joint path length is displayed for reference but is not an admissible
            bound for this objective.

            Query index 2 is a valid non-direct query in all seven scenes; only
            `table_pick` is kept here to focus on the one task that exposes the
            end-effector gap.
            """
        ),
        md(
            r"""
            ## Setup

            Protocol: 12 s wall-clock budget, seeds 0-2, range 0.5. The four
            AORRTC setups are the same variants as in the Moonwalker and piano
            experiments. Cost-accounting work is reported for the two bar-plot
            setups. Results are written to `results/frozen/panda_cost_table_pick/`.
            """
        ),
        code(
            r"""
            from pathlib import Path

            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            from IPython.display import display

            from planbench.core.objective import PathLengthObjective
            from planbench.core.planner import Budget
            from planbench.eval import RunStore, Setup, run_experiment
            from planbench.envs.mbm import make_mbm_task
            from planbench.planners import (
                AORRTCI,
                AORRTCParams,
                AORRTCR,
                AORRTCRS,
                AORRTCStar,
            )
            from planbench.viz import (
                plot_cost_accounting_results,
                plot_cost_time_results,
                plot_panda_path_results,
            )

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            RESULTS = ROOT / "results"
            FROZEN = RESULTS / "frozen"
            FROZEN.mkdir(parents=True, exist_ok=True)
            store = RunStore(RESULTS)

            BUDGET = Budget(max_time=12.0)
            SEEDS = (0, 1, 2)
            QUERY_INDEX = 2
            PROBLEM = "table_pick"
            RESULT_PREFIX = "panda_"
            SINGLE_EVENT_LABELS = ("AORRTC-i",)
            ACCOUNTING_TABLE_LABELS = ("AORRTC-r", "AORRTC-rs", "AORRTC*")
            ACCOUNTING_BAR_LABELS = ("AORRTC-rs", "AORRTC*")

            END_EFFECTOR_CONFIG = {
                "true_cost": "end_effector",
                "estimator": "end_effector_endpoint",
                "rotation_weight": 2.0,
                "quadrature_nodes": 16,
            }

            SETUPS = (
                Setup("AORRTC-i", AORRTCI, {"range": 0.5}),
                Setup("AORRTC-r", AORRTCR, AORRTCParams(range=0.5)),
                Setup("AORRTC-rs", AORRTCRS, AORRTCParams(range=0.5)),
                Setup("AORRTC*", AORRTCStar, AORRTCParams(range=0.5)),
            )
            """
        ),
        md(
            r"""
            ## Cost-function audit

            Sample configuration edges from the selected task and compare the
            original joint path length, the admissible estimator, and the true
            end-effector objective. A point below the diagonal in the two plots is
            an admissible edge cost; the table also checks `estimate <= true`
            explicitly.
            """
        ),
        code(
            r"""
            def sample_cost_edges(n_edges=160, seed=0):
                task = make_mbm_task(PROBLEM, QUERY_INDEX, **END_EFFECTOR_CONFIG)
                original = PathLengthObjective(task.space)
                rng = np.random.default_rng(seed)
                rows = []
                for _ in range(n_edges):
                    a = task.space.sample(rng)
                    b = task.space.sample(rng)
                    true = task.objective.edge_cost(a, b)
                    estimate = task.objective.edge_cost_bound(a, b)
                    base = original.edge_cost(a, b)
                    rows.append(
                        {
                            "original": base,
                            "estimate": estimate,
                            "true": true,
                            "estimate <= true": estimate <= true + 1e-12,
                        }
                    )
                return task, pd.DataFrame(rows)


            task, audit = sample_cost_edges()
            print("objective config:", task.objective.config())
            print("all estimates admissible:", bool(audit["estimate <= true"].all()))

            fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
            for ax, column, label in (
                (axes[0], "original", "original joint path length"),
                (axes[1], "estimate", "admissible estimator"),
            ):
                ax.scatter(audit["true"], audit[column], s=10, alpha=0.6)
                low = float(min(audit["true"].min(), audit[column].min()))
                high = float(max(audit["true"].max(), audit[column].max()))
                ax.plot([low, high], [low, high], "k--", linewidth=1.0)
                ax.set_xlabel("true edge cost")
                ax.set_ylabel(label)
                ax.set_title(label)
            fig.suptitle(f"{PROBLEM}: end-effector true cost vs original and estimator")
            fig.tight_layout()
            fig.savefig(
                FROZEN / f"panda_cost_{PROBLEM}_cost_functions.png",
                dpi=160,
                bbox_inches="tight",
            )
            plt.show()
            plt.close(fig)
            display(audit.head(6))
            """
        ),
        md(
            r"""
            ## Single experiment entry point

            The wrapper builds the selected task with the end-effector objective,
            runs the four AORRTC setups through `run_experiment`, saves the generic
            cost-time tables and curves, calls the cost-accounting helper, and
            renders MuJoCo path videos from the stored solution events.
            """
        ),
        code(
            r"""
            def run_panda_experiment(problem, setups):
                task = make_mbm_task(problem, QUERY_INDEX, **END_EFFECTOR_CONFIG)
                name = f"cost_{problem}"
                result = run_experiment(
                    task,
                    setups,
                    name,
                    store=store,
                    seeds=SEEDS,
                    budget=BUDGET,
                )
                print(f"=== {result.name} ===")
                plot_cost_time_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                    single_event_labels=SINGLE_EVENT_LABELS,
                    objective_curve_title="end-effector true objective: best cost over time",
                    secondary_curve_title="original joint path length: best path length over time",
                    objective_filename="anytime_objective.png",
                    secondary_filename="anytime_original.png",
                )
                plot_cost_accounting_results(
                    result,
                    ACCOUNTING_BAR_LABELS,
                    table_labels=ACCOUNTING_TABLE_LABELS,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                )
                plot_panda_path_results(
                    result,
                    store=store,
                    output_dir=FROZEN,
                    result_prefix=RESULT_PREFIX,
                )
                return result
            """
        ),
        md(
            r"""
            ## Experiment: `table_pick`

            The single retained task at query index 2 with the end-effector
            objective.
            """
        ),
        code(
            r"""
            experiment = run_panda_experiment(PROBLEM, SETUPS)
            """
        ),
        md(
            r"""
            ## Notes

            * The default `make_mbm_task(problem, index)` still returns the
              original unweighted joint path length, so other users get the
              published MotionBenchMaker baseline without passing cost arguments.
            * The end-effector objective uses the integrated twist with orientation
              weight 2 m/rad and the endpoint pose chord as its admissible
              estimator; the 16-node quadrature is reported in the objective
              configuration.
            * The augmented search uses the objective's admissible heuristic
              (`Objective.heuristic`) rather than the configuration distance.
            * Cost-accounting tables and bars are written for this task.
            * Path videos are written to `paths/<setup>.mp4` from the best stored
              run of each setup; the rendering uses the table-side Panda camera
              and the stored solution events, so it does not rerun a planner.
            * Results live under `results/frozen/panda_cost_table_pick/`.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("Panda end-effector cost"))


def moonwalker_construct() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # Moonwalker map construction

        This notebook builds three editable Moonwalker maps sequentially:
        `labyrinth`, `mountain`, and `serpentine`. A map is described by:

        - bounds and query (`low`, `high`, `start`, `goal`);
        - a list of Gaussian hills;
        - a list of circular obstacles `(x, y, radius)`.

        Each hill has `center`, `height`, `width_x`, `width_y`, and `rotation`.
        Its height at `(x, y)` is

        `A exp(-(u / width_x)^2 - (v / width_y)^2)`,

        where `(u, v)` are the rotated coordinates about the hill centre. The
        total height is the sum of all hills. Rotations are in radians.

        Each map is saved as a directory `data/moonwalker/<name>/` with
        `map.json`, `2d.png`, and `3d.html`, and can be loaded later for planner
        experiments. Every map is shown both as a 2-D heatmap and a Plotly 3-D
        surface.
        """
        ),
        code(
            """
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import plotly.io as pio

        from planbench.envs import (
            Hill,
            MoonwalkerMap,
            load_moonwalker_map,
            make_moonwalker_task_from_map,
            save_moonwalker_map,
        )
        from planbench.viz import plot_moonwalker_3d, plot_moonwalker_map

        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
        pio.renderers.default = "plotly_mimetype"
        print("repo:", ROOT)
        """
        ),
        md(
            """
        ## Restored saved configurations

        The three map objects below reproduce the configurations saved in
        `data/moonwalker/`: `labyrinth`, `mountain`, and `serpentine`. They are
        constructed, previewed, and saved sequentially below.
        """
        ),
        code(
            """
        labyrinth = MoonwalkerMap(
            name="labyrinth",
            low=(0.0, 0.0),
            high=(10.0, 10.0),
            start=(0.5, 0.5),
            goal=(9.5, 9.5),
            hills=(
                Hill(center=(1.0, 7.2), height=1.8, width_x=2.0, width_y=0.55, rotation=np.deg2rad(20.0)),
                Hill(center=(7.2, 6.8), height=1.9, width_x=0.75, width_y=1.7, rotation=np.deg2rad(-35.0)),
                Hill(center=(5.0, 5.1), height=2.0, width_x=0.4, width_y=2.7, rotation=np.deg2rad(100.0)),
                Hill(center=(7.8, 2.4), height=1.6, width_x=1.9, width_y=0.55, rotation=np.deg2rad(55.0)),
                Hill(center=(2.8, 2.7), height=1.7, width_x=1.6, width_y=0.6, rotation=np.deg2rad(-30.0)),
                Hill(center=(5.9, 8.1), height=1.2, width_x=1.3, width_y=0.45, rotation=np.deg2rad(10.0)),
                Hill(center=(4.2, 1.8), height=1.1, width_x=1.4, width_y=0.45, rotation=np.deg2rad(-10.0)),
            ),
            obstacles=(
                (5.0, 5.0, 0.4),
                (2.0, 7.0, 0.55),
                (3.3, 6.0, 0.45),
                (1.1, 8.8, 0.35),
                (6.7, 4.0, 0.45),
                (8.0, 2.8, 0.55),
                (2.5, 2.0, 0.5),
                (7.4, 8.2, 0.5),
                (8.7, 7.5, 0.35),
                (4.0, 7.7, 0.6),
            ),
        )
        """
        ),
        code(
            """
        mountain = MoonwalkerMap(
            name="mountain",
            low=(0.0, 0.0),
            high=(10.0, 10.0),
            start=(0.5, 0.5),
            goal=(9.5, 9.5),
            hills=(
                Hill(center=(3.0, 2.8), height=2.6, width_x=0.8, width_y=2.0, rotation=np.deg2rad(32.0)),
                Hill(center=(4.8, 4.4), height=1.8, width_x=1.8, width_y=0.55, rotation=np.deg2rad(52.0)),
            ),
            obstacles=(
                (3.0, 7.0, 0.5),
                (7.2, 3.0, 0.6),
                # Block the direct diagonal so OMPL AORRTC does not hit its
                # zero-length-path degeneration on an obstacle-free query.
                (5.0, 5.0, 0.2),
            ),
        )
        """
        ),
        code(
            """
        serpentine = MoonwalkerMap(
            name="serpentine",
            low=(0.0, 0.0),
            high=(10.0, 10.0),
            start=(0.5, 0.5),
            goal=(9.5, 9.5),
            hills=(
                Hill(center=(2.8, 3.0), height=2.6, width_x=1.7, width_y=2.5, rotation=np.deg2rad(20.0)),
                Hill(center=(5.3, 5.2), height=2.2, width_x=0.55, width_y=2.9, rotation=np.deg2rad(100.0)),
                Hill(center=(7.2, 6.9), height=2.0, width_x=0.8, width_y=1.7, rotation=np.deg2rad(-35.0)),
                Hill(center=(7.8, 2.5), height=1.4, width_x=1.4, width_y=0.7, rotation=np.deg2rad(55.0)),
            ),
            obstacles=(
                (5.0, 5.0, 0.4),
                (2.0, 6.8, 0.5),
                (3.2, 1.8, 0.4),
                (6.8, 2.0, 0.5),
                (7.2, 8.2, 0.45),
            ),
        )
        """
        ),
        code(
            """
        PRESETS = {"labyrinth": labyrinth, "mountain": mountain, "serpentine": serpentine}
        for name, config in PRESETS.items():
            print(f"{name}: {len(config.hills)} hills, {len(config.obstacles)} obstacles")
        """
        ),
        md("## 2-D heatmaps"),
        code(
            """
        for name, config in PRESETS.items():
            fig = plot_moonwalker_map(config)
            plt.show()
        """
        ),
        md("## 3-D surfaces"),
        code(
            """
        for name, config in PRESETS.items():
            fig_3d = plot_moonwalker_3d(config)
            fig_3d.show()
        """
        ),
        md(
            """
        ## Save and reload

        Saving writes `data/moonwalker/<name>/map.json`, `2d.png`, and
        `3d.html` for each map. The reload check verifies that all hills,
        obstacles, bounds, and the query survive the JSON round trip.
        """
        ),
        code(
            """
        saved = {}
        for name, config in PRESETS.items():
            map_dir = save_moonwalker_map(config)
            fig_2d = plot_moonwalker_map(config)
            fig_2d.savefig(map_dir / "2d.png", dpi=160, bbox_inches="tight")
            plt.close(fig_2d)
            fig_3d = plot_moonwalker_3d(config)
            fig_3d.write_html(map_dir / "3d.html", include_plotlyjs="cdn")
            loaded = load_moonwalker_map(map_dir)
            assert loaded == config
            assert (map_dir / "map.json").is_file()
            assert (map_dir / "2d.png").is_file()
            assert (map_dir / "3d.html").is_file()
            saved[name] = map_dir
            print("saved:", map_dir)

        assert load_moonwalker_map("labyrinth") == labyrinth
        """
        ),
        md(
            """
        ## Use with planner experiments
        """
        ),
        code(
            """
        task = make_moonwalker_task_from_map(PRESETS["labyrinth"], objective="terrain")
        print(task)
        print("start valid:", task.space.is_valid(task.start))
        print("goal valid:", task.space.is_valid(task.goal))
        """
        ),
        md(
            """
        ## Notes

        * All three maps are constructed, previewed, and saved in sequence; edit
          the map definitions above and rerun the notebook to change them.
        * The saved bundles live under `data/moonwalker/<name>/`, and
          `load_moonwalker_map("labyrinth")` (or another map name) reloads one for
          planner experiments.
        * `data/moonwalker/` is tracked by git; the rest of `data/` remains
          ignored. Saved map JSON files can therefore be committed.
        * The legacy `make_moonwalker_task` benchmark remains unchanged for the
          original Moonwalker experiment; the new map objects use the more
          general `Hill` and `MoonwalkerMap` API.
        """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("Moonwalker map construction"))


def _metadata(title: str) -> dict:
    return {
        "kernelspec": {"display_name": "planbench", "language": "python", "name": KERNEL},
        "language_info": {"name": "python"},
        "title": title,
    }


def _execute_with_budget(
    notebook: nbformat.NotebookNode,
    *,
    execution_budget: float,
) -> None:
    """Execute a copy with an optional reduced-budget source substitution.

    The written notebook keeps the 10 s cell source. Only the in-memory copy
    used for development execution swaps the budget constant, so committed
    outputs from a quick run do not change the final protocol in the source.
    """
    run_notebook = copy.deepcopy(notebook)
    if execution_budget != DEFAULT_BUDGET:
        target = f"Budget(max_time={DEFAULT_BUDGET})"
        replacement = f"Budget(max_time={execution_budget})"
        replaced = False
        for cell in run_notebook.cells:
            if cell.cell_type == "code" and target in cell.source:
                cell.source = cell.source.replace(target, replacement)
                replaced = True
        if not replaced:
            print("  no 10 s budget cell; executing source unchanged", flush=True)
    client = NotebookClient(
        run_notebook,
        kernel_name=KERNEL,
        timeout=900,
        allow_errors=False,
        resources={"metadata": {"path": str(ROOT)}},
    )
    client.execute()
    for source_cell, executed_cell in zip(notebook.cells, run_notebook.cells, strict=True):
        if source_cell.cell_type == "code":
            source_cell.outputs = executed_cell.outputs
            source_cell.execution_count = executed_cell.execution_count


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    builders = {
        "001_moonwalker_construct.ipynb": moonwalker_construct,
        "01_moonwalker_cost.ipynb": moonwalker_cost,
        "002_piano_construct.ipynb": piano_construct,
        "02_piano_cost.ipynb": piano_cost,
        "03_panda_cost.ipynb": panda_cost,
    }
    requested = sys.argv[1:] or list(builders)
    unknown = [name for name in requested if name not in builders]
    if unknown:
        raise SystemExit(f"unknown notebook(s): {', '.join(unknown)}")
    execution_budget = float(os.environ.get("PLANBENCH_NOTEBOOK_BUDGET", DEFAULT_BUDGET))
    if execution_budget <= 0.0:
        raise SystemExit("PLANBENCH_NOTEBOOK_BUDGET must be positive")

    for filename in requested:
        path = NOTEBOOKS / filename
        notebook = builders[filename]()
        path.write_text(nbformat.writes(notebook) + "\n")
        print(f"executing {filename} (budget {execution_budget:g} s) ...", flush=True)
        _execute_with_budget(notebook, execution_budget=execution_budget)
        nbformat.write(notebook, path)
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
