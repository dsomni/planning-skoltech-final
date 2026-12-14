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

            This notebook runs the same six setups on the three saved maps

            * `data/moonwalker/mountain/map.json`
            * `data/moonwalker/serpentine/map.json`
            * `data/moonwalker/labyrinth/map.json`

            Setup set:

            * **AORRTC-i** — stock OMPL AORRTC, planar path length, no OMPL changes;
            * **AORRTC-r** — published pseudocode accounting (`G = G(parent) + c_hat`);
            * **AORRTC-rs** — edge estimator replaced by the exact cost;
            * **AORRTC*** — exact stored cost with the cheap admissible filter;
            * **RRT-Connect-i** — stock OMPL RRT-Connect, planar path length;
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
                RRTConnectI,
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
                Setup("RRT-Connect-i", RRTConnectI, {"range": 0.5}),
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

            This notebook builds three editable maps for the rigid rectangle:
            `easy`, `medium`, and `hard`. A map is described by:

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
            ## Three difficulty presets

            The maps are built from alternating full-span horizontal and vertical
            walls. Each wall has one narrow gap (0.85-1.0 m) that is smaller than
            the rectangle's 1.2 m long side, so the rectangle has to align with
            the gap to pass and then reorient for the next one. `easy` has two
            such doors, `medium` three, and `hard` four, with progressively
            tighter gaps.
            """
        ),
        code(
            r"""
            easy = SE2PianoMap(
                name="easy",
                low=(0.0, 0.0),
                high=(10.0, 10.0),
                width=1.2,
                height=0.6,
                start=(1.0, 1.0, 0.0),
                goal=(9.0, 8.5, 0.0),
                obstacles=(
                    (0.0, 4.0, 4.5, 4.4),
                    (5.5, 4.0, 10.0, 4.4),
                    (6.8, 0.0, 7.2, 5.0),
                    (6.8, 6.0, 7.2, 10.0),
                ),
            )
            medium = SE2PianoMap(
                name="medium",
                low=(0.0, 0.0),
                high=(10.0, 10.0),
                width=1.2,
                height=0.6,
                start=(1.0, 1.0, 0.0),
                goal=(8.0, 8.0, 0.0),
                obstacles=(
                    (0.0, 2.5, 2.0, 2.9),
                    (2.9, 2.5, 10.0, 2.9),
                    (4.5, 0.0, 4.9, 3.5),
                    (4.5, 4.4, 4.9, 10.0),
                    (0.0, 6.0, 6.0, 6.4),
                    (6.9, 6.0, 10.0, 6.4),
                ),
            )
            hard = SE2PianoMap(
                name="hard",
                low=(0.0, 0.0),
                high=(10.0, 10.0),
                width=1.2,
                height=0.6,
                start=(1.0, 1.0, 0.0),
                goal=(9.0, 9.0, 0.0),
                obstacles=(
                    (0.0, 2.0, 2.0, 2.4),
                    (2.85, 2.0, 10.0, 2.4),
                    (4.2, 0.0, 4.6, 3.0),
                    (4.2, 3.85, 4.6, 10.0),
                    (0.0, 5.2, 5.8, 5.6),
                    (6.65, 5.2, 10.0, 5.6),
                    (7.8, 0.0, 8.2, 6.8),
                    (7.8, 7.65, 8.2, 10.0),
                ),
            )
            PRESETS = {"easy": easy, "medium": medium, "hard": hard}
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

            assert load_se2_map("hard") == hard
            """
        ),
        md("## Use with planner experiments"),
        code(
            r"""
            task = make_se2_task_from_map(easy, rotation_weight=2.0)
            print(task)
            print("objective config:", task.objective.config())
            print("start valid:", task.space.is_valid(task.start))
            print("goal valid:", task.space.is_valid(task.goal))
            """
        ),
        md(
            r"""
            ## Notes

            * The three maps live under `data/piano/`; the cost notebook loads
              them by short name.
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
            # SE(2) piano: rotation-weighted cost on three maps

            This notebook runs the same six planner setups as the Moonwalker cost
            notebook on the three saved piano maps. Each map forces multiple
            rotations at narrow passages. The true objective charges rotation
            twice as much as the configuration-space metric:

            `c_true(a, b) = sqrt(||p_b - p_a||^2 + (2 r dtheta_wrap)^2)`.

            The cheap estimate is the unit-weight metric

            `c_hat(a, b) = sqrt(||p_b - p_a||^2 + (r dtheta_wrap)^2) = space.distance(a, b)`,

            with `r` the rectangle's half-diagonal. Since `c_hat <= c_true` for
            every edge, the estimator is admissible. Stock OMPL (`AORRTC-i` and
            `RRT-Connect-i`) stays a path-length reference; the Python variants
            use the true cost in their accounting. Work accounting is deliberately
            not reported in this notebook.
            """
        ),
        md(
            r"""
            ## Setup

            Protocol: 10 s wall-clock budget, seeds 0-2, range 0.5, true rotation
            weight 2.0, estimator rotation weight 1.0. The six setups are identical
            to the Moonwalker experiment. Results are written to
            `results/frozen/piano_cost_<map>/`.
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
                RRTConnectI,
            )
            from planbench.viz import plot_cost_time_results, plot_path_results

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            RESULTS = ROOT / "results"
            FROZEN = RESULTS / "frozen"
            FROZEN.mkdir(parents=True, exist_ok=True)
            store = RunStore(RESULTS)

            BUDGET = Budget(max_time=10.0)
            SEEDS = (0, 1, 2)
            ROTATION_WEIGHT = 2.0
            ESTIMATOR_ROTATION_WEIGHT = 1.0
            RESULT_PREFIX = "piano_"
            MAP_NAMES = ("easy", "medium", "hard")
            SINGLE_EVENT_LABELS = ("AORRTC-i",)

            SETUPS = (
                Setup("AORRTC-i", AORRTCI, {"range": 0.5}),
                Setup("AORRTC-r", AORRTCR, AORRTCParams(range=0.5)),
                Setup("AORRTC-rs", AORRTCRS, AORRTCParams(range=0.5)),
                Setup("AORRTC*", AORRTCStar, AORRTCParams(range=0.5)),
                Setup("RRT-Connect-i", RRTConnectI, {"range": 0.5}),
                Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
            )
            """
        ),
        md(
            r"""
            ## True, estimated, and original edge costs

            The table samples a few edges per map. For this objective the estimate
            and the original unit-weight cost are the same function; the column
            `estimate <= true` checks admissibility.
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
                            "true (w=2)": true,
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
        md("## Experiment 1: `easy`"),
        code(
            r"""
            experiment_easy = run_map_experiment("easy", SETUPS, name="cost")
            """
        ),
        md("## Experiment 2: `medium`"),
        code(
            r"""
            experiment_medium = run_map_experiment("medium", SETUPS, name="cost")
            """
        ),
        md("## Experiment 3: `hard`"),
        code(
            r"""
            experiment_hard = run_map_experiment("hard", SETUPS, name="cost")
            """
        ),
        md(
            r"""
            ## Notes

            * The true objective uses `rotation_weight=2.0`; the estimator uses
              `estimator_rotation_weight=1.0` and is exactly the configuration-space
              metric.
            * The same six setups and three seeds are used on every map. The stock
              OMPL references are path-length references; their stored paths are
              rescored with the true objective by the experiment helper.
            * Only the cost-time and path artifacts are written; no cost-accounting
              tables or bars are produced here.
            * Results live under `results/frozen/piano_cost_<map>/`.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("SE(2) piano cost"))


def panda_cost() -> nbformat.NotebookNode:
    cells = [
        md(
            r"""
            # Panda: rotation-weighted cost on seven MotionBenchMaker tasks

            The notebook tests two rotation-aware cost settings on the seven
            MotionBenchMaker Panda environments used in the AORRTC paper. Query
            index 2 is used in every environment; all seven endpoints are
            collision-free, and none has a collision-free direct joint-space
            path (which avoids OMPL AORRTC's zero-length simplification case).

            The two settings both keep an admissible cheap estimator:

            1. **joint_weighted** — true cost is a weighted joint norm with the
               wrist joints `panda_joint5..7` weighted 2 and the other joints 1:
               `c(a,b) = sqrt(sum_i (w_i dq_i)^2)`. The estimator is the original
               unit-weight joint path length `sqrt(sum_i dq_i^2)`.
            2. **end_effector** — true cost integrates the end-effector twist along
               the joint straight edge:
               `c(a,b) = integral sqrt(||J_v d||^2 + (w ||J_w d||)^2) dt` with
               `w = 2 m/rad`. The estimator is the endpoint pose chord
               `sqrt(||p_b-p_a||^2 + (w theta(R_a,R_b))^2)`. The original joint
               path length is displayed for reference but is not an admissible
               bound for this setting.

            The endpoint chord is always below the integrated path length, and
            the weighted joint estimator is coordinate-wise below its true cost.
            """
        ),
        md(
            r"""
            ## Setup

            Protocol: 10 s wall-clock budget, seeds 0-2, range 0.5. The planner
            setups are the same six as the Moonwalker experiment. Cost-accounting
            work is reported only for the integral (`end_effector`) setting.
            Results are written to `results/frozen/panda_cost_<setting>_<map>/`.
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
            from planbench.envs.mbm import PROBLEMS, make_mbm_task
            from planbench.planners import (
                AORRTCI,
                AORRTCParams,
                AORRTCR,
                AORRTCRS,
                AORRTCStar,
                RRTConnect,
                RRTConnectI,
            )
            from planbench.viz import plot_cost_accounting_results, plot_cost_time_results

            ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
            RESULTS = ROOT / "results"
            FROZEN = RESULTS / "frozen"
            FROZEN.mkdir(parents=True, exist_ok=True)
            store = RunStore(RESULTS)

            BUDGET = Budget(max_time=10.0)
            SEEDS = (0, 1, 2)
            QUERY_INDEX = 2
            RESULT_PREFIX = "panda_"
            SINGLE_EVENT_LABELS = ("AORRTC-i",)
            ACCOUNTING_TABLE_LABELS = ("AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect")
            ACCOUNTING_BAR_LABELS = ("AORRTC-rs", "AORRTC*")

            COST_SETTINGS = {
                "joint_weighted": {
                    "true_cost": "joint_weighted",
                    "estimator": "path_length",
                    "rotation_weight": 2.0,
                },
                "end_effector": {
                    "true_cost": "end_effector",
                    "estimator": "end_effector_endpoint",
                    "rotation_weight": 2.0,
                    "quadrature_nodes": 16,
                },
            }
            INTEGRAL_SETTINGS = ("end_effector",)

            SETUPS = (
                Setup("AORRTC-i", AORRTCI, {"range": 0.5}),
                Setup("AORRTC-r", AORRTCR, AORRTCParams(range=0.5)),
                Setup("AORRTC-rs", AORRTCRS, AORRTCParams(range=0.5)),
                Setup("AORRTC*", AORRTCStar, AORRTCParams(range=0.5)),
                Setup("RRT-Connect-i", RRTConnectI, {"range": 0.5}),
                Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
            )
            """
        ),
        md(
            r"""
            ## Cost-function audit

            For each setting, sample configuration edges and compare the original
            joint path length, the admissible estimator, and the true objective.
            A point below the diagonal in the two plots is an admissible edge cost;
            the table also checks `estimate <= true` explicitly.
            """
        ),
        code(
            r"""
            def sample_cost_edges(setting, n_edges=160, seed=0):
                task = make_mbm_task(
                    "box", QUERY_INDEX, **COST_SETTINGS[setting]
                )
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


            for setting in COST_SETTINGS:
                task, audit = sample_cost_edges(setting)
                print("setting:", setting)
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
                fig.suptitle(f"{setting}: true cost vs original and estimator")
                fig.tight_layout()
                fig.savefig(
                    FROZEN / f"panda_cost_{setting}_cost_functions.png",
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

            The wrapper builds a task from the selected cost setting, runs the
            shared six planner setups through `run_experiment`, saves the generic
            cost-time tables and curves, and calls the cost-accounting helper only
            for the integral setting.
            """
        ),
        code(
            r"""
            def run_panda_experiment(setting, problem, setups):
                task = make_mbm_task(
                    problem, QUERY_INDEX, **COST_SETTINGS[setting]
                )
                name = f"cost_{setting}_{problem}"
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
                    objective_curve_title=f"{setting} true objective: best cost over time",
                    secondary_curve_title="original joint path length: best path length over time",
                    objective_filename="anytime_objective.png",
                    secondary_filename="anytime_original.png",
                )
                if setting in INTEGRAL_SETTINGS:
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
            ## Experiments

            The seven MotionBenchMaker environments are run for both settings.
            Index 2 is fixed as the development query.
            """
        ),
        code(
            r"""
            experiments = {}
            for setting in COST_SETTINGS:
                for problem in PROBLEMS:
                    experiments[(setting, problem)] = run_panda_experiment(
                        setting, problem, SETUPS
                    )
            print("completed experiments:", len(experiments))
            """
        ),
        md(
            r"""
            ## Notes

            * The default `make_mbm_task(problem, index)` still returns the
              original unweighted joint path length, so other users get the
              published MotionBenchMaker baseline without passing cost arguments.
            * `joint_weighted` uses the wrist weights 2 and the original path
              length as its estimator. `end_effector` uses the integrated twist
              with orientation weight 2 m/rad and the endpoint pose chord as its
              estimator; the 16-node quadrature is reported in the objective
              configuration.
            * The augmented search uses the objective's admissible heuristic
              (`Objective.heuristic`) rather than the configuration distance, so
              the weights remain valid for the cost-bounded search.
            * Cost-accounting tables and bars are written only under the integral
              setting directories. The joint-weighted directories contain the
              quality table and cost-time curves.
            * Results live under `results/frozen/panda_cost_<setting>_<map>/`.
            """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("Panda cost settings"))


def moonwalker_construct() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # Moonwalker map construction

        This notebook is the construction interface for the editable Moonwalker
        terrain. A map is described by:

        - bounds and query (`low`, `high`, `start`, `goal`);
        - a list of Gaussian hills;
        - a list of circular obstacles `(x, y, radius)`.

        Each hill has `center`, `height`, `width_x`, `width_y`, and `rotation`.
        Its height at `(x, y)` is

        `A exp(-(u / width_x)^2 - (v / width_y)^2)`,

        where `(u, v)` are the rotated coordinates about the hill centre. The
        total height is the sum of all hills. Rotations are in radians.

        A configuration is saved as a directory `data/moonwalker/<name>/` with
        `map.json`, `2d.png`, and `3d.html`, and can be loaded later for planner
        experiments. The map is shown both as a 2-D heatmap and a Plotly 3-D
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
        available for editing or selection in the construction flow below.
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
        md(
            """
        ## Construct or load

        Set `MAP_PATH` to a map directory, `map.json`, or a legacy flat JSON
        file to inspect an already saved map. Set `PRESET_NAME` to
        `"labyrinth"`, `"mountain"`, or `"serpentine"` to use one of the restored
        configurations. With both `None`, the `constructor-demo` example below is
        constructed. `SAVE_NAME` can be set to a name, or `None` to skip writing.
        """
        ),
        code(
            """
        MAP_PATH = None  # e.g. ROOT / "data/moonwalker/constructor-demo/map.json"
        PRESET_NAME = None  # "labyrinth", "mountain", or "serpentine"
        SAVE_NAME = "constructor-demo" if MAP_PATH is None and PRESET_NAME is None else None

        if MAP_PATH is not None:
            map_config = load_moonwalker_map(MAP_PATH)
        elif PRESET_NAME is not None:
            map_config = PRESETS[PRESET_NAME]
        else:
            map_config = MoonwalkerMap(
                name="constructor-demo",
                low=(0.0, 0.0),
                high=(10.0, 10.0),
                start=(0.5, 0.5),
                goal=(9.5, 9.5),
                hills=(
                    Hill(
                        center=(3.0, 2.8),
                        height=2.6,
                        width_x=0.8,
                        width_y=2.0,
                        rotation=np.deg2rad(32.0),
                    ),
                    Hill(
                        center=(6.8, 6.4),
                        height=1.8,
                        width_x=1.8,
                        width_y=0.55,
                        rotation=np.deg2rad(52.0),
                    ),
                ),
                obstacles=((3.0, 7.0, 0.5), (7.2, 3.0, 0.6)),
            )

        print(map_config)
        print("hills:", len(map_config.hills), "obstacles:", len(map_config.obstacles))
        """
        ),
        md("## 2-D heatmap"),
        code(
            """
        fig = plot_moonwalker_map(map_config)
        plt.show()
        """
        ),
        md("## 3-D surface"),
        code(
            """
        fig_3d = plot_moonwalker_3d(map_config)
        fig_3d.show()
        """
        ),
        md(
            """
        ## Save and reload

        Saving writes `data/moonwalker/<name>/map.json`, `2d.png`, and
        `3d.html`. The reload check below verifies that all hills, obstacles,
        bounds, and the query survive the JSON round trip.
        """
        ),
        code(
            """
        saved_dir = None
        if SAVE_NAME is not None:
            saved_dir = save_moonwalker_map(map_config, SAVE_NAME)
            fig_2d = plot_moonwalker_map(map_config)
            fig_2d.savefig(saved_dir / "2d.png", dpi=160, bbox_inches="tight")
            plt.close(fig_2d)
            fig_3d = plot_moonwalker_3d(map_config)
            fig_3d.write_html(saved_dir / "3d.html", include_plotlyjs="cdn")
            print("saved:", saved_dir)
            assert (saved_dir / "map.json").is_file()
            assert (saved_dir / "2d.png").is_file()
            assert (saved_dir / "3d.html").is_file()

        if saved_dir is not None:
            loaded = load_moonwalker_map(saved_dir)
            assert loaded.hills == map_config.hills
            assert loaded.obstacles == map_config.obstacles
            assert loaded.low == map_config.low
            assert loaded.high == map_config.high
            assert loaded.start == map_config.start
            assert loaded.goal == map_config.goal
            print("loaded:", loaded.name)
        """
        ),
        md(
            """
        ## Use with planner experiments
        """
        ),
        code(
            """
        task = make_moonwalker_task_from_map(map_config, objective="terrain")
        print(task)
        print("start valid:", task.space.is_valid(task.start))
        print("goal valid:", task.space.is_valid(task.goal))
        """
        ),
        md(
            """
        ## Notes

        * To load an existing map, set `MAP_PATH` to its directory, its
          `map.json`, or a legacy flat JSON file, and rerun the construct/load,
          heatmap, and surface cells.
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
