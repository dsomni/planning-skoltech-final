"""Build and execute the experiment, map-construction, and 3-D test notebooks.

Usage:
    uv run python scripts/build_notebooks.py

The notebooks are generated from source strings so they stay in sync with the
package API, then executed with the ``planbench`` kernel so their outputs (tables,
curves, paths) are committed as evidence.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
KERNEL = "planbench"


def md(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(textwrap.dedent(text).strip())


COMMON = """
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display

from planbench.core.planner import Budget
from planbench.eval import (
    RunStore,
    aggregate_curves,
    anytime_curves,
    path_length_curves,
    run_many,
    summary_table,
)
from planbench.planners import (
    AORRTC,
    AORRTCI,
    AORRTCR,
    AORRTCRS,
    AORRTCStar,
    AORRTCTerrain,
    AORRTCVanilla,
    RRTConnect,
    RRTConnectI,
)
from planbench.viz import animate_path, place_legend_below, plot_anytime, plot_task

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
RESULTS = ROOT / "results"
FROZEN = RESULTS / "frozen"
FROZEN.mkdir(parents=True, exist_ok=True)
store = RunStore(RESULTS)

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)
print("repo:", ROOT)
print("results:", RESULTS)
"""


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


def se2() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # SE(2) piano mover

        A `1.2 x 0.6` rectangle moves through an L-shaped corridor. The state is
        `(x, y, theta)` with the angle on a circle, so distance and interpolation use
        the shortest wrapped angular displacement:

        `d(q, q') = sqrt(|p - p'|^2 + r^2 * dtheta_wrap^2)`, with `r` the half-diagonal.

        The task is path-length optimal in that metric; the point is to check that the
        same planner code handles a non-Euclidean space and angle wrapping.
        """
        ),
        md("## Setup\n\nProtocol: time budget 1.5 s, seeds 0–2."),
        code(COMMON),
        code(
            """
        from planbench.envs import make_se2_task

        task = make_se2_task()
        print(task)
        print("start valid:", task.space.is_valid(task.start), "goal valid:", task.space.is_valid(task.goal))
        print("radius (half diagonal):", task.space.radius)
        """
        ),
        md(
            "## Angle wrapping\n\n179° to -179° must be a 2° motion, and adding 360° to either endpoint must not change the distance."
        ),
        code(
            """
        a = np.array([0.0, 0.0, np.deg2rad(179.0)])
        b = np.array([0.0, 0.0, np.deg2rad(-179.0)])
        print("distance 179 -> -179:", task.space.distance(a, b))
        print("radius * 2 deg      :", task.space.radius * np.deg2rad(2.0))
        print("midpoint angle [deg]:", np.rad2deg(task.space.interpolate(a, b, 0.5)[2]))
        shifted = np.array([a[0], a[1], a[2] + 2 * np.pi])
        print("2 pi invariance     :", np.isclose(task.space.distance(shifted, b), task.space.distance(a, b)))
        """
        ),
        md("## Runs"),
        code(
            """
        BUDGET = Budget(max_time=1.5)
        SEEDS = [0, 1, 2]
        frame = run_many(
            store,
            [
                {"cls": RRTConnect, "params": {"range": 0.5, "simplify": True}},
                {"cls": AORRTC, "params": {"range": 0.5}},
            ],
            task,
            SEEDS,
            BUDGET,
        )
        display(summary_table(frame))
        """
        ),
        md("## Anytime behaviour"),
        code(
            """
        grid = np.geomspace(1e-3, BUDGET.max_time, 150)
        curves = anytime_curves(store, frame, grid)
        fig = plot_anytime(aggregate_curves(curves, grid), grid, title="SE(2): best path length over time")
        fig.savefig(FROZEN / "se2_anytime.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
        ),
        md("## Best path and motion"),
        code(
            """
        best = frame.sort_values("final_cost").iloc[0]
        path = store.path(best.run_id)
        fig = plot_task(task, path, title=f"best {best.planner} path ({best.final_cost:.3f})")
        fig.savefig(FROZEN / "se2_path.png", dpi=160, bbox_inches="tight")
        plt.show()

        gif = FROZEN / "se2_path.gif"
        animate_path(task, path, gif, fps=10)
        plt.close("all")
        display(Image(filename=str(gif)))
        """
        ),
        md(
            """
        ## Notes

        * The rectangle rotates to turn the inner corner; the animation shows the
          orientation interpolation rather than a point moving along a line.
        * AORRTC's cost is monotonically non-increasing across seeds; the table reports
          medians, the curve reports the median with the interquartile band.
        """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("SE(2) piano mover"))


def maze() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # PointMaze (Gymnasium-Robotics), fixed seed

        A fixed seed of `PointMaze_UMaze-v3` gives a fixed start and goal; the maze walls
        are extracted from the environment and treated as geometric obstacles. The
        MuJoCo dynamics are **not** used: this is a kinematic 2-D planning problem, with
        Gymnasium acting as a map and query provider. Seed 13 puts the start in the top
        corridor and the goal in the bottom-right corner, forcing an S-shaped route.
        """
        ),
        md("## Setup\n\nProtocol: time budget 1.0 s, seeds 0–2."),
        code(COMMON),
        code(
            """
        from planbench.envs import make_point_maze_task

        task = make_point_maze_task(seed=13)
        print(task)
        print("start:", task.start, "goal:", task.goal)
        print("walls:", len(task.space.walls), "radius:", task.space.radius)
        print("valid start/goal:", task.space.is_valid(task.start), task.space.is_valid(task.goal))
        """
        ),
        md("## Runs"),
        code(
            """
        BUDGET = Budget(max_time=1.0)
        SEEDS = [0, 1, 2]
        frame = run_many(
            store,
            [
                {"cls": RRTConnect, "params": {"range": 0.5, "simplify": True}},
                {"cls": AORRTC, "params": {"range": 0.5}},
            ],
            task,
            SEEDS,
            BUDGET,
        )
        display(summary_table(frame))
        """
        ),
        md("## Anytime behaviour"),
        code(
            """
        grid = np.geomspace(1e-3, BUDGET.max_time, 120)
        fig = plot_anytime(
            aggregate_curves(anytime_curves(store, frame, grid), grid),
            grid,
            title="PointMaze: best path length over time",
        )
        fig.savefig(FROZEN / "maze_anytime.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
        ),
        md("## Best path"),
        code(
            """
        best = frame.sort_values("final_cost").iloc[0]
        path = store.path(best.run_id)
        fig = plot_task(task, path, title=f"best {best.planner} path ({best.final_cost:.3f})")
        fig.savefig(FROZEN / "maze_path.png", dpi=160, bbox_inches="tight")
        plt.show()

        # Gymnasium/MuJoCo's own renderer, driven along the planned path.
        from planbench.viz import render_pointmaze_gif

        gym_gif = FROZEN / "maze_gym_path.gif"
        render_pointmaze_gif(task, path, gym_gif, fps=10)
        display(Image(filename=str(gym_gif)))
        """
        ),
        md(
            """
        ## Notes

        * The same `Space`/`Objective`/`Task` interface as the 2-D custom tasks is used;
          only the map construction differs.
        * The animation uses Gymnasium's own MuJoCo renderer: the green point mass is
          driven along the planned path, so the maze, camera, and walls are exactly the
          ones provided by the environment. The matplotlib figure above is the geometric
          view used for validation.
        * Seed 13 is a development query. The notebook deliberately does not tune on it;
          it is a representative nontrivial U-maze query.
        """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("PointMaze fixed seed"))


def mbm() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # MotionBenchMaker smoke test: 7-DoF Panda

        One Panda problem from MotionBenchMaker (`box`, index 1) is loaded from the
        VAMP-pinned data and planned with the same Python planners. The robot is the
        spherized Panda URDF (sphere collision geometry); scene obstacles are primitives
        (boxes, cylinders, spheres), so validity is an analytic sphere-vs-primitive test.

        This is an integration test, not a benchmark: the point is to show that the
        exact same planner code runs in a 7-DoF joint space.
        """
        ),
        md(
            "## Setup\n\nProtocol: time budget 2.0 s (RRT-Connect) / 1.5 s (AORRTC), seed 0. The data is fetched by `scripts/fetch_mbm.py`."
        ),
        code(COMMON),
        code(
            """
        from planbench.envs.mbm import make_mbm_task
        from planbench.viz.scene3d import plot_mbm_task

        task = make_mbm_task("box", 1)
        print(task)
        print("joints:", task.space.model.joint_names)
        print("collision spheres:", len(task.space.model.sphere_radii))
        print("scene primitives:", len(task.space.primitives))
        print("start valid:", task.space.is_valid(task.start), "goal valid:", task.space.is_valid(task.goal))
        """
        ),
        md("## Runs"),
        code(
            """
        frame = run_many(
            store,
            [
                {"cls": RRTConnect, "params": {"range": 0.5, "simplify": True}},
                {"cls": AORRTC, "params": {"range": 0.5}},
            ],
            task,
            [0],
            Budget(max_time=2.0),
        )
        display(summary_table(frame))
        """
        ),
        md(
            "## Path in 3-D\n\nRobot collision spheres at the start, goal, and along the path; obstacles as primitives."
        ),
        code(
            """
        import plotly.io as pio

        pio.renderers.default = "plotly_mimetype"
        best = frame.sort_values("final_cost").iloc[0]
        path = store.path(best.run_id)
        fig = plot_mbm_task(task, path, title=f"Panda box problem: {best.planner} path ({best.final_cost:.3f})")
        fig.write_html(FROZEN / "mbm_box_scene.html", include_plotlyjs="cdn")
        fig.show()
        """
        ),
        md(
            """
        ## Notes

        * `table_pick` was not used: in the spherized model every `table_pick` goal we
          checked collides with the target object, because the goal is a grasp pose. The
          `box` scene has valid start/goal configurations across the checked indices.
        * Motion validity uses the same `motion_resolution` sampling as the 2-D tasks;
          the cost is joint-space path length, exactly the objective OMPL AORRTC uses.
        * This is the only 7-DoF run in the project; it is a smoke test, not a comparison.
        """
        ),
    ]
    return nbformat.v4.new_notebook(cells=cells, metadata=_metadata("MotionBenchMaker smoke test"))


def moonwalker_3d_path_test() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # Moonwalker 3-D path projection test

        A planner path is stored as a sequence of planar waypoints. Plotting only
        those vertices as a 3-D line makes each segment a straight chord above a
        curved hill. The 3-D visualisation now densifies every planar segment and
        lifts each sample to `H(x, y)`, so the rendered line follows the surface.

        This is a lightweight visual test; it does not rerun any planning
        experiment. It uses the stored AORRTC-i path for `labyrinth` when
        available, with a simple fallback path otherwise.
        """
        ),
        code(
            """
        from pathlib import Path

        import numpy as np
        import pandas as pd
        import plotly.io as pio

        from planbench.envs import load_moonwalker_map
        from planbench.eval import RunStore
        from planbench.viz import plot_moonwalker_3d

        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
        pio.renderers.default = "plotly_mimetype"
        map_config = load_moonwalker_map(ROOT / "data" / "moonwalker" / "labyrinth.json")
        store = RunStore(ROOT / "results")
        """
        ),
        code(
            """
        records = store.index()
        candidates = pd.DataFrame()
        if not records.empty:
            candidates = records[
                (records["planner"] == "aorttc-i")
                & (records["task"] == "labyrinth")
                & (records["solved"])
                & (records["valid_path"])
            ]
        if candidates.empty:
            path = np.array([[0.5, 0.5], [3.0, 3.0], [6.0, 6.0], [9.5, 9.5]])
            source = "synthetic fallback path"
        else:
            selected = candidates.sort_values("timestamp").iloc[-1]
            path = store.path(selected["run_id"])
            source = f"stored AORRTC-i run {selected['run_id']} (seed {int(selected['seed'])})"
        print(source)
        print("stored vertices:", len(path))
        """
        ),
        code(
            """
        fig = plot_moonwalker_3d(
            map_config,
            path=path,
            title=f"{map_config.name}: AORRTC-i path projected onto the surface",
            resolution=90,
        )
        fig.show()
        """
        ),
        md(
            """
        The visible line is a dense surface polyline: each planar segment is
        resampled at the space's motion resolution and every sample is lifted to
        `H(x, y)`. The linked 3-D files generated by the experiment notebook use
        this same function.
        """
        ),
    ]
    return nbformat.v4.new_notebook(
        cells=cells, metadata=_metadata("Moonwalker 3-D path projection test")
    )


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


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    builders = {
        "001_moonwalker_construct.ipynb": moonwalker_construct,
        "002_moonwalker_3d_path_test.ipynb": moonwalker_3d_path_test,
        "01_moonwalker_cost.ipynb": moonwalker_cost,
        "02_se2_piano.ipynb": se2,
        "03_point_maze.ipynb": maze,
        "04_mbm_panda.ipynb": mbm,
    }
    for filename, builder in builders.items():
        path = NOTEBOOKS / filename
        notebook = builder()
        path.write_text(nbformat.writes(notebook) + "\n")
        print(f"executing {filename} ...", flush=True)
        client = NotebookClient(
            notebook,
            kernel_name=KERNEL,
            timeout=900,
            allow_errors=False,
            resources={"metadata": {"path": str(ROOT)}},
        )
        client.execute()
        nbformat.write(notebook, path)
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
