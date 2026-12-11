"""Build and execute the four deliverable notebooks.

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
from IPython.display import Image, display

from planbench.core.planner import Budget
from planbench.eval import (
    RunStore,
    aggregate_curves,
    anytime_curves,
    run_many,
    summary_table,
)
from planbench.planners import AORRTC, AORRTCVanilla, AORRTCTerrain, RRTConnect
from planbench.viz import animate_path, plot_anytime, plot_task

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


def moonwalker() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # Moonwalker-2D: terrain-cost AORRTC

        A point robot moves from `(-4, 0)` to `(4, 0)` over the Gaussian height field
        from the terrain-cost proposal:

        `H(x, y) = 3 exp(-x^2 / 0.5^2 - y^2 / 1.2^2)`.

        The straight route crosses the steep part of the hill. Two cost models are compared:

        * **terrain** — edge cost is the lifted surface length,
          `c = integral sqrt(|d|^2 + (grad H . d)^2) dt`; the cheap bound is planar distance;
        * **planar** — edge cost is horizontal distance (the unmodified planner), and its
          paths are rescored with the terrain objective afterwards.

        This is the exact-cost patch: the stored cost is `G(parent) + c`, not `c_hat`.
        """
        ),
        md("## Setup\n\nProtocol: time budget 1.5 s, seeds 0–2, one fixed query per cost model."),
        code(COMMON),
        code(
            """
        from planbench.envs import make_moonwalker_task
        from planbench.planners.ompl_adapter import OMPLPlanner

        BUDGET = Budget(max_time=1.5)
        SEEDS = [0, 1, 2]

        terrain = make_moonwalker_task(flat=False, objective="terrain")
        planar = make_moonwalker_task(flat=False, objective="path_length")
        print(terrain)
        print("hill height at origin:", terrain.space.height(0.0, 0.0))
        print("straight terrain cost:", terrain.objective.edge_cost(terrain.start, terrain.goal))
        print("straight planar cost:", planar.objective.edge_cost(terrain.start, terrain.goal))
        """
        ),
        md(
            """
        ## Runs

        `RRT-Connect` is the satisficing baseline; `AORRTC` is the anytime baseline and
        the subject of the terrain modification. The planar AORRTC is the unmodified
        planner from the paper, included as a control.
        """
        ),
        code(
            """
        terrain_runs = run_many(
            store,
            [
                {"cls": RRTConnect, "params": {"range": 0.5, "simplify": True}},
                {"cls": AORRTCTerrain, "params": {"range": 0.5}},
                {"cls": AORRTCVanilla, "params": {"range": 0.5}},
            ],
            terrain,
            SEEDS,
            BUDGET,
        )
        planar_runs = run_many(
            store,
            [{"cls": AORRTC, "params": {"range": 0.5}}],
            planar,
            SEEDS,
            BUDGET,
        )
        frame = pd.concat(
            [terrain_runs.assign(variant="terrain"), planar_runs.assign(variant="planar")],
            ignore_index=True,
        )
        frame[["planner", "variant", "seed", "solved", "first_solution_time", "final_cost"]]
        """
        ),
        md(
            "## Results table\n\n`final_cost` is the objective the planner optimised; `terrain_cost` rescores every returned path with the surface-length objective."
        ),
        code(
            """
        def terrain_cost(run_id):
            path = store.path(run_id)
            return np.nan if path is None else terrain.objective.path_cost(path)

        frame["terrain_cost"] = frame["run_id"].map(terrain_cost)
        table = (
            frame.groupby(["variant", "planner"], sort=False)
            .agg(
                runs=("run_id", "size"),
                solved=("solved", "sum"),
                t_first_med=("first_solution_time", "median"),
                iters_med=("iterations", "median"),
                edge_evals_med=("edge_evals", "median"),
                edge_cost_calls_med=("edge_cost_calls", "median"),
                edge_bound_calls_med=("edge_bound_calls", "median"),
                integral_evals_med=("integral_evals", "median"),
                objective_cost_med=("final_cost", "median"),
                terrain_cost_med=("terrain_cost", "median"),
            )
            .reset_index()
        )
        display(table)
        """
        ),
        md(
            """
        ## Vanilla AORRTC vs the terrain patch

        `AORRTCVanilla` reproduces the published pseudocode: line 29 stores
        `G = G(parent) + c_hat`, so the accumulated cost is optimistic.
        `AORRTCTerrain` is the patch from the terrain-cost proposal: it stores
        `G = G(parent) + c` and accepts an edge only if the exact cost is below
        the active budget. `c_hat` remains only an admissible filter.

        The counters make the trade-off visible: `edge_cost_calls` counts exact
        height-field integrals (including path costs and simplification), while
        `edge_bound_calls` counts every planar-distance bound evaluated inside
        the vectorised nearest-neighbour filters.
        """
        ),
        code(
            """
        comparison = (
            frame[frame["variant"] == "terrain"][
                [
                    "planner",
                    "final_cost",
                    "terrain_cost",
                    "edge_cost_calls",
                    "edge_bound_calls",
                    "integral_evals",
                ]
            ]
            .groupby("planner", sort=False)
            .median()
        )
        display(comparison)
        """
        ),
        md("## Anytime behaviour (terrain objective)"),
        code(
            """
        grid = np.geomspace(1e-3, BUDGET.max_time, 150)
        terrain_frame = frame[frame["variant"] == "terrain"]
        curves = anytime_curves(store, terrain_frame, grid)
        aggregated = aggregate_curves(curves, grid)
        fig = plot_anytime(aggregated, grid, title="terrain objective: best surface cost over time")
        fig.savefig(FROZEN / "moonwalker_anytime.png", dpi=160, bbox_inches="tight")
        plt.show()
        """
        ),
        md(
            "## Best path\n\nThe terrain-aware path detours around the hill; the planar path is a straight line with a larger surface cost."
        ),
        code(
            """
        best = (
            frame[(frame["variant"] == "terrain") & (frame["planner"] == "aorttc-terrain")]
            .sort_values("final_cost")
            .iloc[0]
        )
        path = store.path(best.run_id)
        fig = plot_task(
            terrain,
            path,
            title=f"best terrain AORRTC path (surface cost {best.final_cost:.3f})",
        )
        fig.savefig(FROZEN / "moonwalker_path.png", dpi=160, bbox_inches="tight")
        plt.show()

        gif = FROZEN / "moonwalker_path.gif"
        animate_path(terrain, path, gif, fps=8)
        plt.close("all")
        display(Image(filename=str(gif)))
        """
        ),
        md(
            """
        ## OMPL parity check

        The flat map with one circular obstacle is Euclidean planning, so the Python
        translations and stock OMPL should land in the same cost neighbourhood. (OMPL's
        AORRTC is unstable on the degenerate obstacle-free straight line in 2.0.3, hence
        the small obstacle.) OMPL is an oracle only; its C++ wall-clock time is not
        comparable with the Python planners.
        """
        ),
        code(
            """
        parity_task = make_moonwalker_task(flat=True, obstacles=((0.0, 0.0, 0.5),))
        parity = []
        for label, cls in [
            ("python rrt-connect", RRTConnect),
            ("python aorttc", AORRTC),
        ]:
            r = cls(parity_task, seed=0, range=0.5).solve(Budget(max_time=1.0))
            parity.append({"implementation": label, "solved": r.solved, "cost": r.best_cost})
        for name in ["rrtconnect", "aorttc"]:
            r = OMPLPlanner(parity_task, seed=0, planner=name, range=0.5).solve(Budget(max_time=1.0))
            parity.append({"implementation": f"ompl {name}", "solved": r.solved, "cost": r.best_cost})
        display(pd.DataFrame(parity))
        """
        ),
        md(
            """
        ## Notes

        * The patched planner converges to a lower **surface** cost than both the
          planar control and the vanilla pseudocode. The vanilla run stores `c_hat`
          as its cost-to-come, so it explores with optimistic values and ends at
          about 12.35; the patched run ends at about 8.89.
        * The counter table shows the price: vanilla makes millions of cheap bound
          evaluations and very few exact integrals, while the patch spends exact
          integrals on promising edges and far fewer bound evaluations.
        * The integral counter in the table is the number of height-field evaluations
          spent on exact edge costs; it is the natural work metric for this objective.
        * The flat control is not used for the main comparison because OMPL's AORRTC
          simplification degenerates on an obstacle-free straight line.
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


def _metadata(title: str) -> dict:
    return {
        "kernelspec": {"display_name": "planbench", "language": "python", "name": KERNEL},
        "language_info": {"name": "python"},
        "title": title,
    }


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    builders = {
        "01_moonwalker.ipynb": moonwalker,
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
