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


def moonwalker() -> nbformat.NotebookNode:
    cells = [
        md(
            """
        # Moonwalker-2D: two editable maps and the AORRTC gap

        This notebook runs the same six setups on the two saved maps

        * `data/moonwalker/1-3-separate.json`
        * `data/moonwalker/2-2-merged.json`

        Setup set:

        * **AORRTC-i** — stock OMPL AORRTC, planar path length, no OMPL changes;
        * **AORRTC-r** — published pseudocode accounting (`G = G(parent) + c_hat`);
        * **AORRTC-rs** — edge estimator replaced by the exact cost;
        * **AORRTC*** — exact stored cost with the cheap admissible filter;
        * **RRT-Connect-i** — stock OMPL RRT-Connect, planar path length;
        * **RRT-Connect** — Python RRT-Connect with the true terrain objective for
          accounting and shortcutting.

        The notebook is organised as three layers:

        1. `run_experiment(...)` loads a map, runs the selected setups, and returns
           one result object containing the run frame and derived statistics;
        2. `visualize_experiment(...)` takes that object, plots everything, and
           saves all tables and artifacts;
        3. `run_map_experiment(...)` is the single call used by the two experiment
           cells below.

        OMPL 2.0.3's AORRTC degenerates to a zero-length path when the direct
        start-goal line is collision free. The `2-2-merged` map has no obstacle on
        that line, so its AORRTC-i runs are reported as invalid rather than hidden.
        """
        ),
        md(
            """
        ## Setup

        Protocol: 10 s wall-clock budget, seeds 0–2, range 0.5, range objective
        `terrain`. Cost-time curves use the authors' censored all-trial median:
        a trial without a valid solution at time `t` has infinite cost and stays
        in the median. The accounting bars compare only `AORRTC-rs` and
        `AORRTC*`, as requested; the count tables also show the other Python
        setups.
        """
        ),
        code(
            """
        from dataclasses import dataclass
        from pathlib import Path
        from typing import Any

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from IPython.display import HTML, Image, display

        from planbench.core.path import path_length
        from planbench.core.planner import Budget
        from planbench.core.task import Task
        from planbench.eval import (
            RunStore,
            aggregate_curves,
            anytime_curves,
            path_length_curves,
            run_many,
        )
        from planbench.envs import MoonwalkerMap, load_moonwalker_map, make_moonwalker_task_from_map
        from planbench.planners import (
            AORRTCI,
            AORRTCR,
            AORRTCRS,
            AORRTCStar,
            RRTConnect,
            RRTConnectI,
        )
        from planbench.viz import (
            animate_moonwalker_path,
            place_legend_below,
            plot_anytime,
            plot_moonwalker_3d,
            plot_moonwalker_map,
        )

        ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
        RESULTS = ROOT / "results"
        FROZEN = RESULTS / "frozen"
        FROZEN.mkdir(parents=True, exist_ok=True)
        store = RunStore(RESULTS)

        BUDGET = Budget(max_time=10.0)
        SEEDS = (0, 1, 2)
        MAP_PATHS = {
            "1-3-separate": ROOT / "data" / "moonwalker" / "1-3-separate.json",
            "2-2-merged": ROOT / "data" / "moonwalker" / "2-2-merged.json",
        }

        @dataclass(frozen=True)
        class Setup:
            label: str
            planner: type
            params: dict[str, Any]

        SETUPS = (
            Setup("AORRTC-i", AORRTCI, {"range": 0.5}),
            Setup("AORRTC-r", AORRTCR, {"range": 0.5}),
            Setup("AORRTC-rs", AORRTCRS, {"range": 0.5}),
            Setup("AORRTC*", AORRTCStar, {"range": 0.5}),
            Setup("RRT-Connect-i", RRTConnectI, {"range": 0.5}),
            Setup("RRT-Connect", RRTConnect, {"range": 0.5, "simplify": True}),
        )
        LABEL_BY_PLANNER = {setup.planner.name: setup.label for setup in SETUPS}
        SLUG_BY_LABEL = {
            "AORRTC-i": "aorttc-i",
            "AORRTC-r": "aorttc-r",
            "AORRTC-rs": "aorttc-rs",
            "AORRTC*": "aorttc-star",
            "RRT-Connect-i": "rrt-connect-i",
            "RRT-Connect": "rrt-connect",
        }
        COUNTER_LABELS = ("AORRTC-r", "AORRTC-rs", "AORRTC*", "RRT-Connect")
        BAR_LABELS = ("AORRTC-rs", "AORRTC*")
        """
        ),
        md(
            """
        ## Running utility

        `run_experiment` is the only running entry point. It loads the map,
        executes the selected setups through `RunStore`, derives terrain and
        planar path costs, and returns an `Experiment` object with the per-run
        frame and summary tables. Invalid paths are excluded from cost statistics
        and from path visualisations.
        """
        ),
        code(
            """
        @dataclass
        class Experiment:
            name: str
            map_config: MoonwalkerMap
            setups: tuple[Setup, ...]
            seeds: tuple[int, ...]
            budget: Budget
            task: Task
            frame: pd.DataFrame
            quality: pd.DataFrame
            total_counts: pd.DataFrame
            best_counts: pd.DataFrame

        COUNT_COLUMNS = {
            "cheap": ("edge_bound_calls", "cheap_best"),
            "true": ("edge_cost_calls", "true_best"),
            "nodes": ("integral_evals", "nodes_best"),
        }


        def _last_event_stats(run_id):
            events = store.events(run_id)
            if events.empty:
                return pd.Series(
                    {
                        "t_best": np.nan,
                        "cheap_best": np.nan,
                        "true_best": np.nan,
                        "nodes_best": np.nan,
                    }
                )
            last = events.iloc[-1]
            return pd.Series(
                {
                    "t_best": float(last["time"]),
                    "cheap_best": int(last["edge_bound_calls"]),
                    "true_best": int(last["edge_cost_calls"]),
                    "nodes_best": int(last["integral_evals"]),
                }
            )


        def _count_summary(frame, setups, column_index):
            rows = []
            for setup in setups:
                sub = frame[frame["label"] == setup.label]
                row = {"label": setup.label}
                for metric, columns in COUNT_COLUMNS.items():
                    values = sub[columns[column_index]].astype(float)
                    row[f"{metric}_mean"] = float(values.mean())
                    row[f"{metric}_std"] = (
                        float(values.std(ddof=1)) if len(values) > 1 else 0.0
                    )
                rows.append(row)
            return pd.DataFrame(rows)


        def run_experiment(
            map_path,
            setups,
            name,
            *,
            seeds=SEEDS,
            budget=BUDGET,
        ):
            setups = tuple(setups)
            map_config = load_moonwalker_map(map_path)
            task = make_moonwalker_task_from_map(map_config, objective="terrain")
            frame = run_many(
                store,
                [{"cls": setup.planner, "params": setup.params} for setup in setups],
                task,
                list(seeds),
                budget,
            )
            frame["label"] = frame["planner"].map(LABEL_BY_PLANNER)
            frame["valid_solved"] = frame["solved"] & frame["valid_path"]

            terrain_costs = []
            planar_costs = []
            for _, row in frame.iterrows():
                path = store.path(row["run_id"]) if row["valid_solved"] else None
                if path is None:
                    terrain_costs.append(np.nan)
                    planar_costs.append(np.nan)
                else:
                    terrain_costs.append(task.objective.path_cost(path))
                    planar_costs.append(path_length(task.space, path))
            frame["terrain_cost"] = terrain_costs
            frame["planar_cost"] = planar_costs
            frame = frame.join(
                pd.DataFrame(
                    frame["run_id"].map(_last_event_stats).tolist(), index=frame.index
                )
            )
            frame["valid_first_time"] = frame["first_solution_time"].where(
                frame["valid_solved"]
            )
            frame["valid_best_time"] = frame["t_best"].where(frame["valid_solved"])

            quality = (
                frame.groupby("label", sort=False)
                .agg(
                    runs=("run_id", "size"),
                    solved=("solved", "sum"),
                    valid=("valid_solved", "sum"),
                    t_first_med=("valid_first_time", "median"),
                    t_best_med=("valid_best_time", "median"),
                    surface_cost_med=("terrain_cost", "median"),
                    best_surface_cost=("terrain_cost", "min"),
                    planar_cost_med=("planar_cost", "median"),
                    best_planar_cost=("planar_cost", "min"),
                )
                .reset_index()
            )
            total_counts = _count_summary(frame, setups, 0)
            best_counts = _count_summary(frame, setups, 1)
            return Experiment(
                name=name,
                map_config=map_config,
                setups=setups,
                seeds=tuple(seeds),
                budget=budget,
                task=task,
                frame=frame,
                quality=quality,
                total_counts=total_counts,
                best_counts=best_counts,
            )
        """
        ),
        md(
            """
        ## Visualisation and saving utility

        `visualize_experiment` receives the result object and performs every
        visualisation and save operation: tables to CSV, summary displays,
        cost-vs-time plots, cost-accounting tables and bars, and per-setup 2-D
        path plots, GIF animations, and Plotly 3-D scenes. Path images reuse the
        same `plot_moonwalker_map`, `animate_moonwalker_path`, and
        `plot_moonwalker_3d` functions as the map-construction notebook.
        """
        ),
        code(
            """
        def _display_counter_table(table):
            chosen = table.set_index("label").loc[list(COUNTER_LABELS)].reset_index()
            display_table = pd.DataFrame({"setup": chosen["label"]})
            for metric, label in (
                ("cheap", "cheap c_hat calls"),
                ("true", "true c / integral calls"),
                ("nodes", "integral node evals"),
            ):
                display_table[label] = [
                    f"{mean:,.0f} ± {std:,.0f}"
                    for mean, std in zip(
                        chosen[f"{metric}_mean"], chosen[f"{metric}_std"], strict=True
                    )
                ]
            return display_table


        def _plot_curves(experiment, grid, kind, output_path):
            if kind == "terrain":
                curves = anytime_curves(store, experiment.frame, grid)
                title = "terrain objective: best surface cost over time"
            else:
                curves = path_length_curves(
                    store, experiment.frame, grid, experiment.task.space
                )
                title = "planar path length: best path length over time"
            aggregated = aggregate_curves(curves, grid)
            display_aggregated = {
                LABEL_BY_PLANNER.get(name, name): stats
                for name, stats in aggregated.items()
            }
            for label, stats in display_aggregated.items():
                median = stats["median"]
                finite = np.isfinite(median)
                assert np.all(np.diff(median[finite]) <= 1e-12), label

            fig, ax = plt.subplots(figsize=(7.0, 4.8))
            plot_anytime(
                {
                    name: stats
                    for name, stats in display_aggregated.items()
                    if name != "AORRTC-i"
                },
                grid,
                ax=ax,
                title=f"{experiment.name}: {title}",
            )
            ompl_stats = display_aggregated.get("AORRTC-i")
            if ompl_stats is not None:
                finite = np.isfinite(ompl_stats["median"])
                if finite.any():
                    index = np.flatnonzero(finite)[0]
                    ax.plot(
                        grid[index],
                        ompl_stats["median"][index],
                        "*",
                        color="tab:red",
                        markersize=12,
                        label="AORRTC-i (single event at budget end)",
                    )
            ax.axvline(experiment.budget.max_time, color="0.45", linestyle=":", linewidth=1.0)
            place_legend_below(fig, ax, ncol=3, bottom=0.16)
            fig.savefig(output_path, dpi=160, bbox_inches="tight")
            plt.show()
            plt.close(fig)


        def _plot_accounting_bars(experiment, output_path):
            settings = (
                ("10 s total", experiment.total_counts),
                ("up to final best", experiment.best_counts),
            )
            metrics = (
                ("cheap", "cheap c_hat calls"),
                ("true", "true c / integral calls"),
                ("nodes", "integral node evals"),
            )
            fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6))
            for row_index, (setting, table) in enumerate(settings):
                indexed = table.set_index("label")
                for column_index, (metric, metric_title) in enumerate(metrics):
                    ax = axes[row_index, column_index]
                    means = np.asarray(
                        [indexed.loc[label, f"{metric}_mean"] for label in BAR_LABELS],
                        dtype=float,
                    )
                    stds = np.asarray(
                        [indexed.loc[label, f"{metric}_std"] for label in BAR_LABELS],
                        dtype=float,
                    )
                    labels = list(BAR_LABELS)
                    x = np.arange(len(labels))
                    positive = means > 0
                    colors = ["tab:orange", "tab:green"]
                    ax.bar(x[positive], means[positive], color=np.asarray(colors)[positive], width=0.62)
                    lower = np.minimum(stds[positive], 0.9 * means[positive])
                    ax.errorbar(
                        x[positive],
                        means[positive],
                        yerr=[lower, stds[positive]],
                        fmt="none",
                        ecolor="black",
                        capsize=3,
                        linewidth=1.0,
                    )
                    positive_values = means[positive] + stds[positive]
                    if positive_values.size:
                        y_min = float(positive_values.min() / 10.0)
                        y_max = float(positive_values.max() * 3.0)
                    else:
                        y_min = 1.0
                        y_max = 3.0
                    ax.set_yscale("log")
                    ax.set_ylim(y_min, y_max)
                    for index, (mean, std) in enumerate(zip(means, stds, strict=True)):
                        if mean > 0:
                            ax.text(
                                index,
                                (mean + std) * 1.12,
                                f"{mean:,.0f}",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                            )
                        else:
                            ax.text(
                                index,
                                y_min,
                                "0",
                                ha="center",
                                va="bottom",
                                fontsize=8,
                            )
                    ax.set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
                    # Keep a tick slot for a zero-height bar too; otherwise
                    # autoscaling can clip or shift the label of the zero setup.
                    ax.set_xlim(-0.55, len(labels) - 0.45)
                    ax.set_title(f"{setting}: {metric_title}", fontsize=10)
                    ax.set_ylabel("mean ± std")
                    ax.grid(axis="y", which="both", alpha=0.25)
            fig.suptitle("cost-accounting work (mean ± sample std over 3 seeds)", fontsize=13)
            fig.tight_layout()
            fig.savefig(output_path, dpi=160, bbox_inches="tight")
            plt.show()
            plt.close(fig)


        def visualize_experiment(experiment, *, output_dir=FROZEN):
            out_dir = Path(output_dir) / f"moonwalker_{experiment.name}"
            path_dir = out_dir / "paths"
            path_dir.mkdir(parents=True, exist_ok=True)

            experiment.quality.to_csv(out_dir / "quality.csv", index=False)
            experiment.total_counts.to_csv(out_dir / "total_counts.csv", index=False)
            experiment.best_counts.to_csv(out_dir / "best_counts.csv", index=False)

            print(
                f"=== {experiment.name}: "
                f"{len(experiment.map_config.hills)} hills, "
                f"{len(experiment.map_config.obstacles)} obstacles ==="
            )
            display(experiment.quality)
            invalid = experiment.frame[~experiment.frame["valid_solved"]][
                [
                    "label",
                    "seed",
                    "status",
                    "solved",
                    "valid_path",
                    "validation_reason",
                ]
            ]
            if not invalid.empty:
                print("Runs without a valid solution:")
                display(invalid)

            print("Total within 10 s (mean ± sample std, Python implementations only)")
            display(_display_counter_table(experiment.total_counts))
            print("Up to final best solution (mean ± sample std, Python implementations only)")
            display(_display_counter_table(experiment.best_counts))
            _plot_accounting_bars(experiment, out_dir / "cost_accounting.png")

            grid = np.geomspace(1e-3, experiment.budget.max_time * 1.06, 200)
            _plot_curves(experiment, grid, "terrain", out_dir / "anytime_terrain.png")
            _plot_curves(experiment, grid, "planar", out_dir / "anytime_planar.png")

            for setup in experiment.setups:
                candidates = experiment.frame[
                    (experiment.frame["label"] == setup.label)
                    & experiment.frame["valid_solved"]
                ]
                if candidates.empty:
                    continue
                best = candidates.sort_values("terrain_cost").iloc[0]
                path = store.path(best["run_id"])
                if path is None:
                    continue
                slug = SLUG_BY_LABEL[setup.label]
                title = (
                    f"{setup.label}: terrain {best['terrain_cost']:.3f}, "
                    f"planar {best['planar_cost']:.3f}"
                )
                fig = plot_moonwalker_map(
                    experiment.map_config,
                    path=path,
                    title=title,
                    resolution=300,
                )
                fig.savefig(path_dir / f"{slug}_path.png", dpi=150, bbox_inches="tight")
                plt.show()
                plt.close(fig)

                gif = path_dir / f"{slug}.gif"
                animate_moonwalker_path(
                    experiment.map_config,
                    path,
                    gif,
                    fps=8,
                    title=title,
                    resolution=220,
                    dpi=65,
                    max_frames=30,
                )
                plt.close("all")
                display(Image(filename=str(gif)))

                fig_3d = plot_moonwalker_3d(
                    experiment.map_config,
                    path=path,
                    title=title,
                    resolution=70,
                )
                html_path = path_dir / f"{slug}_3d.html"
                fig_3d.write_html(html_path, include_plotlyjs="cdn")
                link = (Path("..") / html_path.relative_to(ROOT)).as_posix()
                display(
                    HTML(
                        f'<a href="{link}">'
                        f"3-D Plotly: {setup.label}</a>"
                    )
                )

            return out_dir
        """
        ),
        md(
            """
        ## Single experiment entry point

        `run_map_experiment` accepts the map path, the setup list, and an
        experiment name. It calls the running and visualisation utilities in
        sequence.
        """
        ),
        code(
            """
        def run_map_experiment(map_path, setups, name):
            result = run_experiment(map_path, setups, name)
            visualize_experiment(result)
            return result
        """
        ),
        md("## Experiment 1: `1-3-separate`"),
        code(
            """
        experiment_1_3 = run_map_experiment(
            MAP_PATHS["1-3-separate"],
            SETUPS,
            "1-3-separate",
        )
        """
        ),
        md("## Experiment 2: `2-2-merged`"),
        code(
            """
        experiment_2_2 = run_map_experiment(
            MAP_PATHS["2-2-merged"],
            SETUPS,
            "2-2-merged",
        )
        """
        ),
        md(
            """
        ## Notes

        * The two maps are loaded from `data/moonwalker/`; the same setup list is
          used for both.
        * Cost-accounting bars show only `AORRTC-rs` and `AORRTC*`. Tables still
          show the other Python implementations, while OMPL variants are excluded
          from the call-count tables because their internal C++ calls are not
          instrumented.
        * `AORRTC-i` and `RRT-Connect-i` return a single final path through the
          OMPL adapter. `RRT-Connect-i` returns at its first solution; `AORRTC-i`
          returns its final path after the full anytime budget.
        * The `2-2-merged` map has no obstacle on the direct start-goal line, so
          stock OMPL AORRTC 2.0.3 falls into its known zero-length simplification
          degeneracy and is reported as invalid. The other setups still run on
          the same map.
        * Each experiment is saved under `results/frozen/moonwalker_<experiment-name>/`:
          tables, terrain and planar cost-time plots, accounting bars, and
          per-setup 2-D path plots, GIFs, and 3-D Plotly files.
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
