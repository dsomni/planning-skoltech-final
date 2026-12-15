# AGENTS.md

Instructions for AI agents and human contributors working in this repository.

## Hard rules

1. **No implementation without a comment for non-obvious logic.** Public
   functions get a docstring; every non-trivial formula, admissibility argument,
   bound update, angle wrap, or quadrature choice gets an inline comment. Do not
   narrate obvious Python line by line.
2. **Determinism.** Every stochastic component takes an explicit
   `numpy.random.Generator`. Never use the global `np.random`, `random`, or
   `time.time()` for budgets. Use `time.perf_counter()`.
3. **Units and conventions.** SI units; angles in radians; `State` is a
   `numpy.ndarray` of shape `(space.dim,)`; paths are `(n, space.dim)` arrays.
4. **Do not edit `materials/reference_implementations/`** except to update the
   provenance file. It is vendored upstream code.
5. **Do not commit** `results/runs/`, `data/`, notebook outputs larger than a few
   MB, videos, or benchmark archives. Curated figures/tables go in
   `results/frozen/`.
6. **Every planner must use the shared `Space`/`Objective`/`Task` interfaces.**
   No planner may import a concrete environment.
7. **Every accepted path must pass `planbench.core.validate.validate_path`**
   independently of the planner that produced it.

## Workflow

```bash
uv sync --all-extras
uv run pytest -m "not slow and not ompl and not mbm"
uv run ruff check . && uv run ruff format --check .
uv run ty check src
uv run pre-commit run -a
```

When adding a planner:

- subclass `planbench.core.planner.Planner`;
- emit a `SolutionEvent` for the first solution and for every strict
  improvement;
- count work (`BudgetTracker.tick`) on every extension attempt;
- add a unit test on an empty 2-D space and a regression test that default
  parameters match the ported baseline.

When adding an environment:

- implement `Space` and `Objective` separately;
- `edge_cost_bound` must be a proven lower bound on `edge_cost`;
- add an analytic test (flat map, straight line, angle wrap, known optimum);
- add a registry entry and a notebook section, not a new harness.

## Experiments and results

- Conduct experiments in notebooks under `notebooks/`, named
  `<n>_<task>_<experiment_name>.ipynb` (for example
  `01_moonwalker_cost.ipynb`).
- Structure experiment notebooks like the cost notebooks: state the task and
  query set, run through the shared `RunStore`/`run_experiment` helpers, then
  present results tables, anytime curves, cost accounting, and path
  visualisations.
- Store the corresponding frozen outputs in
  `results/frozen/<task>_<experiment>_<subtask/map name>/`, one directory per
  task/experiment/subtask or map (for example
  `results/frozen/moonwalker_cost_mountain/` and
  `results/frozen/panda_cost_table_pick/`).
- Define reusable visualisation functions in `src/planbench/viz/*` and call
  them from notebooks. Do not define custom visualisation functions inside
  notebooks; extend the shared helpers instead.
- Use the planners from `src/planbench/planners/`. If an experiment needs
  different behaviour, add a parameter to the existing planner rather than
  duplicating a planner implementation (in a notebook or elsewhere).

## Reporting

- Each member must keep a clear report under `report/<scope>_<name>/` (for
  example `report/cost_dmitry/`), covering their contribution and results.
- Numbers in notebooks must come from `RunStore` (do not inline ad-hoc loops),
  and must state the budget (time and work), number of seeds, and task/query set.
  Use medians with confidence intervals, not single runs.
