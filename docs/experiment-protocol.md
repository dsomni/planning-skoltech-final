# Experiment protocol

This file is frozen at the end of week 1. Changing it requires a note in
`docs/decisions.md` and rerunning affected notebooks.

## 1. Units of comparison

A **run** is one planner on one task (one start/goal pair) with one seed and one
budget. A **task** is a `Space` + `Objective` + one query. Seeds control the
planner RNG only; the query is fixed.

Reported runs use two budgets:

- **time budget** — wall-clock, for paper-style claims. Noisy on shared
  machines; always report the machine and the number of seeds.
- **work budget** — planner iterations (extension attempts), for reproducible
  ablations and parity. Work is deterministic given a seed and code version.

Every run records `iterations`, `edge_evals`, `collision_checks`,
`integral_evals`, `first_solution_time`, `first_solution_work`, and the full
`SolutionEvent` trace.

## 2. Metrics

| Metric | Definition |
|---|---|
| success | a valid path was returned within the budget |
| `t_first` | time of the first accepted solution (censored at budget) |
| `w_first` | work of the first accepted solution |
| `cost@t` | cost of the best solution at time `t`; `inf` if none |
| `cost@w` | same, as a function of work |
| final cost | cost of the last accepted solution |
| solve rate | successes / runs, with Clopper–Pearson 95% interval |
| work/edge | iterations and edge evaluations at the budget |
| `edge_cost_calls` | exact `c` evaluations (including path costs and simplification) |
| `edge_bound_calls` | cheap `c_hat` evaluations (including every candidate in vectorised filters) |
| `integral_evals` | height-field integral node evaluations (terrain objective) |
| min clearance | minimum clearance along the best path (when supported) |

Cost-vs-time plots show the median and interquartile band over seeds. Failed
runs enter ECDFs as `inf`, never dropped. Tables report medians with bootstrap
95% intervals.

## 3. Queries and seeds

- Each notebook declares its query set explicitly (start/goal, scene index, or
  maze seed) and stores it in the run metadata.
- Development queries and held-out queries are separate lists. Tuning happens
  only on development queries.
- Use 3 seeds for integration pilots (the four notebooks) and 20+ for reported comparisons. Pair seeds
  across planners within the same implementation; do not pair seeds across
  Python and C++ implementations (different RNG streams).

## 4. Independent validation

Every path is re-validated with `planbench.core.validate.validate_path`
(segment sampling + `Space.is_valid`) and its cost is recomputed with the
objective. A planner result that fails validation is recorded as `invalid` and
excluded from cost statistics, but counted in the solve rate.

## 5. Parity with OMPL

OMPL is a **reference oracle**, not a comparison baseline. Parity is checked
only for the path-length objective (OMPL AORRTC hardcodes `path->length()`).

Tiers, in order:

1. components (steering, collision, nearest neighbour, cost) against analytic
   or brute-force references;
2. invariants (`c_hat <= c`, monotone incumbent, rewired cost never increases);
3. known-optimum tasks (empty space, single gap, flat height field);
4. distributional agreement on identical queries at a fixed **work** budget:
   solve rate within 5 percentage points, median first-solution cost within 10%,
   no systematic sign;
5. cost-vs-work curve shape.

Any tier-4 failure is investigated before experiments are reported. Python/C++
wall-clock ratios are reported as implementation overhead, never as an
algorithmic result.

## 6. Notebooks

One executed notebook per task. Each notebook:

1. states the task and query set;
2. loads or creates runs through `RunStore` (no ad-hoc timing loops);
3. shows a results table and a cost-vs-time plot;
4. shows the environment with the best path (and the search tree where useful);
5. records the budget, seeds, planner parameters, and git version.

Notebook outputs are committed for the four deliverable notebooks; use
`nbstripout` everywhere else.
