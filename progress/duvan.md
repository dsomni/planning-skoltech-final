# Duvan Mendoza · Phase 4 · AORRTC cost bounds

**Recommendation.** Keep the original strict bound without forced restarts.
Giving the planner room to explore longer paths sometimes helped after
shortcutting. At one second the adaptive rule showed no clear advantage over
strict batches, and switching from the original schedule raised median paired
costs on Moonwalker and PointMaze.

## Done

The [planner](../src/planbench/planners/aorttc.py) supports seven settings.
The original schedule keeps each refinement search uncapped. The other six
restart after at most 128 extension attempts. These use a strict bound, fixed
slack of 5%, 10% or 20%, a 10% pulse after two stalls, or adaptive slack.
Adaptive slack grows by four percentage points per stalled batch up to 20%,
then scales by the remaining budget fraction. Only a validated improvement
can replace the incumbent. See the [design](../experiments/bound_relaxation.yaml),
[decisions](../docs/decisions.md) and [reproduction steps](../experiments/README.md).

The [executed notebook](../notebooks/05_bound_relaxation.ipynb) covers 4,910
unique runs in the main study and 180 in a separate Panda follow-up. The
[audit](../results/frozen/relaxation/audit.json) verified matched initial
solutions across 270 work-limited groups and replayed 14 improvement traces.

## Evidence at one second

Each row covers three held-out queries with seeds 100–119. Savings are the
median of 100 × (1 − adaptive cost / reference cost) for jointly solved pairs.
Positive values favor adaptive. Brackets give 95% bootstrap intervals from
2,000 resamples of whole seeds, conditional on the three fixed queries.

| Task | Adaptive solved | Savings vs strict batches (%) | Savings vs original (%) | Adaptive paths passing finer checks |
|---|---:|---:|---:|---:|
| Moonwalker | 60/60 | +0.23 [−0.29, +0.79] | −1.15 [−1.49, −0.87] | 60/60 |
| SE(2) piano | 60/60 | 0.00 [0.00, +0.35] | 0.00 [−0.32, 0.00] | 58/60 |
| PointMaze | 60/60 | 0.00 [−0.81, +0.27] | −0.72 [−1.23, −0.09] | 57/60 |
| Panda | 40/60 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 36/40 |

- **Moonwalker.** Adaptive converted 123 of 3,403 over-bound candidates
  into improvements. The original still won 59 of 60 paired comparisons.
  Fixed 10% slack raised cost by 36.1% against strict batches. Reintegrating
  with shorter panels gave a similar 36.4% penalty.
- **Piano.** Fixed 20% saved 1.09% against strict batches but only 0.08%
  against the original, with an interval touching zero. This exploratory
  result depends on the choice of reference.
- **Panda.** No adaptive run reached a relaxed batch at one second. In the
  [follow-up](../results/frozen/relaxation/panda_work/summary.csv) with a cap
  of 1,000 extensions, all three methods solved 45/60. Adaptive activated in
  12/60 runs, produced zero over-bound candidates and stopped early for lack
  of usable samples in 41/60. The median paired saving was zero.

[Strict-batch comparison](../results/frozen/relaxation/summary.csv) ·
[Original comparison](../results/frozen/relaxation/vs_original.csv) ·
[Convergence](../results/frozen/relaxation/convergence.png) ·
[Cost distributions](../results/frozen/relaxation/cost_distributions.png) ·
[Example paths](../results/frozen/relaxation/paths.png) ·
[Sensitivity](../results/frozen/relaxation/sensitivity.png)

## Risks and next experiment

The standard validator accepted 1,538 final paths in 1,680 one-second trials.
[Finer checks](../results/frozen/relaxation/geometry_summary.csv) rejected 34
maze, 16 piano and 28 Panda paths. This leaves 1,460 passing paths. Restricting
each comparison to pairs passing on both sides preserves the main conclusion.
The Panda sphere model omits self-collision. Its [endpoint screen](../results/frozen/relaxation/panda_endpoints.csv)
rejected every bookshelf_small and table_pick goal. We used box 2 and cage 3
and 4. Ten workers shared one machine, so deadline results depend on load.

The next experiment should use the finer geometry during planning, starting
with exact wall distances in PointMaze. Keep this study as the reference for
the repository's existing collision resolution.
