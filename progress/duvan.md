# Duvan Mendoza · Phase 4 · AORRTC cost bounds

[Report](../report/relaxation_duvan/report.pdf) · [Notebook 07](../notebooks/07_bound_relaxation.ipynb) · [Experiment design](../experiments/bound_relaxation.yaml) · [How to reproduce](../experiments/README.md)

## Decision

Keep the original strict schedule with no forced restart limit when minimising
cost on these five queries. Tighten collision sampling before relying on the
accepted paths. The most useful follow-up is to vary the restart limit
independently of relaxation and repeat on new queries.

## Implementation and coverage

The [planner](../src/planbench/planners/aorttc.py) supports two strict controls,
fixed allowances of 5%, 10% and 20%, a one-batch pulse and adaptive relaxation.
All share the first search, objective, validation and deadline guards. The
six capped policies restart after at most 128 extension attempts. Adaptive
relaxation grows with stalled batches and shrinks with the remaining budget.
Only validated improvements can replace the best path.

The [shared queries](../src/planbench/envs/relaxation_queries.py) follow notebooks
01–03. They use the three Moonwalker maps, the Slalom piano and Panda table
pick request 2. After the cylinder correction, both endpoints passed for
699 of 700 [Panda requests](../results/frozen/07_bound_relaxation/panda_endpoints.csv),
including the selected one. The old pilot at commit `1f63d6a` used different
inputs. Its results are excluded.

The [audit](../results/frozen/07_bound_relaxation/audit.json) covers 3,136
unique runs. Reference deadlines, short deadlines and fixed work account
for 2,800 test runs, with another 336 unique development runs. All 136
fixed-work groups matched on the first solution and 35 replays reproduced
the accepted costs and extension counts. No accepted improvement was late.

## Results at 10 seconds for planar tasks and 12 seconds for Panda

Each row uses seeds 100–119. Savings are the median of
100 × (1 − adaptive cost / control cost). Positive values favour adaptive.
Brackets enclose unadjusted 95% bootstrap intervals over 2,000 seed resamples.

| Task | vs [strict batches](../results/frozen/07_bound_relaxation/summary.csv) (%) | vs [original](../results/frozen/07_bound_relaxation/vs_original.csv) (%) | Adaptive wins / ties / losses vs strict batches |
|---|---:|---:|---:|
| Mountain | −0.04 [−0.83, 0.55] | −4.64 [−4.79, −4.17] | 10 / 0 / 10 |
| Serpentine | −0.87 [−1.17, −0.27] | −6.48 [−6.80, −5.70] | 6 / 0 / 14 |
| Labyrinth | −0.93 [−2.15, 0.23] | −4.47 [−5.95, −2.87] | 8 / 1 / 11 |
| Slalom | 0.00 [−2.05, 4.56] | −30.58 [−42.03, −26.42] | 6 / 8 / 6 |
| Panda table pick | 0.00 [−1.15, 0.00] | −2.17 [−9.67, 0.00] | 5 / 8 / 7 |

- **Relaxation alone.** Against strict batches the only interval excluding
  zero favoured strict batches on Serpentine. No [sign test](../results/frozen/07_bound_relaxation/sign_checks.csv)
  reached 5% after Holm adjustment. A sign test uses only non-tied outcomes.
- **Restarts.** Original beat adaptive in all 80 planar pairs. On Slalom,
  even keeping the bound strict and adding the cap raised median paired cost
  by 32.03%. This result concerns one batch size.
- **Timing.** At 0.1 seconds Panda solved 0/140 trials. At 1 second it solved
  140/140. Twelve workers shared a Mac across two sessions. A separate
  1,000-extension comparison controlled for attempts, with no consistent
  adaptive advantage.

## Geometry and scope

The standard validator accepted 700/700 final paths. A
[finer check](../results/frozen/07_bound_relaxation/geometry_summary.csv)
accepted 687/700, rejecting 12 Slalom paths and one Panda path. On Slalom,
17/20 original and 19/20 adaptive paths passed. Original retained its cost
advantage in the 16 jointly passing pairs. On Panda, the paired median gap
fell to zero across 19 pairs. These checks do not certify continuous
collision freedom. The Panda model omits self-collision. The sample covers
one query per map, so seed uncertainty cannot measure variation over maps.
