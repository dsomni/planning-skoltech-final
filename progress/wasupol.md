# Wasupol · Which ingredients of AORRTC matter?

**Recommendation.** Draw the informed samples directly instead of by rejection, and
keep shortcutting on. Search for cheaper parents only after the first path, or not at
all: on the Panda the planner is slightly better without it, on the 2-D moonwalker maps
it makes no clear difference. If the cost is not the plain path length, the tree has to
store the true cost.

## Done

- Fixed the swapped cylinder dimensions in the Panda collision check, with two
  tests. Requests with a collision-free start and goal go from 200 to 699 of 700.
- Wrote AORRTC from scratch ([code](../src/planbench/viz/aorrtc_ablation/aorrtc.py))
  and checked every function
  ([Notebook 04](../notebooks/04_aorrtc_understanding.ipynb)). On the 2-D test problem its median final cost is
  8.098, against 8.085 for the `planbench` planner (10 seeds, same work budget).
- Compared the full `planbench` planner with versions where one ingredient is changed
  ([Notebook 05](../notebooks/05_panda_ablation.ipynb)).
- Fixed `simplify_path`: when the budget ended during vertex reduction, it returned a
  path without its end, which looks too cheap. Added a test.
- Repeated Dmitry's comparison of six planners on his three moonwalker maps with
  20 seeds, and tested the configuration from the Panda there
  ([Notebook 06](../notebooks/06_moonwalker_comparison.ipynb)).
- Found and fixed a repeated step in CONNECT: it could add the same state again and
  again until the time ran out. CONNECT now stops when a step repeats, and a run with a
  time limit no longer ends early after 1000 useless samples (two tests). Ran all studies
  of the paper again with the fix ([`scripts/rerun_connect_fix.py`](../scripts/rerun_connect_fix.py),
  results in [`results/frozen/connect_fix/`](../results/frozen/connect_fix/)).
- Wrote the [final paper](../report/final/Reproducing_and_Extending_AORRTC_Costs__Ingredients__Bounds__and_Path_Seeding.pdf) with the team.

The tables below are from before the CONNECT fix. The final numbers are in Tables II and
IV of the paper. The conclusions of the ablation did not change; on the moonwalker maps,
AORRTC-r is now much better (see below).

## Evidence: Panda

Requests 2 to 6 of `box`, `bookshelf_small` and `table_pick` (15 problems),
10 seeds, 10 s per run, 150 runs per variant. The full planner uses direct
sampling, alpha = 1, the cheaper-parent search and shortcutting.

| Variant | Problems better / worse than full | Typical change of the median cost | Runs with a path | Median time of the first path | Median cost above the best known |
|---|---:|---:|---:|---:|---:|
| full | | | 149 | 2.06 s | 1.55% |
| rejection sampling | 1 / 14 | +7.6% | 149 | 1.83 s | 10.23% |
| alpha = 0.25 | 8 / 4 | 0.0% | 150 | 1.93 s | 1.37% |
| alpha = 4 | 9 / 5 | −0.1% | 150 | 2.05 s | 1.46% |
| no cheaper parent | 12 / 3 | −0.4% | 149 | 2.03 s | 1.22% |
| no shortcutting | 1 / 14 | +0.9% | 150 | 0.46 s | 2.22% |
| cheaper parent as in the official code | 7 / 7 | 0.0% | 150 | 1.83 s | 1.72% |

Better / worse compares the median final cost of each problem. A run without a
path counts as infinite cost. Before the first path all variants run the same search,
so the first-path times between 1.8 and 2.1 s differ only by chance. Without
shortcutting the first path is reported earlier, because it is not shortened first.

- **Direct sampling** improves the path quality on 14 of 15 problems. Part of the gap
  comes from the rejection sampler of the shared planner, which checks collisions before
  the cost bound. An earlier run with the planner from scratch, which tests the bound
  first, gave 1 / 12 and +2.4%.
- **The cheaper-parent search** does not pay off. The shared planner already waits for
  the first path, as the official OMPL and VAMP code does. Leaving the search out of
  `connect` as well changes nothing clearly; leaving it out completely is slightly
  better (sign test p = 0.04, weak evidence). In the earlier run the search was also used
  before the first path, and 139 instead of 149 runs found a path.
- **Alpha** (0.25, 1, 4) makes no clear difference.
- **Shortcutting** matters most on the hard problems: without it the median path costs
  more than twice as much on `box/5`, `bookshelf_small/5` and `bookshelf_small/6`.

[Summary](../results/frozen/panda_ablation/summary.csv) ·
[All runs](../results/frozen/panda_ablation/runs.csv) ·
[Figure](../results/frozen/panda_ablation/ablation.png)

## Evidence: moonwalker maps

20 seeds, 10 s per run, all 600 paths valid. Median length on the surface, and how far
it is above the cheapest path of all runs:

| Planner | mountain | serpentine | labyrinth |
|---|---:|---:|---:|
| AORRTC, direct sampling, no cheaper parent (configuration from the Panda) | 13.646 (0.1%) | 14.440 (0.6%) | 14.553 (1.3%) |
| AORRTC, direct sampling and cheaper parent | 13.645 (0.1%) | 14.447 (0.7%) | 14.477 (0.8%) |
| AORRTC, rejection sampling, no cheaper parent | 13.648 (0.2%) | 14.458 (0.7%) | 14.534 (1.2%) |
| AORRTC* (rejection sampling and cheaper parent) | 13.652 (0.2%) | 14.422 (0.5%) | 14.546 (1.2%) |
| AORRTC-rs | 13.673 (0.3%) | 14.678 (2.3%) | 14.867 (3.5%) |
| AORRTC-r | 14.386 (5.6%) | 15.930 (11.0%) | 16.755 (16.6%) |
| RRT-Connect | 14.406 (5.7%) | 16.448 (14.6%) | 17.250 (20.1%) |
| AORRTC-i (OMPL) | 14.494 (6.4%) | 16.263 (13.3%) | 17.299 (20.4%) |
| RRT-Connect-i (OMPL) | 14.958 (9.8%) | 17.689 (23.2%) | 18.811 (30.9%) |

- Storing the surface length in the tree (AORRTC*, AORRTC-rs) makes the difference.
  AORRTC-r follows Algorithm 1 line by line, stores the flat distance, and stops
  improving within the first second. This was caused by the repeated step in CONNECT:
  with the fix, AORRTC-r ends 0.4%, 0.7% and 2.0% above the best known cost.
- AORRTC* gets within 2% of the best known cost after 0.33, 1.7 and 3.5 s. AORRTC-rs
  needs 1.15 s on the mountain and does not get there in 10 s on the other two maps,
  because it computes 2 to 5 times as many surface lengths.
- The configuration from the Panda is level with AORRTC* (cheaper on 31 of 60 seeds).
  Neither the sampler nor the cheaper-parent search makes a clear difference to the
  final cost in 2-D. With the search, the planner gets close to the best known cost a
  little sooner.

[All runs](../results/frozen/moonwalker_comparison/runs.csv) ·
[Figure](../results/frozen/moonwalker_comparison/convergence.png) ·
[Paths](../results/frozen/moonwalker_comparison/paths.png)

## Materials

- [Overview of the code and the animations](../docs/aorrtc_study.md)

## Risks

- Panda results from before the cylinder fix need a rerun on every scene except
  `cage`, the only scene without cylinders.
- The Panda study has its own runner and stored results (`results/frozen/panda_ablation/cache/`) and does not use
  `RunStore`. Every final path was checked with `validate_path`.
- The budget is wall-clock time, with eight runs in parallel on one computer. In
  pure Python, collision checks are much slower than in the authors' C++ code, so
  steps that need many of them look worse here.
- `cage` is not covered, and self-collision of the Panda is not checked.

## Next

In the rejection sampler of the `planbench` planner, test the cost bound before the
collision check, and repeat the comparison with direct sampling.
