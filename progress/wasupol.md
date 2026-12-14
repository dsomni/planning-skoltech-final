# Wasupol · Which ingredients of AORRTC matter?

**Recommendation.** Draw the informed samples directly instead of by rejection,
and do not search for cheaper parents before the first path is found. If the cost is
not the plain path length, the tree has to store the true cost.

## Done

- Fixed the swapped cylinder dimensions in the Panda collision check, with two
  tests. Requests with a collision-free start and goal go from 200 to 699 of 700.
- Wrote AORRTC from scratch ([code](../experiments/aorrtc_ablation/aorrtc.py))
  and checked every function
  ([Notebook 1](../experiments/aorrtc_ablation/1_understanding_aorrtc.ipynb)). On the 2-D test problem its median final cost is
  8.098, against 8.085 for the `planbench` planner (10 seeds, same work budget).
- Compared the full planner with versions where one ingredient is changed
  ([Notebook 2](../experiments/aorrtc_ablation/2_ablation.ipynb)).
- Fixed `simplify_path`: when the budget ended during vertex reduction, it returned a
  path without its end, which looks too cheap. Added a test.
- Repeated Dmitry's comparison of six planners on his three moonwalker maps with
  20 seeds ([Notebook 3](../experiments/aorrtc_ablation/3_moonwalker.ipynb)).

## Evidence: Panda

Requests 2 to 6 of `box`, `bookshelf_small` and `table_pick` (15 problems),
10 seeds, 10 s per run, 150 runs per variant. The full planner uses direct
sampling, alpha = 1, the cheaper-parent search and shortcutting.

| Variant | Problems better / worse than full | Runs with a path | Median time of the first path | Median cost above the best known |
|---|---:|---:|---:|---:|
| full | | 139 | 2.13 s | 1.94% |
| rejection sampling | 1 / 12 | 139 | 2.17 s | 5.25% |
| alpha = 0.25 | 4 / 9 | 140 | 2.16 s | 1.96% |
| alpha = 4 | 6 / 7 | 139 | 2.16 s | 1.72% |
| no cheaper parent | 13 / 2 | 149 | 1.44 s | 1.03% |
| no shortcutting | 7 / 7 | 140 | 0.93 s | 1.92% |
| cheaper parent as in the official code | 8 / 7 | 149 | 1.31 s | 1.58% |

Better / worse compares the median final cost of each problem. A run without a
path counts as infinite cost.

- **Direct sampling** improves the path quality most.
- **The cheaper-parent search**, used as in Algorithm 1, delays the first path
  and does not lower the final cost. The official OMPL and VAMP code uses it only
  after the first path and not inside `connect`; placed like that, it does no harm.
  The two changes were not tested separately.
- **Alpha** (0.25, 1, 4) makes no clear difference.
- **Shortcutting** is a trade: without it the first path comes earlier but costs
  more. After 10 s the two are about equal.

[Summary](../results/frozen/ablation/summary.csv) ·
[All runs](../results/frozen/ablation/runs.csv) ·
[Figure](../results/frozen/ablation/ablation.png)

## Evidence: moonwalker maps

20 seeds, 10 s per run, all 360 paths valid. Median length on the surface, and how far
it is above the cheapest path of all runs:

| Planner | mountain | serpentine | labyrinth |
|---|---:|---:|---:|
| AORRTC* | 13.641 (0.1%) | 14.412 (0.4%) | 14.510 (0.6%) |
| AORRTC-rs | 13.657 (0.2%) | 14.524 (1.2%) | 14.677 (1.7%) |
| AORRTC-r | 14.386 (5.6%) | 15.930 (11.0%) | 16.755 (16.1%) |
| RRT-Connect | 14.406 (5.7%) | 16.448 (14.6%) | 17.250 (19.5%) |
| AORRTC-i (OMPL) | 14.494 (6.4%) | 16.025 (11.6%) | 17.319 (20.0%) |
| RRT-Connect-i (OMPL) | 15.001 (10.1%) | 18.059 (25.8%) | 18.472 (28.0%) |

- Storing the surface length in the tree (AORRTC*, AORRTC-rs) makes the difference.
  AORRTC-r follows Algorithm 1 line by line, stores the flat distance, and stops
  improving after 0.2 s.
- AORRTC* gets within 2% of the best known cost 3 to 6 times faster than AORRTC-rs,
  because it computes fewer surface lengths.

[All runs](../results/frozen/moonwalker_comparison/runs.csv) ·
[Figure](../results/frozen/moonwalker_comparison/convergence.png) ·
[Paths](../results/frozen/moonwalker_comparison/paths.png)

## Materials

- [Overview of the code and the animations](../experiments/aorrtc_ablation/README.md)

## Risks

- Panda results from before the cylinder fix need a rerun on every scene except
  `cage`, the only scene without cylinders. This includes notebook 04.
- The Panda study has its own runner and stored results (`cache/`) and does not use
  `RunStore`. Every final path was checked with `validate_path`.
- The budget is wall-clock time, with eight runs in parallel on one laptop. In
  pure Python, collision checks are much slower than in the authors' C++ code, so
  steps that need many of them look worse here.
- `cage` is not covered, and self-collision of the Panda is not checked.

## Next

Add the surface length to `aorrtc.py` and test on the moonwalker maps whether the
choices from the Panda also hold there.

Put direct sampling into the `planbench` planner, which still uses rejection
sampling, and repeat the comparison there.
