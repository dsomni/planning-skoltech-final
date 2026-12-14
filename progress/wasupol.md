# Wasupol · Which ingredients of AORRTC matter on the Panda?

**Recommendation.** Draw the informed samples directly instead of by rejection,
and do not search for cheaper parents before the first path is found.

## Done

- Fixed the swapped cylinder dimensions in the Panda collision check, with two
  tests. Requests with a collision-free start and goal go from 200 to 699 of 700.
- Wrote AORRTC from scratch ([code](../experiments/aorrtc_ablation/aorrtc.py))
  and checked every function. On the 2-D test problem its median final cost is
  8.098, against 8.085 for the `planbench` planner (10 seeds, same work budget).
- Compared the full planner with versions where one ingredient is changed
  ([notebook](../experiments/aorrtc_ablation/main.ipynb), Part 6).

## Evidence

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

## Materials

- [Overview of the code and the animations](../experiments/aorrtc_ablation/README.md)

## Risks

- Panda results from before the cylinder fix need a rerun on every scene except
  `cage`, the only scene without cylinders. This includes notebook 04.
- The study has its own runner and stored results (`cache/`) and does not use
  `RunStore`. Every final path was checked with `validate_path`.
- The budget is wall-clock time, with eight runs in parallel on one laptop. In
  pure Python, collision checks are much slower than in the authors' C++ code, so
  steps that need many of them look worse here.
- `cage` is not covered, and self-collision of the Panda is not checked.

## Next

Put direct sampling into the `planbench` planner, which still uses rejection
sampling, and repeat the comparison there.
