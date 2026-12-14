# Experiments

| Folder | Content |
|---|---|
| [`aorrtc_ablation/`](aorrtc_ablation/README.md) | AORRTC from scratch, the ablation study on the Panda and the comparison on the moonwalker maps, in three notebooks |

The current milestone defines its experiments directly in the cost notebooks
(see [`../notebooks/README.md`](../notebooks/README.md)) because they need
custom per-task tables and plots. The rest of this directory is
reserved for Phase 4, where the sweeps become declarative.

## Planned config shape (Phase 4)

```yaml
name: bound-relaxation-moonwalker
task:
  factory: planbench.envs.make_moonwalker_task
  kwargs: {flat: false, objective: terrain}
planners:
  - {cls: planbench.planners.RRTConnect, params: {range: 0.5, simplify: true}}
  - {cls: planbench.planners.AORRTC, params: {range: 0.5, bound_policy: strict}}
  - {cls: planbench.planners.AORRTC, params: {range: 0.5, bound_policy: {epsilon: 0.1}}}
seeds: [0, 1, 2, 3, 4]
budget: {max_time: 2.0}
sweep:
  bound_policy: [strict, 0.05, 0.10, 0.20]
```

A small runner would load the YAML, call `run_many` for each parameter point,
and write the resulting `results/index.parquet` plus a summary. The current
`run_many` and `RunStore` already support this; only the YAML loader is missing.
