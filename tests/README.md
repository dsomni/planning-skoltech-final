# Tests

Run everything (optional extras included):

```bash
uv run pytest
```

Fast core tests only:

```bash
uv run pytest -m "not slow and not ompl and not mbm"
```

## Markers

| Marker | Meaning |
|---|---|
| `slow` | Long-running or timing-sensitive checks |
| `ompl` | Requires the optional `ompl` package |
| `mbm` | Requires `scripts/fetch_mbm.py` data |

## Files

| File | Checks |
|---|---|
| `test_envs.py` | Flat terrain cost, admissible terrain bound, quadrature convergence, circle obstacle, rotated/multi-hill gradients, map JSON round trips, SE(2) wrapping and rotation-weight bounds, cylinder dimensions |
| `test_planners.py` | RRT-Connect near-straight path, obstacle avoidance, AORRTC monotone improvements, terrain vs planar control, shortcut endpoint preservation, vanilla/patched and named-variant cost counters, event snapshots, SE(2) planning |
| `test_store.py` | Content-addressed round trip, cache hit, step-function metrics, summary columns |
| `test_mbm.py` | Panda URDF/FK/Jacobian, all seven scene queries, default path-length behaviour, weighted-joint and end-effector objectives, 7-DoF planning and validation |
| `test_experiment.py` | Generic runner labels/columns, report-helper output files, automatic slugs |
| `test_viz.py` | Moonwalker heatmap path overlay, filled-obstacle 3-D path rendering, and task-owned renderers |
| `test_ompl.py` | Distributional parity with OMPL RRT-Connect and AORRTC on a flat+obstacle task; final-only `AORRTC-i`/`RRT-Connect-i` recording |

Every planner result in the notebooks is also revalidated by
`planbench.core.validate.validate_path`, independently of the planner that
produced it.
