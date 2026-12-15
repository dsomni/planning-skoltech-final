# Reference implementations: provenance

This project does **not** vendor the C++ reference code. We use the official
Python bindings for OMPL as an oracle and VAMP's published MotionBenchMaker
data for the 7-DoF Panda tasks. This file records exactly which upstream
artefacts the code depends on, so results can be traced back to a revision.

## OMPL

| Item          | Value                                                                                             |
| ------------- | ------------------------------------------------------------------------------------------------- |
| Package       | `ompl==2.0.3` (PyPI, nanobind Python bindings)                                                    |
| Source        | <https://github.com/ompl/ompl>                                                                    |
| Planners used | `RRTConnect`, `RRTstar`, `AORRTC`                                                                 |
| Relevant C++  | `src/ompl/geometric/planners/rrt/src/AORRTC.cpp`, `.../AOXRRTConnect.cpp`                         |
| Usage         | Optional oracle only (`planners/ompl_adapter.py`, `tests/test_ompl.py`, notebook 01 parity table) |
| License       | BSD-3-Clause; see the OMPL repository                                                             |

OMPL's AORRTC hardcodes `path->length()` and uses `PathSimplifier`, so the
oracle is valid only for path-length tasks. It is never mixed into the Python
timing plots.

## VAMP

| Item          | Value                                                                                                                                               |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| Repository    | <https://github.com/KavrakiLab/vamp>                                                                                                                |
| Pinned commit | `7a5052da0565ac17825af217ea82978ad46b28f6`                                                                                                          |
| Files used    | `resources/panda/problems.tar.bz2`, `resources/panda/panda_spherized.urdf`                                                                          |
| SHA-256       | archive `4e1509e99c53da769ee6a338cf1173ecf601e4ec16f24081d3894ef358243b69`; URDF `d7d891b892e805d399d506a5c3f3cfc698ac75e48ec55449bde025dc7403291c` |
| Usage         | MotionBenchMaker Panda task backend (`envs/mbm/`)                                                                                                   |
| License       | See the VAMP repository                                                                                                                             |

VAMP itself (C++/SIMD) is **not** built or imported. The spherized URDF's sphere
collision geometry lets the 7-DoF task run with pure Python analytic
sphere-vs-primitive tests, which keeps the project installable with `uv` on
Python 3.13.

## MotionBenchMaker

| Item       | Value                                                                                                                  |
| ---------- | ---------------------------------------------------------------------------------------------------------------------- |
| Repository | <https://github.com/KavrakiLab/motion_bench_maker>                                                                     |
| Paper      | C. Chamzas et al., "MotionBenchMaker: A Tool to Generate and Benchmark Motion Planning Datasets", IEEE RA-L 7(2), 2022 |
| Usage      | Source of the seven Panda scene/query sets                                                                            |

## Reproducing the data checkout

```bash
uv run python scripts/fetch_mbm.py --force
```

The script downloads only the two files above, verifies the checksums, and
writes `data/mbm/PROVENANCE.md`. No C++ source is written into this directory.

## Inspecting the C++ references

For reading or attribution, clone the upstream repositories separately (they
are not submodules and do not affect the build):

```bash
git clone https://github.com/ompl/ompl
git clone https://github.com/KavrakiLab/vamp
```

If a future phase needs a modified C++ planner, add it under this directory
with a `PROVENANCE.md` entry (URL, commit, license, files changed) rather than
copying an unversioned tree.
