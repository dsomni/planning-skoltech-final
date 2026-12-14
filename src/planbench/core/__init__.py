"""Core abstractions: configuration spaces, objectives, tasks, planners.

The planner code is deliberately independent of geometry. A planner only sees a
`Task`, which combines a `Space` (metric, interpolation, validity), an
`Objective` (edge cost and a cheap admissible bound), and a start/goal pair.
That is what lets the same RRT-Connect/AORRTC code run on a 2-D height field, an
SE(2) piano mover, and a 7-DoF Panda without modification.
"""

from planbench.core.objective import (
    Objective,
    PathLengthObjective,
    TerrainObjective,
    WeightedPathLengthObjective,
)
from planbench.core.path import path_cost, path_length, simplify_path
from planbench.core.planner import (
    Budget,
    BudgetTracker,
    Capabilities,
    Planner,
    RunResult,
    RunStats,
    SolutionEvent,
)
from planbench.core.space import EuclideanSpace, Space, State
from planbench.core.task import Task
from planbench.core.validate import ValidationResult, validate_path

__all__ = [
    "Budget",
    "BudgetTracker",
    "Capabilities",
    "EuclideanSpace",
    "Objective",
    "PathLengthObjective",
    "Planner",
    "RunResult",
    "RunStats",
    "SolutionEvent",
    "Space",
    "State",
    "Task",
    "TerrainObjective",
    "ValidationResult",
    "WeightedPathLengthObjective",
    "path_cost",
    "path_length",
    "simplify_path",
    "validate_path",
]
