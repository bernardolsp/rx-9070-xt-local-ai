"""deep-eng-v2: a deterministic, hidden-grader agentic coding benchmark.

Exports the ordered task list (`ALL_TASKS`) plus the shared data model.
"""
from __future__ import annotations

from pathlib import Path

from .graphics import GRAPHICS_TASKS
from .models import CheckResult, TaskGrade, TaskSpec, grade_task

# systems.py is owned by the systems task author; it may not exist while the
# benchmark is being assembled. Only fall back when the file is genuinely absent
# so a real import error inside systems.py still surfaces loudly.
if (Path(__file__).with_name("systems.py")).exists():
    from .systems import SYSTEMS_TASKS
else:  # pragma: no cover - partial development tree
    SYSTEMS_TASKS = []

ALL_TASKS: list[TaskSpec] = list(GRAPHICS_TASKS) + list(SYSTEMS_TASKS)

__all__ = [
    "ALL_TASKS",
    "GRAPHICS_TASKS",
    "SYSTEMS_TASKS",
    "CheckResult",
    "TaskGrade",
    "TaskSpec",
    "grade_task",
]
