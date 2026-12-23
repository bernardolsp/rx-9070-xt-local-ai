"""deep-eng-v1 task registry: Tier 1 (bug hunts) + optional Tier 2 / Tier 3 modules."""
from __future__ import annotations

import importlib
import importlib.util

from .models import (
    CheckResult,
    TaskGrade,
    TaskSpec,
    make_grade,
    parse_omp_stream,
    prepare_git_workspace,
    git_change_summary,
    run_py_hidden_raw,
    run_go_hidden_raw,
)
from .tier1 import TASKS as TIER1_TASKS

ALL_TASKS: list[TaskSpec] = list(TIER1_TASKS)

for _mod_name in ("deep_eng.tier2", "deep_eng.tier3"):
    if importlib.util.find_spec(_mod_name) is not None:
        _mod = importlib.import_module(_mod_name)
        ALL_TASKS.extend(getattr(_mod, "TASKS", []))

__all__ = [
    "ALL_TASKS",
    "TaskSpec",
    "TaskGrade",
    "CheckResult",
    "make_grade",
    "parse_omp_stream",
    "prepare_git_workspace",
    "git_change_summary",
    "run_py_hidden_raw",
    "run_go_hidden_raw",
]
