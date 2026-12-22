"""Scenario registry for DevBench."""
from __future__ import annotations

from scenarios.base import Scenario
from scenarios.design_studio.scenario import DesignStudioScenario
from scenarios.incident_warroom.scenario import IncidentWarroomScenario

SCENARIOS: dict[str, type[Scenario]] = {
    IncidentWarroomScenario.id: IncidentWarroomScenario,
    DesignStudioScenario.id: DesignStudioScenario,
}


def get_scenario(scenario_id: str) -> Scenario:
    cls = SCENARIOS.get(scenario_id)
    if not cls:
        avail = ", ".join(sorted(SCENARIOS))
        raise ValueError(f"Unknown scenario {scenario_id!r}. Available: {avail}")
    return cls()
