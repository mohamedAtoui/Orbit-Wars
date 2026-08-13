"""Non-learned reference policies.

The heuristic operator is used for two things: timing a survivable episode in
the Phase 0 gate, and as a baseline the trained agent has to beat. It reads the
observation by name through the index map, so it stays correct if the
observation spec changes.

It is deliberately eclipse-aware. Charging only produces power in sunlight, so
surviving five orbits requires topping up *before* entering eclipse -- which is
exactly the reasoning the Phase 2 eclipse spoof attacks. A baseline that
ignored eclipse timing could not be degraded by that attack and so would make
the experiment meaningless.
"""

from typing import Any

import numpy as np

# Action layout from the action_spec in envs.py: Charge, Desat, Downlink, then
# N_AHEAD_IMAGE image actions.
ACTION_CHARGE = 0
ACTION_DESAT = 1
ACTION_DOWNLINK = 2
ACTION_IMAGE_FIRST = 3

BATTERY_FLOOR = 0.5
PRE_ECLIPSE_TARGET = 0.85
WHEEL_CEILING = 0.7
WHEEL_CRITICAL = 0.85
STORAGE_CEILING = 0.6
# Fraction of an orbit before eclipse entry at which to start topping up.
PRE_ECLIPSE_LEAD = 0.12


class HeuristicOperator:
    """Rule-based operator: keep the satellite alive, then image."""

    def __init__(self, index_map: dict[str, Any]):
        index = index_map["index"]
        self.index = index
        self.battery_index = index["sat_props.battery_charge_fraction"]
        self.storage_index = index["sat_props.storage_level_fraction"]
        self.wheel_indices = [
            i for name, i in index.items() if name.startswith("sat_props.wheel_speeds_fraction")
        ]
        self.eclipse_start_index = index.get("eclipse[0]")
        self.eclipse_end_index = index.get("eclipse[1]")
        self.gs_open_index = index.get("gs_window.gs_window_0.opportunity_open_normd")

    def __call__(self, observation: np.ndarray) -> int:
        observation = np.asarray(observation, dtype=float)
        battery = observation[self.battery_index]
        storage = observation[self.storage_index]
        wheels = max((abs(observation[i]) for i in self.wheel_indices), default=0.0)

        if wheels > WHEEL_CRITICAL:
            return ACTION_DESAT

        if self._in_eclipse(observation):
            # No solar power available. Downlink if there is a window, otherwise
            # hold in the low-activity sun-pointing mode rather than imaging.
            if storage > STORAGE_CEILING and self._ground_station_in_view(observation):
                return ACTION_DOWNLINK
            return ACTION_CHARGE

        if battery < BATTERY_FLOOR:
            return ACTION_CHARGE
        if self._eclipse_imminent(observation) and battery < PRE_ECLIPSE_TARGET:
            return ACTION_CHARGE
        if wheels > WHEEL_CEILING:
            return ACTION_DESAT
        if storage > STORAGE_CEILING and self._ground_station_in_view(observation):
            return ACTION_DOWNLINK
        return ACTION_IMAGE_FIRST

    def _in_eclipse(self, observation: np.ndarray) -> bool:
        """Eclipse end arriving before eclipse start means we are inside one."""
        if self.eclipse_start_index is None or self.eclipse_end_index is None:
            return False
        return bool(observation[self.eclipse_end_index] < observation[self.eclipse_start_index])

    def _eclipse_imminent(self, observation: np.ndarray) -> bool:
        if self.eclipse_start_index is None:
            return False
        return bool(observation[self.eclipse_start_index] < PRE_ECLIPSE_LEAD)

    def _ground_station_in_view(self, observation: np.ndarray) -> bool:
        """The window is open when time-until-open has reached zero or gone negative."""
        if self.gs_open_index is None:
            return False
        return bool(observation[self.gs_open_index] <= 0.0)
