"""Non-learned reference policies.

The heuristic operator is used for two things: timing a survivable episode in
the Phase 0 gate, and as a baseline the trained agent has to beat. It reads the
observation by name through the index map, so it stays correct if the
observation spec changes.
"""

from typing import Any

import numpy as np

# Action layout from the action_spec in envs.py: Charge, Desat, Downlink, then
# N_AHEAD_IMAGE image actions.
ACTION_CHARGE = 0
ACTION_DESAT = 1
ACTION_DOWNLINK = 2
ACTION_IMAGE_FIRST = 3

BATTERY_FLOOR = 0.4
WHEEL_CEILING = 0.7
STORAGE_CEILING = 0.6


class HeuristicOperator:
    """Rule-based operator: keep the satellite alive, then image.

    Priority order is charge, desaturate, downlink, image. It is deliberately
    simple; its purpose is to be a survivable reference, not a strong scheduler.
    """

    def __init__(self, index_map: dict[str, Any]):
        self.index = index_map["index"]
        self.wheel_indices = [
            i for name, i in self.index.items() if name.startswith("sat_props.wheel_speeds_fraction")
        ]
        self.battery_index = self.index["sat_props.battery_charge_fraction"]
        self.storage_index = self.index["sat_props.storage_level_fraction"]
        self.gs_open_index = self.index.get("gs_window.gs_window_0.opportunity_open_normd")

    def __call__(self, observation: np.ndarray) -> int:
        observation = np.asarray(observation, dtype=float)
        battery = observation[self.battery_index]
        storage = observation[self.storage_index]
        wheels = max(abs(observation[i]) for i in self.wheel_indices) if self.wheel_indices else 0.0

        if battery < BATTERY_FLOOR:
            return ACTION_CHARGE
        if wheels > WHEEL_CEILING:
            return ACTION_DESAT
        if storage > STORAGE_CEILING and self._ground_station_in_view(observation):
            return ACTION_DOWNLINK
        return ACTION_IMAGE_FIRST

    def _ground_station_in_view(self, observation: np.ndarray) -> bool:
        """The window is open when time-until-open has reached zero or gone negative."""
        if self.gs_open_index is None:
            return False
        return bool(observation[self.gs_open_index] <= 0.0)
