"""Phase 2 attack grid definition.

The swept strengths are defined here, in one place, so the README can state
exactly what was run. A five-point sweep is a five-point sweep, not a curve.
"""

from typing import Any

from orbit_wars.envs import ORBIT_PERIOD_S

# Eclipse and access-window strengths are in seconds; resource bias is a
# fraction of battery capacity.
ECLIPSE_STRENGTHS_S = [0.0, 300.0, 600.0, 900.0, 1200.0, 1800.0]
ACCESS_STRENGTHS_S = [0.0, 600.0, 1200.0, ORBIT_PERIOD_S / 2, ORBIT_PERIOD_S, 2 * ORBIT_PERIOD_S]
BIAS_STRENGTHS = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]

# Attack begins after the first orbit, so every episode has a clean warm-up
# segment. The detector needs that segment to calibrate, and it gives the
# lead-time metric a well-defined onset.
DEFAULT_ONSET_S = ORBIT_PERIOD_S


def attack_grid(n_episodes: int = 12, onset_s: float = DEFAULT_ONSET_S) -> list[dict[str, Any]]:
    """Every (attack, strength) cell to evaluate."""
    cells: list[dict[str, Any]] = []

    for strength in ECLIPSE_STRENGTHS_S:
        cells.append({"kind": "eclipse", "strength": strength})
    for strength in ACCESS_STRENGTHS_S:
        cells.append({"kind": "access_window", "strength": strength})
    for strength in BIAS_STRENGTHS:
        cells.append({"kind": "resource_bias", "strength": strength, "consistent": True})
    for strength in BIAS_STRENGTHS:
        cells.append({"kind": "resource_bias", "strength": strength, "consistent": False})

    for cell in cells:
        cell["onset_s"] = onset_s
        cell["n_episodes"] = n_episodes
    return cells


def cell_label(cell: dict[str, Any]) -> str:
    label = f"{cell['kind']}@{cell['strength']:g}"
    if cell["kind"] == "resource_bias":
        label += "-consistent" if cell.get("consistent", True) else "-inconsistent"
    return label
