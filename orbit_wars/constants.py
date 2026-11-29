"""Mission timing shared by simulator and offline experiment tools."""

# One low-Earth orbit is ~95 minutes. Episodes run five orbits so the agent has
# to survive several eclipse cycles rather than coasting on its initial charge.
ORBIT_PERIOD_S = 5700.0
N_ORBITS = 5
EPISODE_SECONDS = ORBIT_PERIOD_S * N_ORBITS
