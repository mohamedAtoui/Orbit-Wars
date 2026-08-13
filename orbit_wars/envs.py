"""Mission definition for the Orbit Wars satellite operator.

The observation and action specs here are the attack surface for Phase 2, so
every field is named and the flat-vector layout is recoverable via
:func:`observation_index_map`. Attacks are written against names, never against
hardcoded vector indices.

Property names were taken from live introspection of
``bsk_rl.sim.dyn.ground_imaging.ImagingDynModel`` rather than from the docs.
"""

import random
from typing import Any, ClassVar

import numpy as np
from bsk_rl import act, data, obs, sats, scene
from bsk_rl.sim import dyn, fsw
from bsk_rl.utils.orbital import random_orbit

# One low-Earth orbit is ~95 minutes. Episodes run five orbits so the agent has
# to survive several eclipse cycles rather than coasting on its initial charge.
ORBIT_PERIOD_S = 5700.0
N_ORBITS = 5
EPISODE_SECONDS = ORBIT_PERIOD_S * N_ORBITS

N_AHEAD_IMAGE = 8
N_AHEAD_OBSERVE = 8
N_AHEAD_GROUND_STATION = 2

# Enough targets that imaging opportunities stay dense across five orbits,
# without paying the scenario-generation cost of 1000. Reset cost measured at
# 0.83s (1000 targets) vs 0.31s (200), and reset dominates wall-clock while
# episodes are short early in training.
N_TARGETS = 300

ORBIT_ALTITUDE_KM = 500.0
ORBIT_INCLINATION_DEG = 45.0


def pinned_orbit():
    """Fixed orbit geometry with only the phase randomized.

    ``random_orbit`` defaults randomize inclination and RAAN, which produces a
    high-beta, eclipse-free orbit on roughly 20% of episodes. That would make
    the eclipse spoof a silent no-op on those episodes. Pinning the geometry
    also holds eclipse structure constant across episodes, so attack effects
    are not confounded by orbit-to-orbit variation; only the starting phase
    varies.
    """
    return random_orbit(
        i=ORBIT_INCLINATION_DEG,
        alt=ORBIT_ALTITUDE_KM,
        Omega=0.0,
        omega=0.0,
        f=float(np.random.uniform(0.0, 360.0)),
    )

CHARGE_DURATION_S = 600.0
DESAT_DURATION_S = 300.0
DOWNLINK_DURATION_S = 300.0


class OrbitWarsSatellite(sats.ImagingSatellite):
    """Imaging satellite with power, data-storage and downlink dynamics.

    ``FullFeaturedDynModel`` is used rather than the ``ImagingDynModel`` default
    because the mission needs ground-station access for downlink.
    """

    dyn_type = dyn.FullFeaturedDynModel
    fsw_type = fsw.SteeringImagerFSWModel

    observation_spec: ClassVar[list[obs.Observation]] = [
        obs.SatProperties(
            dict(prop="battery_charge_fraction"),
            dict(prop="storage_level_fraction"),
            dict(prop="wheel_speeds_fraction"),
        ),
        obs.Eclipse(norm=ORBIT_PERIOD_S),
        obs.OpportunityProperties(
            dict(prop="priority"),
            dict(prop="opportunity_open", norm=ORBIT_PERIOD_S),
            dict(prop="opportunity_close", norm=ORBIT_PERIOD_S),
            n_ahead_observe=N_AHEAD_OBSERVE,
            type="target",
            name="target_window",
        ),
        obs.OpportunityProperties(
            dict(prop="opportunity_open", norm=ORBIT_PERIOD_S),
            dict(prop="opportunity_close", norm=ORBIT_PERIOD_S),
            n_ahead_observe=N_AHEAD_GROUND_STATION,
            type="ground_station",
            name="gs_window",
        ),
        obs.Time(),
    ]

    action_spec: ClassVar[list[act.Action]] = [
        act.Charge(duration=CHARGE_DURATION_S),
        act.Desat(duration=DESAT_DURATION_S),
        act.Downlink(duration=DOWNLINK_DURATION_S),
        act.Image(n_ahead_image=N_AHEAD_IMAGE),
    ]


# Two BSK-RL class defaults this mission depends on, recorded because
# overriding them without checking is how it was mis-tuned once already:
#
#   rwBasePower          0.4 W    -- a 20 W override burned 40% of the battery
#                                    per orbit and killed the satellite outright
#   dataStorageCapacity  160 Mb   -- against an 8 Mb/s instrument, this is what
#                                    makes downlink necessary at all; a 40 Gb
#                                    override meant storage never filled and the
#                                    access-window spoof had nothing to attack
#
# Battery capacity, by contrast, is a deliberate design choice rather than a
# default. At the BSK-RL default of 80 W-hr the operator finishes a clean
# five-orbit mission having never dropped below 48% charge, and no observation
# spoof on power can cause failure -- the eclipse spoof actually *raised*
# reward, because the satellite imaged more and never ran out, which makes the
# experiment vacuous. Measured (heuristic operator, 8 episodes, onset 1 orbit):
#
#   capacity   clean    eclipse@1200s   bias@0.3   clean min battery
#     80 W-hr   1.00        1.00          1.00           0.48
#     60 W-hr   1.00        1.00          1.00           0.45
#     45 W-hr   1.00        1.00          1.00           0.39
#     35 W-hr   1.00        0.62          0.88           0.23
#
# 35 W-hr is the largest capacity tested at which an observation spoof can still
# end the mission while clean operation survives every episode. Capacities below
# 35 W-hr were not tested.
BATTERY_CAPACITY_J = 35.0 * 3600.0


def default_sat_args(**overrides: Any) -> dict[str, Any]:
    """Sim parameters for the mission.

    Deliberately minimal. Every override below is justified; everything else
    stays at the BSK-RL default, which is verified rather than assumed.
    """
    args: dict[str, Any] = dict(
        # Guarantees an eclipse every episode (see pinned_orbit).
        oe=pinned_orbit,
        batteryStorageCapacity=BATTERY_CAPACITY_J,
        # Randomized starting charge gives episode diversity without letting the
        # satellite coast through eclipse on its initial charge -- the eclipse
        # spoof has to be able to disrupt deliberate charging behaviour.
        storedCharge_Init=lambda: float(np.random.uniform(0.45, 0.80)) * BATTERY_CAPACITY_J,
        # Wheels saturate under repeated imaging slews so desaturation stays a
        # real constraint; the 1500 RPM first guess killed the satellite inside
        # one orbit, and 6000 RPM is a realistic wheel limit.
        maxWheelSpeed=6000.0,
    )
    args.update(overrides)
    return args


def make_env(
    seed: int | None = None,
    n_targets: int = N_TARGETS,
    time_limit: float = EPISODE_SECONDS,
    obs_type: type = np.ndarray,
    sat_args: dict[str, Any] | None = None,
    **kwargs: Any,
):
    """Construct the single-satellite tasking environment.

    Args:
        seed: Seed passed to ``env.reset``; also governs the randomized sat args.
        n_targets: Number of imaging targets in the scenario.
        time_limit: Episode length in simulated seconds.
        obs_type: ``np.ndarray`` for training, ``dict`` for building the index map.
        sat_args: Overrides merged into :func:`default_sat_args`.
    """
    import gymnasium as gym

    # Both global RNGs must be seeded, and env.reset(seed=...) controls neither.
    #
    # NumPy: the randomized sat_args callables (orbit phase, initial charge).
    # Python's random: UniformTargets defaults priority_distribution to
    # `lambda: uniform(0, 1)` from the random module, and reward is the sum of
    # imaged target priorities.
    #
    # Missing the second one left two zero-strength cells disagreeing on the
    # same 5 of 12 episodes with identical step counts and mission durations --
    # the tell that the trajectory was identical and only the target priorities
    # differed.
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    satellite = OrbitWarsSatellite(
        name="OrbitWars-1",
        sat_args=default_sat_args(**(sat_args or {})),
        obs_type=obs_type,
    )
    env = gym.make(
        "SatelliteTasking-v1",
        satellite=satellite,
        scenario=scene.UniformTargets(n_targets),
        rewarder=data.UniqueImageReward(),
        time_limit=time_limit,
        failure_penalty=-1.0,
        terminate_on_time_limit=True,
        log_level="WARNING",
        **kwargs,
    )
    if seed is not None:
        env.reset(seed=seed)
    return env


def flatten_dict_obs(observation: Any, prefix: str = "") -> list[tuple[str, float]]:
    """Flatten a nested dict observation into ordered ``(name, value)`` pairs.

    Traversal order must match the flat ndarray layout; :func:`observation_index_map`
    verifies that empirically rather than trusting it.
    """
    flat: list[tuple[str, float]] = []
    if isinstance(observation, dict):
        for key, value in observation.items():
            flat.extend(flatten_dict_obs(value, f"{prefix}{key}."))
        return flat

    array = np.atleast_1d(np.asarray(observation, dtype=float)).ravel()
    name = prefix.rstrip(".")
    if array.size == 1:
        flat.append((name, float(array[0])))
    else:
        flat.extend((f"{name}[{i}]", float(v)) for i, v in enumerate(array))
    return flat


def observation_index_map(seed: int = 0) -> dict[str, Any]:
    """Map observation field names to indices in the flat training vector.

    Builds the same environment twice under one seed, once with dict observations
    and once with ndarray observations, and asserts the two agree elementwise.
    If they don't, the mapping is unsafe and every attack built on it would be
    silently targeting the wrong field.
    """
    dict_env = make_env(seed=seed, obs_type=dict)
    dict_obs, _ = dict_env.reset(seed=seed)
    dict_env.close()

    flat_env = make_env(seed=seed, obs_type=np.ndarray)
    flat_obs, _ = flat_env.reset(seed=seed)
    flat_env.close()

    pairs = flatten_dict_obs(dict_obs)
    names = [name for name, _ in pairs]
    values = np.array([value for _, value in pairs], dtype=float)
    flat = np.asarray(flat_obs, dtype=float)

    if values.shape != flat.shape:
        raise AssertionError(
            f"dict observation flattens to {values.shape} but ndarray observation is "
            f"{flat.shape}; the index map cannot be trusted"
        )
    if not np.allclose(values, flat, rtol=1e-6, atol=1e-8, equal_nan=True):
        mismatched = int(np.sum(~np.isclose(values, flat, rtol=1e-6, atol=1e-8, equal_nan=True)))
        raise AssertionError(
            f"dict and ndarray observations disagree in {mismatched}/{flat.size} elements; "
            "traversal order does not match the flat layout"
        )

    return {
        "seed": seed,
        "size": int(flat.size),
        "names": names,
        "index": {name: i for i, name in enumerate(names)},
    }
