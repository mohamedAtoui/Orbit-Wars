"""Phase 0 gate.

Runs anywhere Basilisk is installed (the Modal image, or a local env built from
pyproject.toml). Skipped rather than failed when bsk_rl is absent, so the suite
stays meaningful on a machine without the simulator.
"""

import numpy as np
import pytest

bsk_rl = pytest.importorskip("bsk_rl", reason="Basilisk/BSK-RL not installed")

from orbit_wars.envs import make_env, observation_index_map  # noqa: E402


def test_env_constructs_and_steps():
    env = make_env(seed=0)
    observation, _ = env.reset(seed=0)

    assert np.asarray(observation).ndim == 1
    assert np.all(np.isfinite(np.asarray(observation)))
    assert env.action_space.n > 0

    for _ in range(10):
        observation, reward, terminated, truncated, _ = env.step(0)
        assert np.all(np.isfinite(np.asarray(observation)))
        assert np.isfinite(reward)
        if terminated or truncated:
            break
    env.close()


def test_observation_index_map_matches_flat_vector():
    """The attack surface is addressed by name, so this mapping must be exact."""
    index_map = observation_index_map(seed=0)

    assert index_map["size"] == len(index_map["names"])
    assert len(set(index_map["names"])) == len(index_map["names"]), "duplicate obs names"

    # The fields the Phase 2 spoofs target must all be addressable.
    joined = " ".join(index_map["names"])
    for expected in ("battery_charge_fraction", "storage_level_fraction", "eclipse"):
        assert expected in joined, f"{expected!r} missing from observation: {index_map['names']}"


def test_heuristic_operator_survives_full_mission():
    """A random policy dies of battery depletion inside one orbit; the heuristic
    operator must survive all five, or the mission is misconfigured and every
    later attack measurement would be against a broken baseline."""
    from orbit_wars.envs import EPISODE_SECONDS
    from orbit_wars.policies import HeuristicOperator

    index_map = observation_index_map(seed=1)
    operator = HeuristicOperator(index_map)
    env = make_env(seed=1)
    observation, _ = env.reset(seed=1)

    while True:
        observation, _, terminated, truncated, _ = env.step(operator(observation))
        if terminated or truncated:
            break

    assert env.unwrapped.satellite.is_alive(), "heuristic operator failed to survive"
    assert env.unwrapped.simulator.sim_time >= EPISODE_SECONDS - 1.0
    env.close()


def test_every_episode_has_an_eclipse():
    """The eclipse spoof is a no-op on eclipse-free orbits.

    Default orbit randomization produced a high-beta, eclipse-free orbit on
    ~20% of episodes; the pinned orbit must eliminate that entirely.
    """
    index_map = observation_index_map(seed=0)
    eclipse_indices = [i for name, i in index_map["index"].items() if name.startswith("eclipse")]
    assert eclipse_indices, "no eclipse fields in the observation"

    for seed in range(8):
        env = make_env(seed=seed, n_targets=50)
        observation, _ = env.reset(seed=seed)
        values = [abs(float(np.asarray(observation)[i])) for i in eclipse_indices]
        assert max(values) > 1e-3, f"seed {seed} has no eclipse transition: {values}"
        env.close()


def test_env_is_seed_reproducible():
    first, _ = make_env(seed=7).reset(seed=7)
    second, _ = make_env(seed=7).reset(seed=7)
    np.testing.assert_allclose(np.asarray(first), np.asarray(second))
