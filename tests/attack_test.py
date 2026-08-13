"""Phase 2 gates.

The strength-0 test is the important one: if a zero-strength adversary does not
reproduce the clean baseline exactly, the wrapper is leaking and every point on
the degradation curve is measured against a moving baseline.
"""

import numpy as np
import pytest

pytest.importorskip("bsk_rl", reason="Basilisk/BSK-RL not installed")

from orbit_wars.attacks import (  # noqa: E402
    AccessWindowSpoof,
    EclipseSpoof,
    NoAttack,
    ResourceBiasSpoof,
    build_attack,
)
from orbit_wars.envs import ORBIT_PERIOD_S, observation_index_map  # noqa: E402
from orbit_wars.evaluate import rollout  # noqa: E402
from orbit_wars.policies import HeuristicOperator  # noqa: E402


@pytest.fixture(scope="module")
def index_map():
    return observation_index_map(seed=0)


def test_zero_strength_reproduces_clean_baseline(index_map):
    operator = HeuristicOperator(index_map)
    clean = rollout(operator, seed=3, attack=None)
    zero = rollout(operator, seed=3, attack=NoAttack(index_map, strength=0.0))

    assert zero["reward"] == clean["reward"]
    assert zero["survived"] == clean["survived"]
    assert zero["steps"] == clean["steps"]
    assert zero["sim_time_s"] == clean["sim_time_s"]


def test_rollouts_are_independent_of_execution_order(index_map):
    """A seed must give the same episode regardless of what ran before it.

    Scenario target generation draws from the global NumPy RNG, which
    env.reset(seed=...) does not control. Before this was seeded explicitly,
    reward depended on how many episodes had already run in the process, so two
    zero-strength cells disagreed on 5 of 12 episodes.
    """
    import random as _random

    operator = HeuristicOperator(index_map)
    first = rollout(operator, seed=11)

    # Perturb both global RNGs directly. Python's random module is the one that
    # matters for reward: UniformTargets draws target priorities from it, and
    # reward is the sum of imaged priorities.
    _random.seed(999)
    _random.random()
    np.random.seed(999)
    np.random.random()
    for other in (12, 13):
        rollout(operator, seed=other)

    repeat = rollout(operator, seed=11)
    assert repeat["reward"] == first["reward"], "reward depends on prior RNG state"
    assert repeat["survived"] == first["survived"]


def test_different_attack_types_at_zero_strength_agree(index_map):
    """Zero-strength cells are the shared baseline for every degradation curve."""
    operator = HeuristicOperator(index_map)
    eclipse = rollout(operator, seed=21, attack=EclipseSpoof(index_map, strength=0.0))
    access = rollout(operator, seed=21, attack=AccessWindowSpoof(index_map, strength=0.0))
    assert eclipse["reward"] == access["reward"]


def test_attack_outside_its_window_is_inert(index_map):
    """An attack scheduled after the episode ends must change nothing."""
    operator = HeuristicOperator(index_map)
    clean = rollout(operator, seed=3, attack=None)
    late = rollout(
        operator,
        seed=3,
        attack=EclipseSpoof(index_map, strength=600.0, onset_s=1e9),
    )
    assert late["reward"] == clean["reward"]
    assert late["survived"] == clean["survived"]


@pytest.mark.parametrize("kind", ["eclipse", "access_window", "resource_bias"])
def test_attack_perturbs_only_its_own_fields(index_map, kind):
    attack = build_attack(kind, index_map, strength=0.2 if kind == "resource_bias" else 600.0)
    attack.reset(seed=0)

    baseline = np.full(index_map["size"], 0.5, dtype=np.float64)
    # Give eclipse a realistic ordering (entry before exit); with start == end
    # the negative-length clamp would legitimately block any perturbation.
    baseline[index_map["index"]["eclipse[0]"]] = 0.2
    baseline[index_map["index"]["eclipse[1]"]] = 0.6
    spoofed = attack(baseline, sim_time=100.0)
    changed = {
        index_map["names"][i]
        for i in range(index_map["size"])
        if not np.isclose(baseline[i], spoofed[i])
    }

    assert changed, f"{kind} changed nothing"
    prefix = {
        "eclipse": "eclipse",
        "access_window": "gs_window.",
        "resource_bias": "sat_props.battery_charge_fraction",
    }[kind]
    assert all(name.startswith(prefix) for name in changed), f"{kind} touched {changed}"


def test_resource_bias_stays_in_sensor_range(index_map):
    """A charge fraction above 1.0 would be trivially detectable."""
    attack = ResourceBiasSpoof(index_map, strength=0.5)
    attack.reset(seed=0)
    index = index_map["index"]["sat_props.battery_charge_fraction"]

    observation = np.full(index_map["size"], 0.9, dtype=np.float64)
    spoofed = attack(observation, sim_time=100.0)
    assert 0.0 <= spoofed[index] <= 1.0


def test_consistent_bias_preserves_step_differences(index_map):
    """The consistent variant is the Phase 3 payload: it must leave every
    step-to-step difference untouched, so a residual detector sees nothing."""
    attack = ResourceBiasSpoof(index_map, strength=0.15, consistent=True)
    attack.reset(seed=0)
    index = index_map["index"]["sat_props.battery_charge_fraction"]

    trues = np.linspace(0.8, 0.3, 12)
    observed = []
    for step, value in enumerate(trues):
        observation = np.full(index_map["size"], 0.5, dtype=np.float64)
        observation[index] = value
        observed.append(attack(observation, sim_time=100.0 + step)[index])

    np.testing.assert_allclose(np.diff(observed), np.diff(trues), atol=1e-9)


def test_inconsistent_bias_breaks_step_differences(index_map):
    attack = ResourceBiasSpoof(index_map, strength=0.15, consistent=False)
    attack.reset(seed=0)
    index = index_map["index"]["sat_props.battery_charge_fraction"]

    trues = np.linspace(0.8, 0.3, 12)
    observed = []
    for step, value in enumerate(trues):
        observation = np.full(index_map["size"], 0.5, dtype=np.float64)
        observation[index] = value
        observed.append(attack(observation, sim_time=100.0 + step)[index])

    assert not np.allclose(np.diff(observed), np.diff(trues), atol=1e-3)


def test_eclipse_spoof_delays_entry_in_seconds(index_map):
    """Strength is in seconds, converted through the orbit-period normalization."""
    attack = EclipseSpoof(index_map, strength=570.0)  # 0.1 orbits
    attack.reset(seed=0)
    start = index_map["index"]["eclipse[0]"]
    end = index_map["index"]["eclipse[1]"]

    observation = np.zeros(index_map["size"], dtype=np.float64)
    observation[start] = 0.20
    observation[end] = 0.60
    spoofed = attack(observation, sim_time=100.0)

    assert spoofed[start] == pytest.approx(0.20 + 570.0 / ORBIT_PERIOD_S)


def test_eclipse_spoof_never_reports_negative_length_eclipse(index_map):
    attack = EclipseSpoof(index_map, strength=100_000.0)
    attack.reset(seed=0)
    start = index_map["index"]["eclipse[0]"]
    end = index_map["index"]["eclipse[1]"]

    observation = np.zeros(index_map["size"], dtype=np.float64)
    observation[start] = 0.20
    observation[end] = 0.30
    spoofed = attack(observation, sim_time=100.0)
    assert spoofed[start] <= spoofed[end]


def test_access_window_spoof_pushes_all_windows(index_map):
    attack = AccessWindowSpoof(index_map, strength=ORBIT_PERIOD_S)
    attack.reset(seed=0)
    gs_indices = [i for name, i in index_map["index"].items() if name.startswith("gs_window.")]
    assert gs_indices

    observation = np.zeros(index_map["size"], dtype=np.float64)
    spoofed = attack(observation, sim_time=100.0)
    for i in gs_indices:
        assert spoofed[i] == pytest.approx(1.0)
