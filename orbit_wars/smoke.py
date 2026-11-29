"""Phase 0 gate: prove the environment constructs, steps, and is measurable.

The one-episode wall-clock printed here sets the compute budget for every later
phase, so it is reported rather than merely checked.
"""

import time
from typing import Any

import numpy as np

from orbit_wars.constants import EPISODE_SECONDS
from orbit_wars.policies import HeuristicOperator


def run_smoke(n_steps: int = 100, seed: int = 0) -> dict[str, Any]:
    from orbit_wars.envs import make_env, observation_index_map

    report: dict[str, Any] = {}

    env = make_env(seed=seed)
    observation, _ = env.reset(seed=seed)

    report["observation_shape"] = list(np.asarray(observation).shape)
    report["action_space"] = str(env.action_space)
    report["episode_seconds"] = EPISODE_SECONDS

    rng = np.random.default_rng(seed)
    started = time.perf_counter()
    steps_taken = 0
    terminated = truncated = False
    for _ in range(n_steps):
        action = int(rng.integers(env.action_space.n))
        _, _, terminated, truncated, _ = env.step(action)
        steps_taken += 1
        if terminated or truncated:
            break
    random_step_wall_s = time.perf_counter() - started

    report["random_steps_taken"] = steps_taken
    report["random_steps_wall_s"] = round(random_step_wall_s, 2)
    report["random_steps_ended_early"] = bool(terminated or truncated)
    report["seconds_per_step"] = round(random_step_wall_s / max(steps_taken, 1), 4)
    env.close()

    index_map = observation_index_map(seed=seed)
    report["obs_index_map_size"] = index_map["size"]
    report["obs_index_map_names"] = index_map["names"]

    # Time a full episode under the heuristic operator. A random policy dies of
    # battery depletion inside one orbit, so it cannot tell us what a surviving
    # episode costs -- and that cost is what sets the training step budget and
    # the size of the Phase 2 attack grid.
    operator = HeuristicOperator(index_map)
    env = make_env(seed=seed + 1)
    observation, _ = env.reset(seed=seed + 1)
    started = time.perf_counter()
    episode_steps = 0
    total_reward = 0.0
    while True:
        observation, reward, terminated, truncated, _ = env.step(operator(observation))
        total_reward += float(reward)
        episode_steps += 1
        if terminated or truncated:
            break
    report["episode_wall_s"] = round(time.perf_counter() - started, 2)
    report["episode_steps"] = episode_steps
    report["episode_reward"] = round(total_reward, 4)
    # terminate_on_time_limit=True means a completed episode reports terminated,
    # not truncated, so survival is judged on the satellite still being alive.
    report["episode_survived"] = bool(env.unwrapped.satellite.is_alive())
    report["sim_time_reached_s"] = round(float(env.unwrapped.simulator.sim_time), 1)
    report["seconds_per_step_alive"] = round(
        report["episode_wall_s"] / max(episode_steps, 1), 4
    )
    env.close()

    return report


if __name__ == "__main__":
    import json

    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline", action="store_true", help="pure attack/metric checks, no Basilisk"
    )
    args = parser.parse_args()
    if args.offline:
        from orbit_wars.attacks import ResourceBiasSpoof
        from orbit_wars.metrics import threshold_at_alarm_rate

        index = {"index": {"sat_props.battery_charge_fraction": 0}}
        attack = ResourceBiasSpoof(index, strength=0.2, onset_s=100)
        observation = np.array([0.4])
        assert np.array_equal(attack(observation, 99), observation)
        assert np.allclose(attack(observation, 100), [0.6])
        assert np.array_equal(observation, [0.4])
        telemetry = [[{"t": i * 60, "dt": 60} for i in range(10)]]
        threshold = threshold_at_alarm_rate(telemetry, [np.arange(10)], 0)
        assert not np.any(np.arange(10) > threshold)
        print(
            json.dumps(
                {
                    "mode": "offline",
                    "attack_onset": "passed",
                    "input_immutable": "passed",
                    "zero_alarm_budget": "passed",
                },
                indent=2,
            )
        )
    else:
        print(json.dumps(run_smoke(), indent=2))
