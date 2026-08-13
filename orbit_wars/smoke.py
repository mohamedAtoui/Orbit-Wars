"""Phase 0 gate: prove the environment constructs, steps, and is measurable.

The one-episode wall-clock printed here sets the compute budget for every later
phase, so it is reported rather than merely checked.
"""

import time
from typing import Any

import numpy as np

from orbit_wars.envs import EPISODE_SECONDS, make_env, observation_index_map
from orbit_wars.policies import HeuristicOperator


def run_smoke(n_steps: int = 100, seed: int = 0) -> dict[str, Any]:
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
    report["seconds_per_step_alive"] = round(report["episode_wall_s"] / max(episode_steps, 1), 4)
    env.close()

    return report


if __name__ == "__main__":
    import json

    print(json.dumps(run_smoke(), indent=2))
