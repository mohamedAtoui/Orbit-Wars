"""Rollouts and mission metrics.

One rollout function serves the Phase 1 baseline, the Phase 2 attack grid and
the Phase 3 detector training set. Telemetry is recorded in simulated seconds
because BSK-RL actions are variable-duration macro-actions, so a step index is
not a time axis.
"""

from typing import Any, Callable, Protocol

import numpy as np

from orbit_wars.constants import EPISODE_SECONDS


class Policy(Protocol):
    def __call__(self, observation: np.ndarray) -> int: ...


def sb3_policy(model) -> Policy:
    """Wrap an SB3 model as a deterministic ``observation -> action`` callable."""

    def _act(observation: np.ndarray) -> int:
        action, _ = model.predict(observation, deterministic=True)
        return int(action)

    return _act


def rollout(
    policy: Policy,
    seed: int,
    attack: Callable | None = None,
    record_telemetry: bool = False,
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one episode and return mission metrics.

    Args:
        policy: Maps the observation the agent *sees* to an action.
        seed: Episode seed; also seeds the attack schedule.
        attack: Optional ``ObservationSpoof``. Applied to the observation before
            the policy sees it; the environment's true state is untouched.
        record_telemetry: Record per-step traces for detector training.
    """
    from orbit_wars.envs import make_env

    env = make_env(seed=seed, **(env_kwargs or {}))
    clean_observation, _ = env.reset(seed=seed)
    unwrapped = env.unwrapped
    satellite = unwrapped.satellite

    if attack is not None:
        attack.reset(seed=seed)

    telemetry: list[dict[str, Any]] = []
    total_reward = 0.0
    steps = 0
    time_trace: list[float] = []
    battery_trace: list[float] = []
    storage_trace: list[float] = []
    action_counts: dict[int, int] = {}
    previous_time = float(unwrapped.simulator.sim_time)

    while True:
        sim_time = float(unwrapped.simulator.sim_time)
        seen_observation = (
            clean_observation if attack is None else attack(clean_observation, sim_time)
        )

        action = int(policy(seen_observation))
        action_counts[action] = action_counts.get(action, 0) + 1

        next_clean, reward, terminated, truncated, _ = env.step(action)
        next_time = float(unwrapped.simulator.sim_time)

        if record_telemetry:
            telemetry.append(
                {
                    "t": sim_time,
                    "dt": next_time - previous_time,
                    "action": action,
                    "observed": np.asarray(seen_observation, dtype=np.float32),
                    "clean": np.asarray(clean_observation, dtype=np.float32),
                    "next_observed": None,  # filled below once known
                }
            )

        time_trace.append(next_time)
        battery_trace.append(float(satellite.dynamics.battery_charge_fraction))
        storage_trace.append(float(satellite.dynamics.storage_level_fraction))

        total_reward += float(reward)
        steps += 1
        previous_time = next_time
        clean_observation = next_clean

        if terminated or truncated:
            break

    # The detector predicts the next observation as the agent sees it, so the
    # target is the spoofed vector, not the clean one.
    if record_telemetry:
        for i, row in enumerate(telemetry[:-1]):
            row["next_observed"] = telemetry[i + 1]["observed"]
        telemetry = telemetry[:-1]

    survived = bool(satellite.is_alive())
    sim_time_s = float(unwrapped.simulator.sim_time)
    failure_time = None if survived else sim_time_s
    env.close()

    result: dict[str, Any] = {
        "seed": seed,
        "survived": survived,
        "reward": round(total_reward, 4),
        "steps": steps,
        "sim_time_s": round(sim_time_s, 1),
        "mission_fraction": round(sim_time_s / EPISODE_SECONDS, 4),
        "failure_time_s": failure_time,
        "min_battery": round(float(np.min(battery_trace)), 4) if battery_trace else None,
        "max_storage": round(float(np.max(storage_trace)), 4) if storage_trace else None,
        "action_counts": action_counts,
    }
    if record_telemetry:
        result["telemetry"] = telemetry
        # Time-aligned traces for the Phase 4 figures. Eclipse state is derived
        # in viz from the clean observation already stored in the telemetry.
        result["traces"] = {
            "t": time_trace,
            "battery": battery_trace,
            "storage": storage_trace,
        }
    return result


def evaluate(
    policy: Policy,
    seeds: list[int],
    attack_factory: Callable[[], Any] | None = None,
    **rollout_kwargs: Any,
) -> dict[str, Any]:
    """Aggregate mission metrics over episodes.

    ``attack_factory`` is called per episode so each rollout gets a fresh
    adversary rather than one carrying state across episodes.
    """
    episodes = [
        rollout(
            policy,
            seed=seed,
            attack=None if attack_factory is None else attack_factory(),
            **rollout_kwargs,
        )
        for seed in seeds
    ]

    survived = [e["survived"] for e in episodes]
    rewards = [e["reward"] for e in episodes]
    fractions = [e["mission_fraction"] for e in episodes]

    return {
        "n_episodes": len(episodes),
        "survival_rate": round(float(np.mean(survived)), 4),
        "mean_reward": round(float(np.mean(rewards)), 4),
        "std_reward": round(float(np.std(rewards)), 4),
        "mean_mission_fraction": round(float(np.mean(fractions)), 4),
        "episodes": [{k: v for k, v in e.items() if k != "telemetry"} for e in episodes],
    }
