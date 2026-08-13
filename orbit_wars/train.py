"""Phase 1: train the baseline satellite operator with SB3 PPO.

Observations are already in natural units (fractions, times normalized by the
orbit period), so no VecNormalize wrapper is used. That keeps the observation
the agent sees identical to the one the Phase 2 adversary perturbs, which means
attack strengths stay interpretable in physical units.
"""

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from orbit_wars.envs import EPISODE_SECONDS, make_env, observation_index_map

DEFAULT_CONFIG: dict[str, Any] = {
    "total_timesteps": 1_000_000,
    "n_envs": 16,
    "seed": 0,
    "learning_rate": 3e-4,
    "n_steps": 256,
    "batch_size": 512,
    "n_epochs": 10,
    "gamma": 0.999,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "net_arch": [256, 256],
}


import gymnasium as gym


class MissionOutcome(gym.Wrapper):
    """Record whether the satellite survived the episode.

    ``terminate_on_time_limit=True`` means a completed mission reports
    ``terminated``, so survival cannot be read off the termination flags and is
    taken from the satellite itself.
    """

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            info = dict(info)
            info["survived"] = float(self.env.unwrapped.satellite.is_alive())
            info["sim_time_s"] = float(self.env.unwrapped.simulator.sim_time)
        return observation, reward, terminated, truncated, info


def make_training_env(seed: int, rank: int, log_dir: str | None = None):
    """Factory for a single monitored training environment."""

    def _init():
        import torch
        from stable_baselines3.common.monitor import Monitor

        # Each worker runs one single-threaded Basilisk sim. Without this, every
        # subprocess spawns a full BLAS thread pool and they thrash each other;
        # measured 45 fps across 16 workers against a ~370 fps ceiling.
        torch.set_num_threads(1)

        env = MissionOutcome(make_env(seed=seed + rank))
        monitor_path = None if log_dir is None else str(Path(log_dir) / f"env{rank}")
        return Monitor(env, filename=monitor_path, info_keywords=("survived",))

    return _init


def train(out_dir: str, **overrides: Any) -> dict[str, Any]:
    """Train PPO and write the model, config and learning curve to ``out_dir``."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.utils import set_random_seed
    from stable_baselines3.common.vec_env import SubprocVecEnv

    config = {**DEFAULT_CONFIG, **overrides}
    seed = int(config["seed"])

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_random_seed(seed)

    out = Path(out_dir)
    (out / "monitor").mkdir(parents=True, exist_ok=True)

    # The observation layout is the attack surface, so it is pinned alongside
    # the policy that was trained on it.
    index_map = observation_index_map(seed=seed)
    (out / "obs_index_map.json").write_text(json.dumps(index_map, indent=2))

    n_envs = int(config["n_envs"])
    vec_env = SubprocVecEnv(
        [make_training_env(seed * 1000, rank, str(out / "monitor")) for rank in range(n_envs)]
    )

    model = PPO(
        "MlpPolicy",
        vec_env,
        seed=seed,
        learning_rate=config["learning_rate"],
        n_steps=int(config["n_steps"]),
        batch_size=int(config["batch_size"]),
        n_epochs=int(config["n_epochs"]),
        gamma=config["gamma"],
        gae_lambda=config["gae_lambda"],
        clip_range=config["clip_range"],
        ent_coef=config["ent_coef"],
        vf_coef=config["vf_coef"],
        max_grad_norm=config["max_grad_norm"],
        policy_kwargs=dict(net_arch=list(config["net_arch"])),
        verbose=1,
        device="cpu",
    )

    started = time.perf_counter()
    model.learn(total_timesteps=int(config["total_timesteps"]), progress_bar=False)
    wall_s = time.perf_counter() - started

    model.save(str(out / "policy"))
    vec_env.close()

    summary = {
        "config": config,
        "episode_seconds": EPISODE_SECONDS,
        "train_wall_s": round(wall_s, 1),
        "obs_size": index_map["size"],
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
