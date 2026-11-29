"""Local multi-training-seed/onset experiment. Defaults to a validated plan only."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from pathlib import Path

from orbit_wars.constants import EPISODE_SECONDS


def validate(config):
    if config["schema_version"] != 1:
        raise ValueError("unsupported config schema")
    keys = [
        "training_seeds",
        "train_mission_seeds",
        "calibration_mission_seeds",
        "evaluation_mission_seeds",
    ]
    for key in keys:
        seeds = config[key]
        if (
            not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError(f"{key} must contain distinct nonnegative integer seeds")
    mission_splits = [set(config[key]) for key in keys[1:]]
    if any(
        a & b for i, a in enumerate(mission_splits) for b in mission_splits[i + 1 :]
    ):
        raise ValueError("detector mission seed splits must be disjoint")
    if not config["onsets_s"] or any(
        not 0 < onset < EPISODE_SECONDS for onset in config["onsets_s"]
    ):
        raise ValueError(
            "attack onsets must be inside the mission, after a clean warm-up"
        )
    if config["training"]["total_timesteps"] < 1 or config["detector_epochs"] < 1:
        raise ValueError("training and detector budgets must be positive")
    return config


def execute(config, out):
    from stable_baselines3 import PPO

    from orbit_wars.attacks import build_attack
    from orbit_wars.envs import make_env
    from orbit_wars.evaluate import evaluate, sb3_policy
    from orbit_wars.pipeline import run_detection_experiment
    from orbit_wars.train import train

    if out.exists():
        raise FileExistsError(f"refusing to overwrite campaign directory {out}")
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    provenance = {
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty": bool(
            subprocess.check_output(["git", "status", "--porcelain"], text=True)
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("bsk", "bsk-rl", "stable-baselines3", "torch", "numpy")
        },
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    for training_seed in config["training_seeds"]:
        directory = out / f"policy-seed-{training_seed}"
        train(str(directory), **{**config["training"], "seed": training_seed})
        model = PPO.load(str(directory / "policy.zip"), device="cpu")
        policy = sb3_policy(model)
        index_map = json.loads((directory / "obs_index_map.json").read_text())
        env = make_env(seed=config["evaluation_mission_seeds"][0])
        n_actions = env.action_space.n
        env.close()
        result = {
            "training_seed": training_seed,
            "checkpoint_sha256": hashlib.sha256(
                (directory / "policy.zip").read_bytes()
            ).hexdigest(),
            "clean": evaluate(policy, config["evaluation_mission_seeds"]),
            "onsets": [],
        }
        for onset in config["onsets_s"]:
            attacks = []
            for spec in config["attacks"]:

                def factory(spec=spec):
                    return build_attack(
                        spec["kind"],
                        index_map,
                        strength=spec["strength"],
                        onset_s=onset,
                        **{k: v for k, v in spec.items() if k == "consistent"},
                    )

                attacks.append(
                    {
                        "spec": spec,
                        "onset_s": onset,
                        "outcomes": evaluate(
                            policy, config["evaluation_mission_seeds"], factory
                        ),
                    }
                )
            detection = run_detection_experiment(
                policy,
                index_map,
                n_actions,
                config["train_mission_seeds"],
                config["calibration_mission_seeds"],
                config["attacks"],
                config["evaluation_mission_seeds"],
                onset_s=onset,
                epochs=config["detector_epochs"],
                target_alarms_per_hour=config["target_alarms_per_hour"],
            )
            result["onsets"].append(
                {"onset_s": onset, "attacks": attacks, "detection": detection}
            )
            (directory / "evaluation.json").write_text(
                json.dumps(result, indent=2) + "\n"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = validate(json.loads(args.config.read_text()))
    if args.execute:
        execute(config, args.out)
    else:
        print(
            json.dumps(
                {"mode": "plan_only", "output": str(args.out), "config": config},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
