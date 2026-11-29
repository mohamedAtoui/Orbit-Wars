"""Phase 3 experiment: train the detector on clean telemetry, evaluate on attacks.

The detector never sees an attack during training. Thresholds are calibrated on
held-out clean episodes, so the false-alarm rate is measured on data the
threshold was not fitted to.
"""

from typing import Any, Callable

import numpy as np

from orbit_wars.attacks import build_attack
from orbit_wars.detector import (
    DynamicsResidualDetector,
    GeometryConsistencyDetector,
    PowerBalanceDetector,
    RandomDetector,
    nonparametric_threshold,
)
from orbit_wars.constants import ORBIT_PERIOD_S
from orbit_wars.evaluate import rollout
from orbit_wars.metrics import (
    aggregate_detection,
    episode_detection_metrics,
    pooled_false_positive_rate,
    threshold_at_alarm_rate,
)


def collect_clean(policy: Callable, seeds: list[int]) -> list[dict[str, Any]]:
    return [rollout(policy, seed=seed, record_telemetry=True) for seed in seeds]


def run_detection_experiment(
    policy: Callable,
    index_map: dict[str, Any],
    n_actions: int,
    train_seeds: list[int],
    calib_seeds: list[int],
    attack_specs: list[dict[str, Any]],
    eval_seeds: list[int],
    onset_s: float = ORBIT_PERIOD_S,
    epochs: int = 80,
    target_alarms_per_hour: float = 0.1,
    clean_eval_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Train Head A on clean telemetry, then evaluate every detector on every attack."""
    clean_eval_seeds = eval_seeds if clean_eval_seeds is None else clean_eval_seeds
    splits = {
        "train": train_seeds,
        "calibration": calib_seeds,
        "evaluation": eval_seeds,
        "clean_evaluation": clean_eval_seeds,
    }
    for name, seeds in splits.items():
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError(f"{name} seeds must be nonempty and unique")
    if set(train_seeds) & (set(calib_seeds) | set(eval_seeds) | set(clean_eval_seeds)):
        raise ValueError("training seeds overlap calibration/evaluation")
    if set(calib_seeds) & (set(eval_seeds) | set(clean_eval_seeds)):
        raise ValueError("calibration seeds overlap evaluation")
    train_episodes = collect_clean(policy, train_seeds)
    train_telemetry = [
        row for episode in train_episodes for row in episode["telemetry"]
    ]

    head_a = DynamicsResidualDetector(
        obs_size=index_map["size"], n_actions=n_actions, seed=0
    )
    fit_info = head_a.fit(train_telemetry, epochs=epochs)

    head_b = GeometryConsistencyDetector(index_map)
    head_c = PowerBalanceDetector(index_map, n_actions=n_actions)
    power_fit = head_c.fit(train_telemetry)
    control = RandomDetector(seed=0)

    # Threshold on held-out clean episodes, never on the training telemetry.
    calib_episodes = collect_clean(policy, calib_seeds)
    calib_telemetry = [e["telemetry"] for e in calib_episodes if e["telemetry"]]

    # Both learned-score detectors are calibrated to the same false-alarm
    # budget so their detection rates are comparable. Head B is not: it
    # thresholds a physical disagreement in seconds, not a learned score.
    head_a_calib = [head_a.score(t) for t in calib_telemetry]
    control_calib = [control.score(t) for t in calib_telemetry]

    threshold_a = threshold_at_alarm_rate(
        calib_telemetry, head_a_calib, target_alarms_per_hour
    )
    threshold_control = threshold_at_alarm_rate(
        calib_telemetry, control_calib, target_alarms_per_hour
    )

    # Reported for reference: what Hundman et al.'s unsupervised rule would pick
    # for Head A if we were not fixing the alarm budget.
    telemanom_threshold = nonparametric_threshold(np.concatenate(head_a_calib))

    geometry_calib = [head_b.score(t) for t in calib_telemetry]
    power_calib = [head_c.score(t, anchor_s=onset_s) for t in calib_telemetry]
    # Head C thresholds a physical disagreement in charge fraction. Set it from
    # clean data at the same alarm budget as the learned detectors so it is not
    # quietly granted a more permissive operating point.
    power_threshold = threshold_at_alarm_rate(
        calib_telemetry, power_calib, target_alarms_per_hour
    )
    head_c.tolerance = float(power_threshold)

    calibration_rates = {
        "dynamics_residual": pooled_false_positive_rate(
            calib_telemetry, head_a_calib, threshold_a
        ),
        "random_control": pooled_false_positive_rate(
            calib_telemetry, control_calib, threshold_control
        ),
        "geometry": pooled_false_positive_rate(
            calib_telemetry, geometry_calib, head_b.tolerance_s
        ),
        "power_balance": pooled_false_positive_rate(
            calib_telemetry, power_calib, power_threshold
        ),
    }

    # False-alarm performance is measured on missions untouched by threshold selection.
    clean_eval_episodes = collect_clean(policy, clean_eval_seeds)
    clean_eval_telemetry = [
        e["telemetry"] for e in clean_eval_episodes if e["telemetry"]
    ]
    if not clean_eval_telemetry:
        raise ValueError("clean evaluation produced no telemetry")
    clean_rates = {
        "dynamics_residual": pooled_false_positive_rate(
            clean_eval_telemetry,
            [head_a.score(t) for t in clean_eval_telemetry],
            threshold_a,
        ),
        "random_control": pooled_false_positive_rate(
            clean_eval_telemetry,
            [control.score(t) for t in clean_eval_telemetry],
            threshold_control,
        ),
        "geometry": pooled_false_positive_rate(
            clean_eval_telemetry,
            [head_b.score(t) for t in clean_eval_telemetry],
            head_b.tolerance_s,
        ),
        "power_balance": pooled_false_positive_rate(
            clean_eval_telemetry,
            [head_c.score(t, anchor_s=onset_s) for t in clean_eval_telemetry],
            power_threshold,
        ),
    }

    results: dict[str, Any] = {
        "seed_splits": splits,
        "onset_s": onset_s,
        "epochs": epochs,
        "calibration_alarms_per_hour": calibration_rates,
        "fit": fit_info,
        "power_balance_fit": power_fit,
        "target_alarms_per_hour": target_alarms_per_hour,
        "threshold_dynamics_residual": round(float(threshold_a), 4),
        "threshold_random_control": round(float(threshold_control), 4),
        "threshold_telemanom_rule_reference": round(float(telemanom_threshold), 4),
        "clean_alarms_per_hour": clean_rates,
        "attacks": [],
    }

    for spec in attack_specs:
        per_episode = {
            "dynamics_residual": [],
            "geometry": [],
            "power_balance": [],
            "random_control": [],
        }
        mission = {"survived": [], "reward": []}

        for seed in eval_seeds:
            attack = build_attack(
                spec["kind"],
                index_map,
                strength=spec["strength"],
                onset_s=onset_s,
                **{k: v for k, v in spec.items() if k in ("consistent",)},
            )
            episode = rollout(policy, seed=seed, attack=attack, record_telemetry=True)
            telemetry = episode["telemetry"]
            if not telemetry:
                continue

            mission["survived"].append(episode["survived"])
            mission["reward"].append(episode["reward"])
            failure_time = episode["failure_time_s"]

            per_episode["dynamics_residual"].append(
                episode_detection_metrics(
                    telemetry,
                    head_a.score(telemetry),
                    threshold_a,
                    onset_s,
                    failure_time,
                )
            )
            # Head B thresholds in seconds of geometric disagreement, so it uses
            # its own tolerance rather than a learned threshold.
            per_episode["geometry"].append(
                episode_detection_metrics(
                    telemetry,
                    head_b.score(telemetry),
                    head_b.tolerance_s,
                    onset_s,
                    failure_time,
                )
            )
            per_episode["power_balance"].append(
                episode_detection_metrics(
                    telemetry,
                    head_c.score(telemetry, anchor_s=onset_s),
                    power_threshold,
                    onset_s,
                    failure_time,
                )
            )
            per_episode["random_control"].append(
                episode_detection_metrics(
                    telemetry,
                    control.score(telemetry),
                    threshold_control,
                    onset_s,
                    failure_time,
                )
            )

        results["attacks"].append(
            {
                "spec": spec,
                "mission": {
                    "survival_rate": (
                        round(float(np.mean(mission["survived"])), 4)
                        if mission["survived"]
                        else None
                    ),
                    "mean_reward": (
                        round(float(np.mean(mission["reward"])), 3)
                        if mission["reward"]
                        else None
                    ),
                },
                "detectors": {
                    name: aggregate_detection(rows)
                    for name, rows in per_episode.items()
                },
            }
        )

    return results
