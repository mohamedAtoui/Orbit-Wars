"""Detection metrics, in simulated seconds.

Deliberately **not** point-adjusted. Kim et al. (AAAI 2022, arXiv:2109.05257)
showed that under the point-adjust protocol a random anomaly score outperforms
state-of-the-art detectors, so point-adjusted F1 cannot support a claim about a
detector. Everything here is either event-wise or a rate per unit time, and a
random-detector control is reported alongside every real result.

Time is measured in simulated seconds throughout. BSK-RL actions are
variable-duration macro-actions, so a step index is not a time axis and a
latency quoted in steps would be uninterpretable.
"""

from typing import Any

import numpy as np

SECONDS_PER_HOUR = 3600.0


def threshold_at_alarm_rate(
    clean_episodes: list[list[dict[str, Any]]],
    clean_scores: list[np.ndarray],
    target_alarms_per_hour: float,
) -> float:
    """Threshold giving a target false-alarm rate on clean telemetry.

    Detectors must be compared at a matched false-alarm rate. Left to choose
    their own operating points, a detector that simply alarms more often scores
    a higher detection rate over a long attack window -- which is how the random
    control can appear to beat a real detector. Fixing the alarm budget removes
    that degree of freedom.
    """
    total_hours = 0.0
    for telemetry in clean_episodes:
        if len(telemetry) >= 2:
            total_hours += (
                float(telemetry[-1]["t"]) - float(telemetry[0]["t"])
            ) / SECONDS_PER_HOUR

    scores = np.concatenate([np.asarray(s) for s in clean_scores if len(s)])
    if scores.size == 0 or total_hours <= 0:
        return float("inf")

    budget = int(round(target_alarms_per_hour * total_hours))
    if budget <= 0:
        # No false alarms permitted: sit just above the largest clean score.
        return float(np.max(scores)) + 1e-9
    if budget >= scores.size:
        return float(np.min(scores)) - 1e-9

    # Threshold is strictly exceeded, so take the (budget+1)-th largest score.
    ordered = np.sort(scores)[::-1]
    return float(ordered[budget])


def alarm_times(
    telemetry: list[dict[str, Any]], scores: np.ndarray, threshold: float
) -> list[float]:
    """Simulated times at which the score exceeds the threshold."""
    return [float(row["t"]) for row, score in zip(telemetry, scores) if score > threshold]


def first_alarm_after(times: list[float], onset_s: float) -> float | None:
    later = [t for t in times if t >= onset_s]
    return min(later) if later else None


def episode_detection_metrics(
    telemetry: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
    onset_s: float,
    failure_time_s: float | None,
) -> dict[str, Any]:
    """Detection outcome for a single attacked episode.

    The pre-onset segment of the same episode is clean by construction, so any
    alarm there is a false positive and gives a within-episode false-alarm rate
    that is not confounded by differences between episodes.
    """
    times = alarm_times(telemetry, scores, threshold)
    detection_time = first_alarm_after(times, onset_s)

    false_alarms = [t for t in times if t < onset_s]
    clean_hours = onset_s / SECONDS_PER_HOUR if onset_s > 0 else 0.0

    result: dict[str, Any] = {
        "detected": detection_time is not None,
        "detection_time_s": detection_time,
        "latency_s": None if detection_time is None else round(detection_time - onset_s, 1),
        "n_false_alarms_preonset": len(false_alarms),
        "false_alarms_per_hour_preonset": (
            round(len(false_alarms) / clean_hours, 3) if clean_hours > 0 else None
        ),
        "failure_time_s": failure_time_s,
    }

    # Lead time is the metric that matters: catching the attack after the
    # satellite has already browned out is not catching it.
    if detection_time is not None and failure_time_s is not None:
        result["lead_time_s"] = round(failure_time_s - detection_time, 1)
        result["caught_before_failure"] = failure_time_s > detection_time
    else:
        result["lead_time_s"] = None
        result["caught_before_failure"] = None

    return result


def clean_false_positive_rate(
    telemetry: list[dict[str, Any]], scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """False-alarm rate over a fully clean episode."""
    times = alarm_times(telemetry, scores, threshold)
    if not telemetry:
        return {"alarms_per_hour": None, "n_alarms": 0, "duration_hours": 0.0}

    duration_s = float(telemetry[-1]["t"]) - float(telemetry[0]["t"])
    hours = max(duration_s, 1e-9) / SECONDS_PER_HOUR
    return {
        "n_alarms": len(times),
        "duration_hours": round(hours, 4),
        "alarms_per_hour": round(len(times) / hours, 3),
    }


def pooled_false_positive_rate(
    episodes: list[list[dict[str, Any]]], scores: list[np.ndarray], threshold: float
) -> float:
    """Total clean alarms divided by total clean hours.

    This is the quantity threshold_at_alarm_rate targets, so it is the one to
    report. Averaging per-episode rates instead weights a short failed episode
    the same as a full five-orbit one, which made a detector calibrated to
    0.1 alarms/hour appear to be running at 0.266.
    """
    total_alarms = 0
    total_hours = 0.0
    for telemetry, score in zip(episodes, scores):
        if len(telemetry) < 2:
            continue
        total_alarms += int(np.sum(np.asarray(score) > threshold))
        total_hours += (
            float(telemetry[-1]["t"]) - float(telemetry[0]["t"])
        ) / SECONDS_PER_HOUR
    return round(total_alarms / total_hours, 4) if total_hours > 0 else float("nan")


def aggregate_detection(episode_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Event-wise aggregation across episodes.

    An 'event' is one attacked episode: it counts as detected if at least one
    alarm fires after onset. No point adjustment is applied.
    """
    if not episode_results:
        return {"n_episodes": 0}

    detected = [r["detected"] for r in episode_results]
    latencies = [r["latency_s"] for r in episode_results if r["latency_s"] is not None]
    leads = [r["lead_time_s"] for r in episode_results if r["lead_time_s"] is not None]
    caught = [r["caught_before_failure"] for r in episode_results if r["caught_before_failure"] is not None]
    fp_rates = [
        r["false_alarms_per_hour_preonset"]
        for r in episode_results
        if r["false_alarms_per_hour_preonset"] is not None
    ]

    return {
        "n_episodes": len(episode_results),
        "detection_rate": round(float(np.mean(detected)), 4),
        "median_latency_s": round(float(np.median(latencies)), 1) if latencies else None,
        "mean_latency_s": round(float(np.mean(latencies)), 1) if latencies else None,
        "median_lead_time_s": round(float(np.median(leads)), 1) if leads else None,
        "caught_before_failure_rate": round(float(np.mean(caught)), 4) if caught else None,
        "mean_false_alarms_per_hour": round(float(np.mean(fp_rates)), 3) if fp_rates else None,
    }


def degradation_summary(clean: dict[str, Any], attacked: dict[str, Any]) -> dict[str, Any]:
    """Mission degradation of an attacked condition relative to the clean baseline."""
    return {
        "survival_rate": attacked["survival_rate"],
        "survival_drop": round(clean["survival_rate"] - attacked["survival_rate"], 4),
        "mean_reward": attacked["mean_reward"],
        "reward_retained": (
            round(attacked["mean_reward"] / clean["mean_reward"], 4)
            if clean["mean_reward"]
            else None
        ),
        "mean_mission_fraction": attacked["mean_mission_fraction"],
    }
