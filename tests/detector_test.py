"""Phase 3 gates.

The matched-false-alarm-rate test is the important one. Without it, a detector
can inflate its detection rate simply by alarming more often, which is how the
random control initially appeared to beat the real detector.
"""

import numpy as np
import pytest

from orbit_wars.detector import RandomDetector, nonparametric_threshold
from orbit_wars.metrics import (
    aggregate_detection,
    clean_false_positive_rate,
    episode_detection_metrics,
    pooled_false_positive_rate,
    threshold_at_alarm_rate,
)


def make_telemetry(n: int, dt: float = 300.0, start: float = 0.0):
    return [{"t": start + i * dt, "dt": dt} for i in range(n)]


def test_threshold_hits_target_alarm_rate():
    telemetry = make_telemetry(200, dt=300.0)
    rng = np.random.default_rng(0)
    scores = [rng.normal(size=200)]

    target = 0.5
    threshold = threshold_at_alarm_rate([telemetry], scores, target)
    measured = clean_false_positive_rate(telemetry, scores[0], threshold)["alarms_per_hour"]

    assert measured == pytest.approx(target, abs=0.15)


def test_pooled_rate_matches_calibration_target_with_uneven_episodes():
    """Episodes differ in length when the satellite fails early.

    Averaging per-episode rates weights a short failed episode the same as a
    full one, which made a detector calibrated to 0.1 alarms/hour report 0.266.
    The pooled rate is what the calibration actually targets.
    """
    rng = np.random.default_rng(0)
    episodes = [make_telemetry(200, dt=300.0), make_telemetry(8, dt=300.0)]
    scores = [rng.normal(size=200), rng.normal(size=8)]

    target = 0.4
    threshold = threshold_at_alarm_rate(episodes, scores, target)
    pooled = pooled_false_positive_rate(episodes, scores, threshold)
    assert pooled == pytest.approx(target, abs=0.1)


def test_zero_alarm_budget_sits_above_every_clean_score():
    telemetry = make_telemetry(50)
    scores = [np.linspace(0.0, 1.0, 50)]
    threshold = threshold_at_alarm_rate([telemetry], scores, 0.0)
    assert threshold > scores[0].max()


def test_latency_and_lead_time_are_in_simulated_seconds():
    telemetry = make_telemetry(20, dt=300.0)  # 0s .. 5700s
    scores = np.zeros(20)
    scores[10] = 5.0  # alarm at t = 3000s

    result = episode_detection_metrics(
        telemetry, scores, threshold=1.0, onset_s=1200.0, failure_time_s=4800.0
    )

    assert result["detected"]
    assert result["detection_time_s"] == 3000.0
    assert result["latency_s"] == pytest.approx(1800.0)
    assert result["lead_time_s"] == pytest.approx(1800.0)
    assert result["caught_before_failure"] is True


def test_alarm_after_failure_has_no_lead_time():
    telemetry = make_telemetry(20, dt=300.0)
    scores = np.zeros(20)
    scores[15] = 5.0  # t = 4500s, after failure at 3000s

    result = episode_detection_metrics(
        telemetry, scores, threshold=1.0, onset_s=600.0, failure_time_s=3000.0
    )
    assert result["detected"]
    assert result["caught_before_failure"] is False
    assert result["lead_time_s"] < 0


def test_preonset_alarms_count_as_false_positives():
    telemetry = make_telemetry(20, dt=300.0)
    scores = np.zeros(20)
    scores[1] = 5.0  # t = 300s, before onset at 3000s

    result = episode_detection_metrics(
        telemetry, scores, threshold=1.0, onset_s=3000.0, failure_time_s=None
    )
    assert not result["detected"]
    assert result["n_false_alarms_preonset"] == 1


def test_aggregate_ignores_undetected_episodes_in_latency():
    episodes = [
        {
            "detected": True,
            "latency_s": 100.0,
            "lead_time_s": 50.0,
            "caught_before_failure": True,
            "false_alarms_per_hour_preonset": 0.0,
        },
        {
            "detected": False,
            "latency_s": None,
            "lead_time_s": None,
            "caught_before_failure": None,
            "false_alarms_per_hour_preonset": 0.0,
        },
    ]
    summary = aggregate_detection(episodes)
    assert summary["detection_rate"] == 0.5
    assert summary["median_latency_s"] == 100.0


def test_nonparametric_threshold_exceeds_the_bulk_of_clean_scores():
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.normal(size=500), np.array([12.0, 14.0])])
    threshold = nonparametric_threshold(scores)
    assert threshold > np.percentile(scores[:500], 99)


def test_random_detector_is_reproducible():
    telemetry = make_telemetry(30)
    assert np.allclose(
        RandomDetector(seed=3).score(telemetry), RandomDetector(seed=3).score(telemetry)
    )
