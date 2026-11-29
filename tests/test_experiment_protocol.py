import copy
import json
from pathlib import Path

import numpy as np
import pytest

from orbit_wars.campaign import validate
from orbit_wars import pipeline


def config():
    return json.loads(
        (Path(__file__).parents[1] / "configs/multiseed.json").read_text()
    )


def test_frozen_plan_and_overlap_rejection():
    validate(config())
    broken = copy.deepcopy(config())
    broken["calibration_mission_seeds"] = broken["evaluation_mission_seeds"]
    with pytest.raises(ValueError, match="disjoint"):
        validate(broken)


class FakeDetector:
    tolerance_s = 1.0
    tolerance = 1.0

    def __init__(self, *args, **kwargs):
        pass

    def fit(self, telemetry, **kwargs):
        return {"n": len(telemetry)}

    def score(self, telemetry, **kwargs):
        return np.zeros(len(telemetry))


def test_clean_false_alarm_rate_uses_unseen_missions(monkeypatch):
    calls = []

    def collect(policy, seeds):
        calls.append(seeds)
        return [
            {
                "telemetry": [
                    {"t": i * 60, "dt": 60, "marker": seeds[0]} for i in range(5)
                ]
            }
        ]

    monkeypatch.setattr(pipeline, "collect_clean", collect)
    for name in (
        "DynamicsResidualDetector",
        "GeometryConsistencyDetector",
        "PowerBalanceDetector",
        "RandomDetector",
    ):
        monkeypatch.setattr(pipeline, name, FakeDetector)
    monkeypatch.setattr(
        pipeline,
        "pooled_false_positive_rate",
        lambda telemetry, scores, threshold: telemetry[0][0]["marker"],
    )
    result = pipeline.run_detection_experiment(
        lambda obs: 0, {"size": 1}, 1, [10], [20], [], [30]
    )
    assert calls == [[10], [20], [30]]
    assert set(result["calibration_alarms_per_hour"].values()) == {20}
    assert set(result["clean_alarms_per_hour"].values()) == {30}
    assert result["seed_splits"]["clean_evaluation"] == [30]


def test_pipeline_rejects_leaked_seeds_before_simulation():
    with pytest.raises(ValueError, match="overlap"):
        pipeline.run_detection_experiment(lambda obs: 0, {}, 1, [1], [2], [], [2])
