"""Tests for deterministic diagnostics, issue detection, and severity."""

from __future__ import annotations

import json

import pytest

from data.models import MeasurementStatus, SensorObservation, SensorType
from data.scenarios.library import get_scenario, list_scenario_ids
from tools.anomaly_detection import (
    Severity,
    diagnose_observations,
    diagnose_scenario,
    max_severity,
    severity_rank,
)
from tools.sensor_diagnostics import (
    DiagnosticThresholds,
    compute_deviations,
    compute_median_distance,
    find_low_confidence,
    find_stale,
)

EXPECTED_SEVERITY = {
    "normal_agreement": Severity.NONE,
    "camera_occlusion": Severity.HIGH,
    "lidar_outlier": Severity.HIGH,
    "radar_multipath": Severity.MEDIUM,
    "timestamp_mismatch": Severity.MEDIUM,
    "sensor_disagreement": Severity.HIGH,
    "radar_dropout": Severity.MEDIUM,
}


def _o(
    sensor: SensorType,
    distance: float | None = 30.0,
    conf: float = 0.9,
    ts: float = 10.0,
    status: MeasurementStatus = MeasurementStatus.OK,
) -> SensorObservation:
    """Build an observation; MISSING status automatically drops the distance."""
    if status is MeasurementStatus.MISSING:
        return SensorObservation(sensor, "obj_1", ts, None, 0.0, status)
    return SensorObservation(sensor, "obj_1", ts, distance, conf, status)


L, C, R = SensorType.LIDAR, SensorType.CAMERA, SensorType.RADAR


# ------------------------------------------------- scenarios vs ground truth
@pytest.mark.parametrize("scenario_id", list_scenario_ids())
def test_detected_issues_match_expected(scenario_id: str) -> None:
    scenario = get_scenario(scenario_id)
    result = diagnose_scenario(scenario)
    assert set(result.issue_labels) == set(scenario.expected_issues)


@pytest.mark.parametrize("scenario_id", list_scenario_ids())
def test_scenario_severity(scenario_id: str) -> None:
    assert diagnose_scenario(get_scenario(scenario_id)).severity is EXPECTED_SEVERITY[scenario_id]


# ------------------------------------------------------ measurement functions
def test_median_ignores_missing_measurements() -> None:
    scenario = get_scenario("radar_dropout")
    assert compute_median_distance(scenario.observations) == pytest.approx(30.595)


def test_deviations_need_two_valid_readings() -> None:
    assert compute_deviations([_o(L)]) == []


def test_low_confidence_boundary_is_strict() -> None:
    assert find_low_confidence([_o(L, conf=0.6)]) == []
    assert len(find_low_confidence([_o(L, conf=0.59)])) == 1


def test_stale_boundary_is_strict() -> None:
    assert find_stale([_o(L, ts=9.5)], reference_time=10.0) == []
    assert len(find_stale([_o(L, ts=9.0)], reference_time=10.0)) == 1


# ------------------------------------------------------------- issue rules
def test_stale_reading_also_flags_timestamp_mismatch() -> None:
    result = diagnose_observations([_o(L), _o(C, ts=9.0), _o(R)], 10.0)
    assert "stale_measurement" in result.issue_labels
    assert "timestamp_mismatch" in result.issue_labels
    assert result.severity is Severity.HIGH


def test_two_valid_sensors_far_apart_is_disagreement() -> None:
    result = diagnose_observations(
        [_o(L, 30.0), _o(C, status=MeasurementStatus.MISSING), _o(R, 40.0)], 10.0
    )
    assert "sensor_disagreement" in result.issue_labels
    assert "missing_measurement" in result.issue_labels


def test_single_valid_sensor_is_high_severity() -> None:
    result = diagnose_observations(
        [_o(L), _o(C, status=MeasurementStatus.MISSING), _o(R, status=MeasurementStatus.MISSING)],
        10.0,
    )
    assert result.issue_labels == ("missing_measurement",)
    assert result.severity is Severity.HIGH


def test_empty_input_gives_no_issues() -> None:
    result = diagnose_observations([], 10.0)
    assert result.median_distance_m is None
    assert result.issues == ()
    assert result.severity is Severity.NONE


def test_custom_thresholds_change_outcome() -> None:
    scenario = get_scenario("normal_agreement")
    assert diagnose_scenario(scenario).issues == ()
    strict = DiagnosticThresholds(outlier_distance_m=0.5)
    assert "distance_outlier" in diagnose_scenario(scenario, strict).issue_labels


# ---------------------------------------------------------------- severity
def test_max_severity() -> None:
    assert max_severity([]) is Severity.NONE
    assert max_severity([Severity.LOW, Severity.HIGH, Severity.MEDIUM]) is Severity.HIGH


def test_severity_rank_is_ordered() -> None:
    ranks = [severity_rank(s) for s in (Severity.NONE, Severity.LOW, Severity.MEDIUM, Severity.HIGH)]
    assert ranks == sorted(ranks)
    assert len(set(ranks)) == 4


# ------------------------------------------------------------------- output
def test_diagnosis_is_deterministic() -> None:
    scenario = get_scenario("camera_occlusion")
    assert diagnose_scenario(scenario) == diagnose_scenario(scenario)


def test_result_is_json_serialisable() -> None:
    result = diagnose_scenario(get_scenario("camera_occlusion"))
    assert json.loads(json.dumps(result.to_dict()))["severity"] == "high"


def test_issue_description_contains_measured_values() -> None:
    result = diagnose_scenario(get_scenario("camera_occlusion"))
    outlier = next(i for i in result.issues if i.label == "distance_outlier")
    assert "23.40 m" in outlier.description