"""Tests for input validation of user-supplied sensor data."""

from __future__ import annotations

import pytest

from data.models import SensorObservation, SensorType
from data.scenarios.library import build_all_scenarios, get_scenario
from tools.data_validation import (
    InvalidInputError,
    ValidationResult,
    validate_observation_dicts,
    validate_observations,
    validate_scenario_dict,
)

L, C, R = SensorType.LIDAR, SensorType.CAMERA, SensorType.RADAR


def _o(
    sensor: SensorType,
    object_id: str = "obj_1",
    ts: float = 10.0,
    dist: float = 30.0,
    conf: float = 0.9,
) -> SensorObservation:
    return SensorObservation(sensor, object_id, ts, dist, conf)


def _raw(sensor: str = "lidar") -> dict[str, object]:
    return {
        "sensor": sensor,
        "object_id": "a",
        "timestamp": 10,
        "distance_m": 20,
        "confidence": 0.9,
    }


# ----------------------------------------------------------- raw dictionaries
def test_good_dicts_parse_and_validate() -> None:
    parsed, result = validate_observation_dicts([_raw("lidar"), _raw("camera"), _raw("radar")], 10.0)
    assert result.is_valid
    assert len(parsed) == 3


def test_all_parse_errors_reported_together() -> None:
    bad_sensor = _raw("sonar")
    missing_field = _raw("radar")
    del missing_field["confidence"]
    _, result = validate_observation_dicts([_raw("lidar"), bad_sensor, missing_field], 10.0)
    assert not result.is_valid
    assert len(result.errors) == 2
    assert "sonar" in result.errors[0]
    assert "confidence" in result.errors[1]


def test_non_mapping_entry_is_reported() -> None:
    _, result = validate_observation_dicts(["oops"], 10.0)  # type: ignore[list-item]
    assert not result.is_valid
    assert "expected an object" in result.errors[0]


# --------------------------------------------------------- semantic checks
@pytest.mark.parametrize(
    "overrides",
    [
        {"dist": float("nan")},
        {"dist": float("inf")},
        {"ts": float("inf")},
    ],
)
def test_non_finite_values_rejected(overrides: dict[str, float]) -> None:
    result = validate_observations([_o(L, **overrides), _o(R)], 10.0)
    assert not result.is_valid
    assert any("non-finite" in e for e in result.errors)


def test_multiple_objects_rejected() -> None:
    result = validate_observations([_o(L, "a"), _o(R, "b")], 10.0)
    assert any("multiple objects" in e for e in result.errors)


def test_duplicate_sensor_observation_rejected() -> None:
    result = validate_observations([_o(L), _o(L), _o(R)], 10.0)
    assert any("Duplicate" in e for e in result.errors)


def test_timestamp_after_reference_rejected() -> None:
    result = validate_observations([_o(L, ts=10.5), _o(R)], 10.0)
    assert any("after reference time" in e for e in result.errors)


@pytest.mark.parametrize("reference_time", [-1.0, float("nan")])
def test_bad_reference_time_rejected(reference_time: float) -> None:
    result = validate_observations([_o(L), _o(R)], reference_time)
    assert any("Reference time" in e for e in result.errors)


def test_empty_observations_rejected() -> None:
    result = validate_observations([], 10.0)
    assert result.errors == ("No observations provided.",)


def test_missing_sensor_is_a_warning_not_an_error() -> None:
    result = validate_observations([_o(L), _o(R)], 10.0)
    assert result.is_valid
    assert "No observation from camera." in result.warnings


def test_single_valid_measurement_warns() -> None:
    result = validate_observations([_o(L)], 10.0)
    assert result.is_valid
    assert any("Fewer than two" in w for w in result.warnings)


def test_raise_if_invalid() -> None:
    with pytest.raises(InvalidInputError):
        validate_observations([], 10.0).raise_if_invalid()
    ValidationResult().raise_if_invalid()  # no errors: must not raise


# ------------------------------------------------------------- scenario dicts
def test_all_builtin_scenarios_validate() -> None:
    for scenario in build_all_scenarios(42).values():
        _, result = validate_scenario_dict(scenario.to_dict())
        assert result.is_valid
        assert result.warnings == ()


def test_valid_scenario_dict_returns_equal_scenario() -> None:
    original = get_scenario("camera_occlusion")
    scenario, result = validate_scenario_dict(original.to_dict())
    assert result.is_valid
    assert scenario == original


def test_scenario_missing_fields() -> None:
    scenario, result = validate_scenario_dict({"scenario_id": "x"})
    assert scenario is None
    assert "missing required" in result.errors[0]


def test_scenario_unknown_expected_label() -> None:
    data = get_scenario("normal_agreement").to_dict()
    data["expected_issues"] = ["bogus"]
    _, result = validate_scenario_dict(data)
    assert any("Unknown expected_issues" in e for e in result.errors)


def test_scenario_not_a_mapping() -> None:
    scenario, result = validate_scenario_dict("x")  # type: ignore[arg-type]
    assert scenario is None
    assert not result.is_valid


def test_scenario_with_invalid_observation() -> None:
    data = get_scenario("normal_agreement").to_dict()
    data["observations"][0]["confidence"] = 5.0
    scenario, result = validate_scenario_dict(data)
    assert scenario is None
    assert "Invalid scenario" in result.errors[0]