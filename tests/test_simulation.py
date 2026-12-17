"""Tests for sensor data models, simulators, and the scenario library."""

from __future__ import annotations

import statistics

import pytest

from data.models import MeasurementStatus, Scenario, SensorObservation, SensorType
from data.scenarios.library import (
    ISSUE_LABELS,
    REFERENCE_TIME_S,
    TRUE_DISTANCE_M,
    build_all_scenarios,
    get_scenario,
    list_scenario_ids,
)
from data.simulators import create_default_simulators


# ---------------------------------------------------------------- models
def _obs(**overrides: object) -> SensorObservation:
    base: dict[str, object] = {
        "sensor": SensorType.LIDAR,
        "object_id": "obj_1",
        "timestamp": 10.0,
        "distance_m": 25.0,
        "confidence": 0.9,
        "status": MeasurementStatus.OK,
    }
    base.update(overrides)
    return SensorObservation(**base)  # type: ignore[arg-type]


def test_valid_observation_roundtrip() -> None:
    obs = _obs()
    assert SensorObservation.from_dict(obs.to_dict()) == obs


@pytest.mark.parametrize(
    "overrides",
    [
        {"confidence": 1.7},
        {"confidence": -0.1},
        {"timestamp": -1.0},
        {"distance_m": -5.0},
        {"object_id": ""},
        {"distance_m": None},  # None only allowed with MISSING status
        {"status": MeasurementStatus.MISSING},  # MISSING requires distance None
    ],
)
def test_invalid_observations_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _obs(**overrides)


def test_missing_observation_is_valid() -> None:
    obs = _obs(distance_m=None, confidence=0.0, status=MeasurementStatus.MISSING)
    assert obs.distance_m is None


def test_from_dict_reports_missing_field() -> None:
    with pytest.raises(ValueError, match="Missing required"):
        SensorObservation.from_dict({"sensor": "lidar"})


def test_from_dict_rejects_unknown_sensor() -> None:
    data = _obs().to_dict()
    data["sensor"] = "sonar"
    with pytest.raises(ValueError):
        SensorObservation.from_dict(data)


# ------------------------------------------------------------ simulators
def test_noise_levels_match_profiles() -> None:
    sims = create_default_simulators(seed=42)
    expected_std = {SensorType.LIDAR: 0.05, SensorType.CAMERA: 0.8, SensorType.RADAR: 0.3}
    for sensor, sim in sims.items():
        values = [sim.observe("obj_1", 30.0, 10.0).distance_m for _ in range(2000)]
        assert statistics.mean(values) == pytest.approx(30.0, abs=0.1)
        assert statistics.stdev(values) == pytest.approx(expected_std[sensor], rel=0.15)


def test_bias_fault_shifts_distance() -> None:
    sim = create_default_simulators(seed=1)[SensorType.LIDAR]
    obs = sim.observe("obj_1", 30.0, 10.0, bias_m=15.0)
    assert obs.distance_m == pytest.approx(45.0, abs=0.5)


def test_time_offset_shifts_timestamp() -> None:
    sim = create_default_simulators(seed=1)[SensorType.CAMERA]
    assert sim.observe("obj_1", 30.0, 10.0, time_offset_s=-0.35).timestamp == pytest.approx(9.65)


def test_missing_status_yields_missing_observation() -> None:
    sim = create_default_simulators(seed=1)[SensorType.RADAR]
    obs = sim.observe("obj_1", 30.0, 10.0, status=MeasurementStatus.MISSING)
    assert obs.status is MeasurementStatus.MISSING
    assert obs.distance_m is None


def test_same_seed_is_reproducible() -> None:
    a = create_default_simulators(seed=7)[SensorType.CAMERA].observe("obj_1", 30.0, 10.0)
    b = create_default_simulators(seed=7)[SensorType.CAMERA].observe("obj_1", 30.0, 10.0)
    assert a == b


# -------------------------------------------------------------- scenarios
def test_all_expected_scenarios_exist() -> None:
    assert set(list_scenario_ids()) == {
        "normal_agreement",
        "camera_occlusion",
        "lidar_outlier",
        "radar_multipath",
        "timestamp_mismatch",
        "sensor_disagreement",
        "radar_dropout",
    }


def test_unknown_scenario_raises_keyerror() -> None:
    with pytest.raises(KeyError):
        get_scenario("does_not_exist")


def test_scenarios_are_reproducible() -> None:
    assert build_all_scenarios(42) == build_all_scenarios(42)


def test_scenarios_roundtrip_through_dict() -> None:
    for scenario in build_all_scenarios(42).values():
        assert Scenario.from_dict(scenario.to_dict()) == scenario


def test_every_scenario_has_one_observation_per_sensor() -> None:
    for scenario in build_all_scenarios(42).values():
        assert {o.sensor for o in scenario.observations} == set(SensorType)


def test_expected_issue_labels_are_known() -> None:
    for scenario in build_all_scenarios(42).values():
        assert set(scenario.expected_issues) <= set(ISSUE_LABELS)


def test_normal_scenario_is_within_noise() -> None:
    scenario = get_scenario("normal_agreement")
    assert scenario.expected_issues == ()
    for obs in scenario.observations:
        assert obs.distance_m is not None
        assert abs(obs.distance_m - TRUE_DISTANCE_M) < 3.0


@pytest.mark.parametrize(
    ("scenario_id", "sensor"),
    [
        ("camera_occlusion", SensorType.CAMERA),
        ("lidar_outlier", SensorType.LIDAR),
        ("radar_multipath", SensorType.RADAR),
    ],
)
def test_outlier_faults_exceed_detection_threshold(scenario_id: str, sensor: SensorType) -> None:
    """The faulty sensor must deviate from the median by clearly more than 3 m."""
    scenario = get_scenario(scenario_id)
    distances = [o.distance_m for o in scenario.observations if o.distance_m is not None]
    median = statistics.median(distances)
    faulty = next(o for o in scenario.observations if o.sensor is sensor)
    assert faulty.distance_m is not None
    assert abs(faulty.distance_m - median) > 4.0


def test_sensor_disagreement_has_two_deviating_sensors() -> None:
    scenario = get_scenario("sensor_disagreement")
    distances = [o.distance_m for o in scenario.observations if o.distance_m is not None]
    median = statistics.median(distances)
    deviating = [d for d in distances if abs(d - median) > 3.0]
    assert len(deviating) == 2


def test_timestamp_mismatch_exceeds_sync_tolerance() -> None:
    scenario = get_scenario("timestamp_mismatch")
    times = [o.timestamp for o in scenario.observations]
    assert max(times) - min(times) > 0.1
    assert scenario.reference_time - min(times) < 0.5  # mismatched, but not stale


def test_radar_dropout_has_missing_measurement() -> None:
    scenario = get_scenario("radar_dropout")
    radar = next(o for o in scenario.observations if o.sensor is SensorType.RADAR)
    assert radar.status is MeasurementStatus.MISSING
    assert scenario.reference_time == REFERENCE_TIME_S