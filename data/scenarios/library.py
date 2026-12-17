"""Reusable simulated diagnostic scenarios for SensorFusion AI."""

from __future__ import annotations

from collections.abc import Callable

from data.models import MeasurementStatus, Scenario, SensorObservation, SensorType
from data.simulators import create_default_simulators

OBJECT_ID = "obj_1"
TRUE_DISTANCE_M = 30.0
REFERENCE_TIME_S = 10.0

ISSUE_LABELS: tuple[str, ...] = (
    "low_confidence",
    "degraded_status",
    "distance_outlier",
    "sensor_disagreement",
    "timestamp_mismatch",
    "stale_measurement",
    "missing_measurement",
)

FaultMap = dict[SensorType, dict[str, object]]


def _observations(seed: int | None, faults: FaultMap | None = None) -> tuple[SensorObservation, ...]:
    """Simulate one observation per sensor, applying optional per-sensor faults."""
    faults = faults or {}
    simulators = create_default_simulators(seed)
    return tuple(
        simulators[sensor].observe(
            OBJECT_ID, TRUE_DISTANCE_M, REFERENCE_TIME_S, **faults.get(sensor, {})
        )
        for sensor in SensorType
    )


def _normal_agreement(seed: int | None) -> Scenario:
    return Scenario(
        scenario_id="normal_agreement",
        name="Normal sensor agreement",
        description="LiDAR, camera, and radar agree on the object distance within normal noise.",
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed),
        expected_issues=(),
    )


def _camera_occlusion(seed: int | None) -> Scenario:
    faults: FaultMap = {
        SensorType.CAMERA: {
            "bias_m": -9.0,
            "noise_scale": 2.0,
            "confidence_override": 0.35,
            "status": MeasurementStatus.DEGRADED,
        }
    }
    return Scenario(
        scenario_id="camera_occlusion",
        name="Camera occlusion / low confidence",
        description=(
            "The camera view is partly occluded: it reports DEGRADED status, low confidence, "
            "and an unreliable distance estimate that is too short."
        ),
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("low_confidence", "degraded_status", "distance_outlier"),
    )


def _lidar_outlier(seed: int | None) -> Scenario:
    faults: FaultMap = {SensorType.LIDAR: {"bias_m": 12.0}}
    return Scenario(
        scenario_id="lidar_outlier",
        name="LiDAR distance outlier",
        description=(
            "LiDAR reports a distance far from the camera and radar while still claiming "
            "high confidence, as with a spurious return."
        ),
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("distance_outlier",),
    )


def _radar_multipath(seed: int | None) -> Scenario:
    faults: FaultMap = {SensorType.RADAR: {"bias_m": 7.0, "confidence_override": 0.55}}
    return Scenario(
        scenario_id="radar_multipath",
        name="Radar multipath interference",
        description=(
            "Radar reflections bounce off nearby surfaces, producing a ghost target that "
            "appears too far away, with reduced confidence."
        ),
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("distance_outlier", "low_confidence"),
    )


def _timestamp_mismatch(seed: int | None) -> Scenario:
    faults: FaultMap = {SensorType.CAMERA: {"time_offset_s": -0.35}}
    return Scenario(
        scenario_id="timestamp_mismatch",
        name="Timestamp mismatch",
        description=(
            "Distances agree, but the camera frame is 0.35 s older than the LiDAR and radar "
            "data, indicating a synchronization problem."
        ),
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("timestamp_mismatch",),
    )


def _sensor_disagreement(seed: int | None) -> Scenario:
    faults: FaultMap = {
        SensorType.CAMERA: {"bias_m": -5.0},
        SensorType.RADAR: {"bias_m": 5.0},
    }
    return Scenario(
        scenario_id="sensor_disagreement",
        name="Sensor disagreement",
        description=(
            "All three sensors report healthy status and good confidence but give clearly "
            "different distances, so no single sensor can be blamed."
        ),
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("sensor_disagreement",),
    )


def _radar_dropout(seed: int | None) -> Scenario:
    faults: FaultMap = {SensorType.RADAR: {"status": MeasurementStatus.MISSING}}
    return Scenario(
        scenario_id="radar_dropout",
        name="Radar dropout (missing measurement)",
        description="Radar delivers no distance for the tracked object; LiDAR and camera agree.",
        reference_time=REFERENCE_TIME_S,
        observations=_observations(seed, faults),
        expected_issues=("missing_measurement",),
    )


_BUILDERS: dict[str, Callable[[int | None], Scenario]] = {
    "normal_agreement": _normal_agreement,
    "camera_occlusion": _camera_occlusion,
    "lidar_outlier": _lidar_outlier,
    "radar_multipath": _radar_multipath,
    "timestamp_mismatch": _timestamp_mismatch,
    "sensor_disagreement": _sensor_disagreement,
    "radar_dropout": _radar_dropout,
}


def list_scenario_ids() -> list[str]:
    """Return the IDs of all available scenarios."""
    return list(_BUILDERS)


def get_scenario(scenario_id: str, seed: int | None = 42) -> Scenario:
    """Build one scenario by ID.

    Raises:
        KeyError: If the scenario ID is unknown.
    """
    try:
        builder = _BUILDERS[scenario_id]
    except KeyError as exc:
        raise KeyError(f"Unknown scenario {scenario_id!r}. Available: {list_scenario_ids()}") from exc
    return builder(seed)


def build_all_scenarios(seed: int | None = 42) -> dict[str, Scenario]:
    """Build every scenario, keyed by scenario ID."""
    return {scenario_id: builder(seed) for scenario_id, builder in _BUILDERS.items()}