"""Data models for simulated sensor observations and scenarios."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class SensorType(StrEnum):
    """Supported autonomous vehicle sensor types."""

    LIDAR = "lidar"
    CAMERA = "camera"
    RADAR = "radar"


class MeasurementStatus(StrEnum):
    """Health status reported by the sensor for a single measurement."""

    OK = "ok"
    DEGRADED = "degraded"
    MISSING = "missing"


@dataclass(frozen=True)
class SensorObservation:
    """A single distance observation of one object by one sensor.

    Attributes:
        sensor: Which sensor produced the reading.
        object_id: Identifier of the tracked object (e.g. "obj_1").
        timestamp: Measurement time in seconds.
        distance_m: Estimated distance in metres, or None if no measurement.
        confidence: Sensor-reported confidence in the range [0.0, 1.0].
        status: Sensor-reported measurement status.
    """

    sensor: SensorType
    object_id: str
    timestamp: float
    distance_m: float | None
    confidence: float
    status: MeasurementStatus = MeasurementStatus.OK

    def __post_init__(self) -> None:
        """Validate field values so invalid observations cannot exist."""
        if not self.object_id:
            raise ValueError("object_id must be a non-empty string")
        if self.timestamp < 0:
            raise ValueError(f"timestamp must be >= 0, got {self.timestamp}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")
        if self.distance_m is not None and self.distance_m < 0:
            raise ValueError(f"distance_m must be >= 0, got {self.distance_m}")
        if self.status is MeasurementStatus.MISSING and self.distance_m is not None:
            raise ValueError("a MISSING observation must have distance_m=None")
        if self.status is not MeasurementStatus.MISSING and self.distance_m is None:
            raise ValueError("distance_m=None is only allowed for MISSING observations")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "sensor": self.sensor.value,
            "object_id": self.object_id,
            "timestamp": self.timestamp,
            "distance_m": self.distance_m,
            "confidence": self.confidence,
            "status": self.status.value,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SensorObservation:
        """Build an observation from a dictionary, validating enum values."""
        try:
            return cls(
                sensor=SensorType(data["sensor"]),
                object_id=str(data["object_id"]),
                timestamp=float(data["timestamp"]),
                distance_m=None if data["distance_m"] is None else float(data["distance_m"]),
                confidence=float(data["confidence"]),
                status=MeasurementStatus(data.get("status", "ok")),
            )
        except KeyError as exc:
            raise ValueError(f"Missing required observation field: {exc}") from exc


@dataclass(frozen=True)
class Scenario:
    """A named set of simultaneous sensor observations for diagnosis.

    Attributes:
        scenario_id: Short unique key (e.g. "camera_occlusion").
        name: Human-readable title.
        description: What the scenario simulates.
        reference_time: The "current" time in seconds, used to detect stale data.
        observations: All sensor observations in the scenario.
        expected_issues: Ground-truth issue labels, used to test the diagnostics.
    """

    scenario_id: str
    name: str
    description: str
    reference_time: float
    observations: tuple[SensorObservation, ...] = field(default_factory=tuple)
    expected_issues: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "scenario_id": self.scenario_id,
            "name": self.name,
            "description": self.description,
            "reference_time": self.reference_time,
            "observations": [obs.to_dict() for obs in self.observations],
            "expected_issues": list(self.expected_issues),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Scenario:
        """Build a scenario from a dictionary."""
        return cls(
            scenario_id=data["scenario_id"],
            name=data["name"],
            description=data["description"],
            reference_time=float(data["reference_time"]),
            observations=tuple(SensorObservation.from_dict(o) for o in data["observations"]),
            expected_issues=tuple(data.get("expected_issues", [])),
        )