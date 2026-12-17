"""Deterministic measurement analysis for sensor observations.

Everything here is plain Python: no LLM, no randomness.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from data.models import MeasurementStatus, SensorObservation, SensorType


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Tunable limits used by the diagnostic functions.

    Attributes:
        outlier_distance_m: Deviation from the median above which a distance
            estimate is considered an outlier.
        low_confidence: Confidence values below this are flagged.
        sync_tolerance_s: Maximum acceptable timestamp spread between sensors.
        stale_after_s: Readings older than this (vs. reference time) are stale.
    """

    outlier_distance_m: float = 3.0
    low_confidence: float = 0.6
    sync_tolerance_s: float = 0.1
    stale_after_s: float = 0.5


DEFAULT_THRESHOLDS = DiagnosticThresholds()


@dataclass(frozen=True)
class SensorDeviation:
    """How far one sensor's distance is from the median of all valid sensors."""

    sensor: SensorType
    distance_m: float
    deviation_m: float  # signed: distance minus median

    @property
    def abs_deviation_m(self) -> float:
        """Absolute deviation in metres."""
        return abs(self.deviation_m)


def valid_observations(observations: Sequence[SensorObservation]) -> list[SensorObservation]:
    """Return observations that actually carry a distance measurement."""
    return [
        o for o in observations
        if o.status is not MeasurementStatus.MISSING and o.distance_m is not None
    ]


def compute_median_distance(observations: Sequence[SensorObservation]) -> float | None:
    """Median distance of valid observations, or None if there are none."""
    distances = [o.distance_m for o in valid_observations(observations) if o.distance_m is not None]
    return round(statistics.median(distances), 3) if distances else None


def compute_deviations(observations: Sequence[SensorObservation]) -> list[SensorDeviation]:
    """Compute each valid sensor's signed deviation from the median distance.

    Returns an empty list when fewer than two valid distances exist, because a
    single reading cannot be cross-checked against anything.
    """
    valid = valid_observations(observations)
    if len(valid) < 2:
        return []
    distances = [o.distance_m for o in valid if o.distance_m is not None]
    median = statistics.median(distances)
    return [
        SensorDeviation(o.sensor, o.distance_m, round(o.distance_m - median, 3))
        for o in valid
        if o.distance_m is not None
    ]


def find_outlier_sensors(
    deviations: Sequence[SensorDeviation],
    threshold_m: float = DEFAULT_THRESHOLDS.outlier_distance_m,
) -> list[SensorDeviation]:
    """Return deviations whose absolute value exceeds the threshold."""
    return [d for d in deviations if d.abs_deviation_m > threshold_m]


def find_low_confidence(
    observations: Sequence[SensorObservation],
    threshold: float = DEFAULT_THRESHOLDS.low_confidence,
) -> list[SensorObservation]:
    """Return valid observations whose confidence is below the threshold."""
    return [o for o in valid_observations(observations) if o.confidence < threshold]


def find_degraded(observations: Sequence[SensorObservation]) -> list[SensorObservation]:
    """Return observations whose sensor reported DEGRADED status."""
    return [o for o in observations if o.status is MeasurementStatus.DEGRADED]


def find_missing(observations: Sequence[SensorObservation]) -> list[SensorObservation]:
    """Return observations that delivered no measurement."""
    return [o for o in observations if o.status is MeasurementStatus.MISSING]


def timestamp_spread_s(observations: Sequence[SensorObservation]) -> float:
    """Largest timestamp difference between valid observations, in seconds."""
    times = [o.timestamp for o in valid_observations(observations)]
    return round(max(times) - min(times), 3) if len(times) >= 2 else 0.0


def find_stale(
    observations: Sequence[SensorObservation],
    reference_time: float,
    stale_after_s: float = DEFAULT_THRESHOLDS.stale_after_s,
) -> list[SensorObservation]:
    """Return valid observations older than the staleness limit."""
    return [
        o for o in valid_observations(observations)
        if reference_time - o.timestamp > stale_after_s
    ]