"""Issue detection and severity classification for sensor observations.

Builds on the measurement functions in sensor_diagnostics. Deterministic:
no LLM and no randomness.
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from data.models import Scenario, SensorObservation, SensorType
from tools.sensor_diagnostics import (
    DEFAULT_THRESHOLDS,
    DiagnosticThresholds,
    SensorDeviation,
    compute_deviations,
    compute_median_distance,
    find_degraded,
    find_low_confidence,
    find_missing,
    find_outlier_sensors,
    find_stale,
    timestamp_spread_s,
    valid_observations,
)


class Severity(StrEnum):
    """Diagnostic severity levels, from least to most serious."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


_SEVERITY_ORDER: tuple[Severity, ...] = (
    Severity.NONE,
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
)


def severity_rank(severity: Severity) -> int:
    """Numeric rank of a severity (higher is more serious)."""
    return _SEVERITY_ORDER.index(severity)


def max_severity(severities: Iterable[Severity]) -> Severity:
    """Return the most serious severity, or NONE for an empty collection."""
    return max(severities, key=severity_rank, default=Severity.NONE)


@dataclass(frozen=True)
class Issue:
    """One detected diagnostic issue.

    Attributes:
        label: Issue label (one of the labels in data.scenarios.library).
        severity: Severity of this issue.
        sensors: Sensors involved in the issue.
        description: Factual description including the measured values.
    """

    label: str
    severity: Severity
    sensors: tuple[SensorType, ...]
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "label": self.label,
            "severity": self.severity.value,
            "sensors": [s.value for s in self.sensors],
            "description": self.description,
        }


@dataclass(frozen=True)
class DiagnosticResult:
    """Complete deterministic diagnosis of one set of observations."""

    scenario_id: str
    reference_time: float
    median_distance_m: float | None
    timestamp_spread_s: float
    deviations: tuple[SensorDeviation, ...]
    issues: tuple[Issue, ...]
    severity: Severity

    @property
    def issue_labels(self) -> tuple[str, ...]:
        """Labels of all detected issues, in detection order."""
        return tuple(issue.label for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary representation."""
        return {
            "scenario_id": self.scenario_id,
            "reference_time": self.reference_time,
            "median_distance_m": self.median_distance_m,
            "timestamp_spread_s": self.timestamp_spread_s,
            "deviations": [
                {
                    "sensor": d.sensor.value,
                    "distance_m": d.distance_m,
                    "deviation_m": d.deviation_m,
                }
                for d in self.deviations
            ],
            "issues": [issue.to_dict() for issue in self.issues],
            "severity": self.severity.value,
        }


def _names(sensors: Iterable[SensorType]) -> str:
    """Join sensor names for use in descriptions."""
    return ", ".join(s.value for s in sensors)


def _detect_missing(observations: Sequence[SensorObservation]) -> list[Issue]:
    missing = find_missing(observations)
    if not missing:
        return []
    remaining = len(valid_observations(observations))
    severity = Severity.HIGH if remaining < 2 else Severity.MEDIUM
    sensors = tuple(o.sensor for o in missing)
    return [
        Issue(
            "missing_measurement",
            severity,
            sensors,
            f"No distance measurement from {_names(sensors)}. "
            f"{remaining} valid sensor(s) remain for cross-checking.",
        )
    ]


def _detect_degraded(observations: Sequence[SensorObservation]) -> list[Issue]:
    degraded = find_degraded(observations)
    if not degraded:
        return []
    sensors = tuple(o.sensor for o in degraded)
    return [
        Issue(
            "degraded_status",
            Severity.MEDIUM,
            sensors,
            f"{_names(sensors)} reported DEGRADED status.",
        )
    ]


def _detect_low_confidence(
    observations: Sequence[SensorObservation], thresholds: DiagnosticThresholds
) -> list[Issue]:
    low = find_low_confidence(observations, thresholds.low_confidence)
    if not low:
        return []
    detail = ", ".join(f"{o.sensor.value} {o.confidence:.2f}" for o in low)
    return [
        Issue(
            "low_confidence",
            Severity.LOW,
            tuple(o.sensor for o in low),
            f"Confidence below {thresholds.low_confidence:g}: {detail}.",
        )
    ]


def _detect_distance_issues(
    observations: Sequence[SensorObservation], thresholds: DiagnosticThresholds
) -> list[Issue]:
    valid = valid_observations(observations)
    if len(valid) < 2:
        return []
    limit = thresholds.outlier_distance_m

    if len(valid) == 2:
        distances = [o.distance_m for o in valid if o.distance_m is not None]
        gap = max(distances) - min(distances)
        if gap <= limit:
            return []
        sensors = tuple(o.sensor for o in valid)
        return [
            Issue(
                "sensor_disagreement",
                Severity.HIGH,
                sensors,
                f"Only two sensors are valid and they differ by {gap:.2f} m "
                f"(limit {limit:g} m); the faulty one cannot be identified.",
            )
        ]

    deviations = compute_deviations(observations)
    outliers = find_outlier_sensors(deviations, limit)
    if not outliers:
        return []
    median = compute_median_distance(observations)

    if len(outliers) == 1:
        d = outliers[0]
        severity = Severity.HIGH if d.abs_deviation_m > 2 * limit else Severity.MEDIUM
        return [
            Issue(
                "distance_outlier",
                severity,
                (d.sensor,),
                f"{d.sensor.value} reports {d.distance_m:.2f} m, "
                f"{d.deviation_m:+.2f} m from the median ({median:.2f} m).",
            )
        ]

    detail = ", ".join(f"{d.sensor.value} {d.deviation_m:+.2f} m" for d in outliers)
    return [
        Issue(
            "sensor_disagreement",
            Severity.HIGH,
            tuple(d.sensor for d in outliers),
            f"Multiple sensors deviate from the median ({median:.2f} m) by more "
            f"than {limit:g} m: {detail}. No single sensor can be blamed.",
        )
    ]


def _detect_timestamp_mismatch(
    observations: Sequence[SensorObservation], thresholds: DiagnosticThresholds
) -> list[Issue]:
    spread = timestamp_spread_s(observations)
    if spread <= thresholds.sync_tolerance_s:
        return []
    valid = valid_observations(observations)
    median_t = statistics.median(o.timestamp for o in valid)
    offenders = tuple(
        o.sensor for o in valid if abs(o.timestamp - median_t) > thresholds.sync_tolerance_s
    ) or tuple(o.sensor for o in valid)
    return [
        Issue(
            "timestamp_mismatch",
            Severity.MEDIUM,
            offenders,
            f"Timestamps differ by {spread:.3f} s across sensors "
            f"(tolerance {thresholds.sync_tolerance_s:g} s); "
            f"out-of-sync: {_names(offenders)}.",
        )
    ]


def _detect_stale(
    observations: Sequence[SensorObservation],
    reference_time: float,
    thresholds: DiagnosticThresholds,
) -> list[Issue]:
    stale = find_stale(observations, reference_time, thresholds.stale_after_s)
    if not stale:
        return []
    detail = ", ".join(f"{o.sensor.value} {reference_time - o.timestamp:.2f} s old" for o in stale)
    return [
        Issue(
            "stale_measurement",
            Severity.HIGH,
            tuple(o.sensor for o in stale),
            f"Measurements older than {thresholds.stale_after_s:g} s: {detail}.",
        )
    ]


def diagnose_observations(
    observations: Sequence[SensorObservation],
    reference_time: float,
    thresholds: DiagnosticThresholds = DEFAULT_THRESHOLDS,
    scenario_id: str = "custom",
) -> DiagnosticResult:
    """Run all deterministic checks and return a structured result."""
    issues: list[Issue] = [
        *_detect_missing(observations),
        *_detect_degraded(observations),
        *_detect_low_confidence(observations, thresholds),
        *_detect_distance_issues(observations, thresholds),
        *_detect_timestamp_mismatch(observations, thresholds),
        *_detect_stale(observations, reference_time, thresholds),
    ]
    return DiagnosticResult(
        scenario_id=scenario_id,
        reference_time=reference_time,
        median_distance_m=compute_median_distance(observations),
        timestamp_spread_s=timestamp_spread_s(observations),
        deviations=tuple(compute_deviations(observations)),
        issues=tuple(issues),
        severity=max_severity(issue.severity for issue in issues),
    )


def diagnose_scenario(
    scenario: Scenario, thresholds: DiagnosticThresholds = DEFAULT_THRESHOLDS
) -> DiagnosticResult:
    """Diagnose a Scenario using its own reference time."""
    return diagnose_observations(
        scenario.observations,
        scenario.reference_time,
        thresholds,
        scenario_id=scenario.scenario_id,
    )