"""Validation of user-supplied sensor data before diagnosis.

Returns structured results instead of raising, so the dashboard can show
every problem at once.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from data.models import MeasurementStatus, Scenario, SensorObservation, SensorType
from data.scenarios.library import ISSUE_LABELS


class InvalidInputError(ValueError):
    """Raised by ValidationResult.raise_if_invalid when errors exist."""


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of validating sensor data.

    Attributes:
        errors: Problems that make the data unsafe to diagnose.
        warnings: Limitations that do not block diagnosis.
    """

    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        """True when no errors were found."""
        return not self.errors

    def raise_if_invalid(self) -> None:
        """Raise InvalidInputError listing all errors, if there are any."""
        if self.errors:
            raise InvalidInputError("; ".join(self.errors))


def validate_observations(
    observations: Sequence[SensorObservation], reference_time: float
) -> ValidationResult:
    """Check the meaning of already-parsed observations."""
    errors: list[str] = []
    warnings: list[str] = []

    if not observations:
        return ValidationResult(errors=("No observations provided.",))

    if not math.isfinite(reference_time) or reference_time < 0:
        errors.append(f"Reference time must be a finite number >= 0, got {reference_time}.")

    for obs in observations:
        for name in ("timestamp", "distance_m", "confidence"):
            value = getattr(obs, name)
            if value is not None and not math.isfinite(value):
                errors.append(f"{obs.sensor.value}: non-finite value in {name}.")

    object_ids = {o.object_id for o in observations}
    if len(object_ids) > 1:
        errors.append(
            f"Observations refer to multiple objects ({', '.join(sorted(object_ids))}); "
            "cross-checking requires a single object."
        )

    counts = Counter((o.sensor, o.object_id) for o in observations)
    for (sensor, object_id), n in counts.items():
        if n > 1:
            errors.append(f"Duplicate observation for sensor {sensor.value} on object {object_id}.")

    if math.isfinite(reference_time):
        for obs in observations:
            if math.isfinite(obs.timestamp) and obs.timestamp > reference_time:
                errors.append(
                    f"{obs.sensor.value}: timestamp {obs.timestamp:g} is after "
                    f"reference time {reference_time:g}."
                )

    present = {o.sensor for o in observations}
    for sensor in SensorType:
        if sensor not in present:
            warnings.append(f"No observation from {sensor.value}.")

    usable = [
        o for o in observations
        if o.status is not MeasurementStatus.MISSING and o.distance_m is not None
    ]
    if len(usable) < 2:
        warnings.append("Fewer than two valid measurements; cross-checking is not possible.")

    return ValidationResult(tuple(errors), tuple(warnings))


def validate_observation_dicts(
    raw_observations: Sequence[Mapping[str, Any]], reference_time: float
) -> tuple[list[SensorObservation], ValidationResult]:
    """Parse raw dictionaries into observations and validate them.

    Returns the successfully parsed observations plus a ValidationResult.
    If any dictionary fails to parse, only the parsing errors are reported.
    """
    parsed: list[SensorObservation] = []
    parse_errors: list[str] = []
    for index, raw in enumerate(raw_observations):
        if not isinstance(raw, Mapping):
            parse_errors.append(f"Observation {index}: expected an object, got {type(raw).__name__}")
            continue
        try:
            parsed.append(SensorObservation.from_dict(dict(raw)))
        except (ValueError, TypeError) as exc:
            parse_errors.append(f"Observation {index}: {exc}")

    if parse_errors:
        return parsed, ValidationResult(errors=tuple(parse_errors))
    return parsed, validate_observations(parsed, reference_time)


def validate_scenario_dict(data: Mapping[str, Any]) -> tuple[Scenario | None, ValidationResult]:
    """Parse and validate a scenario dictionary (e.g. loaded from JSON).

    Returns (scenario, result); scenario is None if it could not be parsed.
    """
    if not isinstance(data, Mapping):
        return None, ValidationResult(errors=("Scenario must be an object.",))

    required = ("scenario_id", "name", "description", "reference_time", "observations")
    missing = [key for key in required if key not in data]
    if missing:
        return None, ValidationResult(
            errors=(f"Scenario is missing required field(s): {', '.join(missing)}",)
        )

    try:
        scenario = Scenario.from_dict(dict(data))
    except (KeyError, ValueError, TypeError) as exc:
        return None, ValidationResult(errors=(f"Invalid scenario: {exc}",))

    errors: list[str] = []
    unknown = [label for label in scenario.expected_issues if label not in ISSUE_LABELS]
    if unknown:
        errors.append(f"Unknown expected_issues label(s): {', '.join(unknown)}")

    semantic = validate_observations(scenario.observations, scenario.reference_time)
    return scenario, ValidationResult(
        errors=tuple(errors) + semantic.errors, warnings=semantic.warnings
    )