"""Noise models for simulated LiDAR, camera, and radar sensors."""

from __future__ import annotations

import random
from dataclasses import dataclass

from data.models import MeasurementStatus, SensorObservation, SensorType


@dataclass(frozen=True)
class SensorProfile:
    """Typical measurement characteristics of one sensor type.

    Attributes:
        sensor: The sensor type this profile describes.
        noise_std_m: Standard deviation of Gaussian distance noise, in metres.
        base_confidence: Typical confidence reported under normal conditions.
        confidence_jitter: Half-width of the uniform confidence variation.
    """

    sensor: SensorType
    noise_std_m: float
    base_confidence: float
    confidence_jitter: float


DEFAULT_PROFILES: dict[SensorType, SensorProfile] = {
    SensorType.LIDAR: SensorProfile(SensorType.LIDAR, 0.05, 0.95, 0.02),
    SensorType.CAMERA: SensorProfile(SensorType.CAMERA, 0.80, 0.85, 0.05),
    SensorType.RADAR: SensorProfile(SensorType.RADAR, 0.30, 0.90, 0.03),
}


def _clamp(value: float, low: float, high: float) -> float:
    """Restrict a value to the inclusive range [low, high]."""
    return max(low, min(high, value))


class SensorSimulator:
    """Generates noisy, optionally faulty observations for one sensor."""

    def __init__(self, profile: SensorProfile, seed: int | None = None) -> None:
        """Create a simulator with its own reproducible random generator."""
        self.profile = profile
        self._rng = random.Random(seed)

    @property
    def sensor(self) -> SensorType:
        """The sensor type this simulator represents."""
        return self.profile.sensor

    def observe(
        self,
        object_id: str,
        true_distance_m: float,
        timestamp: float,
        *,
        bias_m: float = 0.0,
        noise_scale: float = 1.0,
        confidence_override: float | None = None,
        status: MeasurementStatus = MeasurementStatus.OK,
        time_offset_s: float = 0.0,
    ) -> SensorObservation:
        """Simulate one observation of an object.

        Args:
            object_id: Identifier of the observed object.
            true_distance_m: Ground-truth distance in metres.
            timestamp: Nominal measurement time in seconds.
            bias_m: Constant error added to the distance (fault injection).
            noise_scale: Multiplier on the sensor's normal noise level.
            confidence_override: Fixed confidence instead of the normal value.
            status: Status to report for this measurement.
            time_offset_s: Shift applied to the timestamp (positive = late).

        Returns:
            A validated SensorObservation.
        """
        if status is MeasurementStatus.MISSING:
            return self.observe_missing(object_id, timestamp + time_offset_s)

        noise = self._rng.gauss(0.0, self.profile.noise_std_m * noise_scale)
        distance = max(0.0, true_distance_m + bias_m + noise)

        if confidence_override is not None:
            confidence = confidence_override
        else:
            jitter = self._rng.uniform(
                -self.profile.confidence_jitter, self.profile.confidence_jitter
            )
            confidence = _clamp(self.profile.base_confidence + jitter, 0.0, 1.0)

        return SensorObservation(
            sensor=self.sensor,
            object_id=object_id,
            timestamp=round(max(0.0, timestamp + time_offset_s), 3),
            distance_m=round(distance, 2),
            confidence=round(confidence, 2),
            status=status,
        )

    def observe_missing(self, object_id: str, timestamp: float) -> SensorObservation:
        """Return an observation representing a dropped measurement."""
        return SensorObservation(
            sensor=self.sensor,
            object_id=object_id,
            timestamp=round(max(0.0, timestamp), 3),
            distance_m=None,
            confidence=0.0,
            status=MeasurementStatus.MISSING,
        )


def create_default_simulators(seed: int | None = 42) -> dict[SensorType, SensorSimulator]:
    """Create one simulator per sensor type with independent random streams.

    Args:
        seed: Base seed. Each sensor gets a different derived seed so their
            noise is independent but the whole set is reproducible. Use None
            for non-reproducible randomness.
    """
    simulators: dict[SensorType, SensorSimulator] = {}
    for index, (sensor, profile) in enumerate(DEFAULT_PROFILES.items()):
        sensor_seed = None if seed is None else seed + index
        simulators[sensor] = SensorSimulator(profile, seed=sensor_seed)
    return simulators