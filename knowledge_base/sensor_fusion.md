# Sensor Fusion Principles

## Purpose of sensor fusion

Sensor fusion combines measurements from multiple sensors to produce an estimate of the environment that is more accurate and more reliable than any single sensor provides. The benefits are redundancy, so one sensor can fail without losing the whole picture, and complementarity, so each sensor covers the weaknesses of the others. Fusion only works well when the inputs are consistent in space and time, which is why calibration and synchronization are as important as the fusion algorithm itself.

## Fusion levels

Fusion can happen at different stages. Low-level fusion combines raw data, such as projecting LiDAR points onto camera images. Feature-level fusion combines intermediate features extracted from each sensor. Object-level, or late, fusion combines the final detections and distance estimates from each sensor, which is the level this project simulates. Late fusion is simple and modular, and it makes cross-checking of per-sensor distance estimates straightforward, but it discards raw detail that could help resolve disagreements.

## Cross-checking distance estimates

A common consistency check compares the distance each sensor reports for the same object. Using the median of the valid estimates as a reference is robust, because one faulty sensor cannot drag the median toward itself the way it can drag a mean. A sensor whose estimate deviates from the median by more than an expected tolerance is a candidate outlier. If exactly one sensor deviates while the others agree, that sensor is the likely culprit. If several sensors deviate in different directions, the disagreement cannot be attributed to one sensor and may indicate a shared cause such as calibration error or a tracking association mistake. With only two valid sensors, no median can show which one is wrong.

## Spatial calibration

Extrinsic calibration defines the position and orientation of each sensor relative to the vehicle or to the other sensors. Intrinsic calibration describes each sensor's internal parameters, such as camera focal length and lens distortion. Even a small extrinsic error, such as a rotation of a fraction of a degree, produces a distance and position error that grows with range. Vibration, temperature changes, minor collisions, and mounting wear can make calibration drift over time. Drift often appears as a consistent offset between two sensors that stays similar across many frames.

## Temporal synchronization

Sensors sample at different rates and with different latencies, so each measurement must carry an accurate timestamp, and the system must align measurements to a common time before comparing them. If timestamps are not synchronized, a moving object appears at different positions in different sensors even when every sensor is working correctly. A timestamp spread beyond the synchronization tolerance should be flagged, because distance differences that follow from it are not true sensor faults. A measurement that is much older than the current reference time is stale and should not be fused as if it were current. Common causes of timing problems are clock drift, network or bus delays, and processing backlogs.

## Confidence and uncertainty

Each sensor pipeline typically reports a confidence value with its measurement. Low confidence means the estimate should be down-weighted, not that the number is certainly wrong. Confidence should be interpreted together with the sensor status and the agreement with other sensors: a low-confidence reading that agrees with the others is less concerning than a high-confidence reading that contradicts them. A high-confidence outlier is notable because the sensor itself does not recognize that it may be failing.