# Sensor Failure Modes and Diagnostic Guidance

## Camera occlusion and low confidence

Camera occlusion occurs when part of the view is blocked or degraded, for example by dirt or water on the lens, a windshield obstruction, glare, or a nearby object covering the target. Typical symptoms are a degraded status, low confidence, and a distance estimate that disagrees with LiDAR and radar. Occlusion often causes the estimate to be too short or unstable, because the camera is measuring the occluding surface or has too little visual information. Diagnostic guidance: down-weight the camera, confirm the deviation against LiDAR and radar, and check for lens contamination, glare, or low-light conditions. If LiDAR and radar agree with each other, they are the better reference.

## LiDAR distance outliers

A LiDAR outlier is a range estimate far from the other sensors that still carries high confidence. Possible causes include spurious returns from reflective or transparent surfaces, returns from rain, fog, or dust particles, ranging errors from a damaged or contaminated sensor window, and wrong association of points with the tracked object. Because the sensor does not flag the problem itself, cross-checking is the only way to detect it. Diagnostic guidance: compare against camera and radar, check weather and surface conditions, and inspect the point cloud around the object for noise or unexpected clusters.

## Radar multipath interference

Multipath occurs when radar signals reflect off nearby surfaces such as guardrails, tunnel walls, or large vehicles before returning to the receiver. The extra path length makes the target appear farther away than it really is, and ghost targets can appear where no object exists. Typical symptoms are a radar distance that is too long compared with LiDAR and camera, and often reduced confidence. Diagnostic guidance: confirm the discrepancy against the other sensors, look at the environment for reflective structures, and treat the radar range as unreliable in that scene while its velocity data may still be useful.

## Timestamp mismatch and stale data

A timestamp mismatch means measurements from different sensors are not aligned in time. Distances may appear to disagree simply because they describe the object at different moments, so a mismatch should be resolved before distance differences are judged as faults. Stale data is a measurement much older than the current time, and it can come from a stalled sensor, a data-pipeline delay, or a clock problem. Diagnostic guidance: check clock synchronization and time-stamping, look for processing or bus latency, verify which sensor lags the others, and avoid fusing stale values as if they were current.

## Sensor disagreement

Sensor disagreement means that two or more sensors deviate from the median by more than the tolerance, so no single sensor can be blamed. When every sensor reports healthy status and good confidence, a shared cause is more likely than three independent faults. Candidate causes are calibration error, object association mistakes where the sensors track different objects, and timing offsets combined with relative motion. Diagnostic guidance: verify calibration and timestamps first, confirm that all sensors are observing the same object, and treat the fused distance as uncertain until the cause is found.

## Missing measurements and dropouts

A missing measurement means a sensor delivered no distance for a tracked object. Causes include a sensor or connection failure, a detection that fell below threshold, a target outside the field of view, and software faults. A dropout reduces redundancy, because cross-checking needs at least two valid sensors; with only one valid sensor, its estimate cannot be verified. Diagnostic guidance: check sensor health and connectivity, determine whether the object is within the sensor's field of view, and increase caution while redundancy is reduced.

## Calibration drift

Calibration drift is a slow change in the real position or orientation of a sensor relative to its calibrated values. It shows up as a consistent offset between sensors that persists across frames and grows with distance, rather than as random noise. Because the sensors may all report good status, drift is easy to miss. Diagnostic guidance: compare offsets over time and across several objects, and schedule recalibration if the offset is systematic.