# Diagnostic report: Normal sensor agreement

**Overall severity:** NONE
**Question:** What is wrong with the sensors, and why?

## Confirmed observations

Computed by deterministic tools from the sensor data.

- lidar: 29.99 m, confidence 0.94, status ok
- camera: 31.20 m, confidence 0.81, status ok
- radar: 29.69 m, confidence 0.92, status ok
- Median distance: 29.99 m
- Timestamp spread: 0.000 s

- No inconsistencies detected by the deterministic checks.

## Possible explanations from technical documentation

Retrieved from the knowledge base. These are candidate causes, not confirmed facts.

Evidence graded sufficient after 1 retrieval attempt(s): 4 relevant chunk(s), best similarity 0.69.

- **sensor_fusion.md, section 'Cross-checking distance estimates' [sensor_fusion.md::002]** (similarity 0.69)
  A common consistency check compares the distance each sensor reports for the same object. Using the median of the valid estimates as a reference is robust, because one faulty sensor cannot drag the median toward itself the way it can drag a mean. A sensor whose estimate deviates from the median by more than an ...
- **sensor_failure_modes.md, section 'Sensor disagreement' [sensor_failure_modes.md::004]** (similarity 0.56)
  Sensor disagreement means that two or more sensors deviate from the median by more than the tolerance, so no single sensor can be blamed. When every sensor reports healthy status and good confidence, a shared cause is more likely than three independent faults. Candidate causes are calibration error, object association ...
- **sensor_failure_modes.md, section 'Timestamp mismatch and stale data' [sensor_failure_modes.md::003]** (similarity 0.52)
  A timestamp mismatch means measurements from different sensors are not aligned in time. Distances may appear to disagree simply because they describe the object at different moments, so a mismatch should be resolved before distance differences are judged as faults. Stale data is a measurement much older than the ...
- **sensor_failure_modes.md, section 'LiDAR distance outliers' [sensor_failure_modes.md::001]** (similarity 0.48)
  A LiDAR outlier is a range estimate far from the other sensors that still carries high confidence. Possible causes include spurious returns from reflective or transparent surfaces, returns from rain, fog, or dust particles, ranging errors from a damaged or contaminated sensor window, and wrong association of points ...

## Limitations

This is a research and diagnostic aid working on simulated data. It is not a real-time vehicle controller or a certified safety system.