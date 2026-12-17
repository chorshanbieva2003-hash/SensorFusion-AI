# Diagnostic report: Camera occlusion / low confidence

**Overall severity:** HIGH
**Question:** Why is the camera unreliable?
**Report mode:** AI-assisted (qwen2.5:3b), checked against the retrieved evidence

## Confirmed observations

Computed by deterministic tools from the sensor data.

- lidar: 29.99 m, confidence 0.94, status ok
- camera: 23.40 m, confidence 0.35, status degraded
- radar: 29.69 m, confidence 0.92, status ok
- Median distance: 29.69 m
- Timestamp spread: 0.000 s

- [MEDIUM] degraded_status: camera reported DEGRADED status.
- [LOW] low_confidence: Confidence below 0.6: camera 0.35.
- [HIGH] distance_outlier: camera reports 23.40 m, -6.29 m from the median (29.69 m).

## Summary

AI-generated from the confirmed observations above.

The deterministic checks found 3 issue(s); overall severity is high.

## Possible explanations from technical documentation

AI-generated candidate causes, each tied to retrieved documents. They are not confirmed facts.

Evidence graded sufficient after 1 retrieval attempt(s): 4 relevant chunk(s), best similarity 0.57.

1. Calibration error
   Sources: sensor_failure_modes.md, section 'Sensor disagreement' [sensor_failure_modes.md::004]

## Recommended checks

AI-generated from the documentation.

- Verify camera lens for contamination, glare, or low-light conditions
- Confirm the camera's distance estimate against LiDAR and radar

## Retrieved evidence

- **sensor_failure_modes.md, section 'Sensor disagreement' [sensor_failure_modes.md::004]** (similarity 0.57)
  Sensor disagreement means that two or more sensors deviate from the median by more than the tolerance, so no single sensor can be blamed. When every sensor reports healthy status and good confidence, a shared cause is more likely than three independent faults. Candidate causes are calibration error, object association ...
- **sensor_fusion.md, section 'Cross-checking distance estimates' [sensor_fusion.md::002]** (similarity 0.57)
  A common consistency check compares the distance each sensor reports for the same object. Using the median of the valid estimates as a reference is robust, because one faulty sensor cannot drag the median toward itself the way it can drag a mean. A sensor whose estimate deviates from the median by more than an ...
- **sensor_failure_modes.md, section 'Timestamp mismatch and stale data' [sensor_failure_modes.md::003]** (similarity 0.54)
  A timestamp mismatch means measurements from different sensors are not aligned in time. Distances may appear to disagree simply because they describe the object at different moments, so a mismatch should be resolved before distance differences are judged as faults. Stale data is a measurement much older than the ...
- **sensor_failure_modes.md, section 'Camera occlusion and low confidence' [sensor_failure_modes.md::000]** (similarity 0.54)
  Camera occlusion occurs when part of the view is blocked or degraded, for example by dirt or water on the lens, a windshield obstruction, glare, or a nearby object covering the target. Typical symptoms are a degraded status, low confidence, and a distance estimate that disagrees with LiDAR and radar. Occlusion often ...

## Processing notes

- The AI summary was replaced by a deterministic summary (too long, 569 characters).
- 4 AI-generated item(s) were removed because they cited unknown evidence, contained numbers not found in the data, blamed an uninvolved sensor, or exceeded the limits.

## Limitations

This is a research and diagnostic aid working on simulated data. It is not a real-time vehicle controller or a certified safety system.