# Diagnostic report: Radar multipath interference

**Overall severity:** MEDIUM
**Question:** Why is the radar distance too long?
**Report mode:** AI-assisted (qwen2.5:3b), checked against the retrieved evidence

## Confirmed observations

Computed by deterministic tools from the sensor data.

- lidar: 29.99 m, confidence 0.94, status ok
- camera: 31.20 m, confidence 0.81, status ok
- radar: 36.69 m, confidence 0.55, status ok
- Median distance: 31.20 m
- Timestamp spread: 0.000 s

- [LOW] low_confidence: Confidence below 0.6: radar 0.55.
- [MEDIUM] distance_outlier: radar reports 36.69 m, +5.49 m from the median (31.20 m).

## Summary

AI-generated from the confirmed observations above.

The deterministic checks found 2 issue(s); overall severity is medium.

## Possible explanations from technical documentation

AI-generated candidate causes, each tied to retrieved documents. They are not confirmed facts.

Evidence graded sufficient after 1 retrieval attempt(s): 4 relevant chunk(s), best similarity 0.58.

1. Multipath interference
   Sources: sensor_failure_modes.md, section 'Radar multipath interference' [sensor_failure_modes.md::002]

## Recommended checks

AI-generated from the documentation.

- Verify the environment for reflective structures such as guardrails, tunnel walls, or large vehicles.
- Inspect the radar sensor for contamination or damage that could affect its accuracy.
- Compare the radar data with LiDAR and camera to identify any inconsistencies.
- Assess weather conditions, as multipath interference is more likely in rainy, foggy, or dusty conditions.

## Retrieved evidence

- **sensor_failure_modes.md, section 'Radar multipath interference' [sensor_failure_modes.md::002]** (similarity 0.58)
  Multipath occurs when radar signals reflect off nearby surfaces such as guardrails, tunnel walls, or large vehicles before returning to the receiver. The extra path length makes the target appear farther away than it really is, and ghost targets can appear where no object exists. Typical symptoms are a radar distance ...
- **sensor_characteristics.md, section 'Radar' [sensor_characteristics.md::002]** (similarity 0.57)
  Radar emits radio waves and measures the reflected signal. It measures range and, through the Doppler effect, relative velocity directly. Radar is robust in rain, fog, and darkness and has a long detection range. Its weaknesses are coarse angular resolution compared with LiDAR and limited ability to classify objects. ...
- **sensor_failure_modes.md, section 'LiDAR distance outliers' [sensor_failure_modes.md::001]** (similarity 0.55)
  A LiDAR outlier is a range estimate far from the other sensors that still carries high confidence. Possible causes include spurious returns from reflective or transparent surfaces, returns from rain, fog, or dust particles, ranging errors from a damaged or contaminated sensor window, and wrong association of points ...
- **sensor_fusion.md, section 'Cross-checking distance estimates' [sensor_fusion.md::002]** (similarity 0.53)
  A common consistency check compares the distance each sensor reports for the same object. Using the median of the valid estimates as a reference is robust, because one faulty sensor cannot drag the median toward itself the way it can drag a mean. A sensor whose estimate deviates from the median by more than an ...

## Processing notes

- The AI summary was replaced by a deterministic summary (too long, 495 characters).
- 1 AI-generated item(s) were removed because they cited unknown evidence, contained numbers not found in the data, blamed an uninvolved sensor, or exceeded the limits.

## Limitations

This is a research and diagnostic aid working on simulated data. It is not a real-time vehicle controller or a certified safety system.