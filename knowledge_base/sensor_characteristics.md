# Sensor Characteristics: LiDAR, Camera, and Radar

## LiDAR

LiDAR (Light Detection and Ranging) measures distance by emitting laser pulses and timing their return. It produces a dense 3D point cloud and typically gives the most precise range measurements of the three sensors, often with errors of a few centimetres. LiDAR does not depend on ambient light, so it works at night. Its main weaknesses are degraded returns in heavy rain, fog, snow, or dust, spurious returns from reflective or transparent surfaces, and cost. A single LiDAR range estimate that differs strongly from other sensors, while still reporting high confidence, usually points to a spurious return or a calibration problem and should be cross-checked.

## Camera

A camera captures rich visual information that supports object classification, lane and sign recognition, and colour interpretation. A single camera does not measure depth directly; distance is inferred from learned models, object size, or stereo geometry, so camera range estimates are the noisiest of the three sensors, particularly at long range. Cameras depend on lighting and visibility: glare, darkness, lens contamination, and partial occlusion all reduce reliability. When image quality drops, a camera pipeline typically reports lower confidence or a degraded status, and its distance estimate should be given less weight.

## Radar

Radar emits radio waves and measures the reflected signal. It measures range and, through the Doppler effect, relative velocity directly. Radar is robust in rain, fog, and darkness and has a long detection range. Its weaknesses are coarse angular resolution compared with LiDAR and limited ability to classify objects. Radar is also prone to multipath reflections from guardrails, tunnels, and large metal surfaces, which can create ghost targets at incorrect distances. Radar range accuracy is usually better than camera depth estimation but less precise than LiDAR.

## Complementary strengths

No single sensor is reliable in every condition. LiDAR offers precise geometry, the camera offers semantic understanding, and radar offers robust range and velocity in poor weather. Combining them lets the system tolerate a fault in one sensor, provided the faulty sensor can be identified. When all three agree on a distance, confidence in the estimate is high. When one deviates, its status, confidence, and the environmental conditions help decide whether the deviation is a real measurement or a fault.