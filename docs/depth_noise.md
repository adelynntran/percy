# Depth noise from apparent hand size

Status: **not measured yet**

The robot's forward/back motion comes from how big the hand looks to the webcam. This page records how noisy that signal is, before any demonstrations are collected.

To fill it in, run this at the webcam. It overwrites this file:

    uv run python scripts/measure_depth_noise.py

## Setup

| | |
|---|---|
| Date | not measured yet |
| Camera image | not measured yet |
| Frames per second | not measured yet |
| Hand found, still | not measured yet |
| Hand found, motion | not measured yet |
| Gain | 0.6 m per unit of ln(size) |
| One Euro filter | min_cutoff 1.0 Hz, beta 10.0, derivative_cutoff 1.0 Hz |

## Results

Millimetres are robot motion at the gain above, not hand motion.

| | `wrist_to_middle` | `palm_width` | `palm_area` |
|---|---|---|---|
| Still: raw jitter (mm, std) | not measured yet | not measured yet | not measured yet |
| Still: filtered jitter (mm, std) | not measured yet | not measured yet | not measured yet |
| Still: drift over the phase (mm) | not measured yet | not measured yet | not measured yet |
| Motion: range covered (mm) | not measured yet | not measured yet | not measured yet |
| Motion: raw noise around the trend (mm, RMS) | not measured yet | not measured yet | not measured yet |
| Motion: filtered error after removing lag (mm, RMS) | not measured yet | not measured yet | not measured yet |
| Motion: filter lag (ms) | not measured yet | not measured yet | not measured yet |

## Method

1. Still: the hand is held still. Jitter is the spread around a straight line, and the line's slope is reported separately as drift.
2. Motion: the hand moves slowly towards and away from the camera. There is no ground truth, so the reference is a smooth curve (local quadratic, 0.5 s window) through the raw data. Tremor slower than that window counts as intended motion, so the motion noise is a lower bound.
3. Filtered values come from the same `DepthControl` code that drives the robot.
4. Filter lag is the delay added by the filter. Camera and MediaPipe delay come on top and are not measured here.
5. Hand tilt also changes apparent size and is not separated from depth.
