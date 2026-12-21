# Depth noise from apparent hand size

Status: **measured**

The robot's forward/back motion comes from how big the hand looks to the webcam. This page records how noisy that signal is, before any demonstrations are collected.

To fill it in, run this at the webcam. It overwrites this file:

    uv run python scripts/measure_depth_noise.py

## Setup

| | |
|---|---|
| Date | 2026-12-21 |
| Camera image | 1280 x 720 |
| Frames per second | 30.0 |
| Processing per frame | 29 ms (median) |
| Hand found, still | 100% of frames |
| Hand found, motion | 100% of frames |
| Gain | 0.9 m per unit of ln(size) |
| One Euro filter | min_cutoff 0.5 Hz, beta 8.0, derivative_cutoff 1.0 Hz |

## Results

Millimetres are robot motion at the gain above, not hand motion.

| | `wrist_to_middle` | `palm_width` | `palm_area` | `palm_max` |
|---|---|---|---|---|
| Still: total wobble, raw (mm, std) | 6.8 | 6.4 | 6.3 | 6.8 |
| Still: total wobble, filtered (mm, std) | 5.1 | 4.6 | 4.4 | 5.1 |
| Still: fast jitter only, raw (mm, std) | 1.7 | 1.7 | 1.3 | 1.7 |
| Still: fast jitter only, filtered (mm, std) | 0.3 | 0.3 | 0.3 | 0.3 |
| Still: drift over the phase (mm) | 34.5 | 13.8 | 24.6 | 34.5 |
| Motion: range covered (mm) | 215 | 266 | 237 | 237 |
| Motion: raw noise around the trend (mm, RMS) | 2.1 | 2.3 | 1.5 | 2.2 |
| Motion: filtered error after removing lag (mm, RMS) | 1.4 | 1.5 | 1.2 | 1.4 |
| Motion: filter lag (ms) | 58 | 56 | 58 | 58 |

## Method

1. Still: the hand is held still. Total wobble is the spread around a straight line, and the line's slope is reported separately as drift. It includes real hand sway, which no filter can remove. Fast jitter is what remains around the smooth curve described in step 2, and is the part the filter is for.
2. Motion: the hand moves slowly towards and away from the camera. There is no ground truth, so the reference is a smooth curve (local quadratic, 0.5 s window) through the raw data. Tremor slower than that window counts as intended motion, so the motion noise is a lower bound.
3. Filtered values come from the same `DepthControl` code that drives the robot.
4. Filter lag is the delay added by the filter. Camera and MediaPipe delay come on top and are not measured here.
5. Hand tilt also changes apparent size and is not separated from depth.
