"""Analysis and report for the depth-noise measurement (scripts/measure_depth_noise.py)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from understudy.config import DepthConfig
from understudy.depth import DepthControl
from understudy.hand import SIZE_METRICS

NOT_MEASURED = "not measured yet"
COMMAND = "uv run python scripts/measure_depth_noise.py"

MIN_DETECTION_RATE = 0.8
MIN_FPS = 10.0
MIN_SECONDS = 5.0
MAX_STILL_RANGE = 0.06   # in ln(size). About 6%: more means the hand had not settled.
MIN_MOTION_RANGE = 0.15
TREND_HALF_WINDOW = 0.25  # s


class BadRecording(ValueError):
    """The recording cannot support the numbers we want to report."""


@dataclass
class Recording:
    """One phase. sizes[metric][i] is NaN where no hand was found in frame i."""
    t: np.ndarray
    sizes: dict[str, np.ndarray]

    @property
    def detected(self) -> np.ndarray:
        return np.isfinite(self.sizes[next(iter(SIZE_METRICS))])


@dataclass
class MetricResult:
    still_raw_mm: float
    still_filtered_mm: float
    still_drift_mm: float
    still_fast_raw_mm: float
    still_fast_filtered_mm: float
    motion_range_mm: float
    motion_raw_mm: float
    motion_filtered_mm: float
    filter_lag_ms: float


@dataclass
class Report:
    fps: float
    still_detection: float
    motion_detection: float
    metrics: dict[str, MetricResult]


def check(rec: Recording, phase: str) -> None:
    if len(rec.t) < 2 or rec.t[-1] - rec.t[0] < MIN_SECONDS:
        raise BadRecording(f"{phase}: recording is shorter than {MIN_SECONDS:.0f} s")
    fps = (len(rec.t) - 1) / (rec.t[-1] - rec.t[0])
    if fps < MIN_FPS:
        raise BadRecording(f"{phase}: only {fps:.0f} frames per second")
    rate = rec.detected.mean()
    if rate < MIN_DETECTION_RATE:
        raise BadRecording(f"{phase}: hand found in only {rate:.0%} of frames")


def filtered_log_size(t: np.ndarray, sizes: np.ndarray, cfg: DepthConfig) -> np.ndarray:
    """What the robot would see: the real DepthControl fed frame by frame."""
    control = DepthControl(cfg)
    out = np.empty(len(t))
    for i, (ti, size) in enumerate(zip(t, sizes)):
        control.observe(float(size), float(ti))
        out[i] = control.log_size if np.isfinite(size) else np.nan
    return out


def smooth_trend(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Zero-lag estimate of the intended motion: a local quadratic fit around each sample."""
    out = np.empty(len(t))
    for i, ti in enumerate(t):
        near = np.abs(t - ti) <= TREND_HALF_WINDOW
        degree = min(2, near.sum() - 1)
        out[i] = np.polyval(np.polyfit(t[near] - ti, x[near], degree), 0.0)
    return out


def best_lag(t: np.ndarray, trend: np.ndarray, filtered: np.ndarray) -> tuple[float, float]:
    """(delay in s, remaining RMS error) that best aligns the filtered signal to the trend."""
    keep = t >= t[0] + 0.5
    best = (0.0, math.inf)
    for lag in np.arange(0.0, 0.5, 0.002):
        error = filtered[keep] - np.interp(t[keep] - lag, t, trend)
        rms = float(np.sqrt(np.mean(error**2)))
        if rms < best[1]:
            best = (float(lag), rms)
    return best


def analyse(still: Recording, motion: Recording, cfg: DepthConfig) -> Report:
    check(still, "still")
    check(motion, "motion")
    to_mm = 1000 * cfg.gain
    results = {}
    for metric in SIZE_METRICS:
        # Hand held still: remove the straight-line drift, what is left is jitter.
        ok = np.isfinite(still.sizes[metric])
        t, raw = still.t[ok], np.log(still.sizes[metric][ok])
        filtered = filtered_log_size(still.t, still.sizes[metric], cfg)[ok]
        if np.ptp(np.percentile(raw, [2, 98])) > MAX_STILL_RANGE:
            raise BadRecording("still: the hand moved too much, or had not settled yet")
        settled = t >= t[0] + 0.5  # let the filter settle
        slope, offset = np.polyfit(t, raw, 1)
        f_line = np.polyval(np.polyfit(t[settled], filtered[settled], 1), t[settled])

        # Slow motion: distance from a smooth curve through the data.
        ok = np.isfinite(motion.sizes[metric])
        tm, raw_m = motion.t[ok], np.log(motion.sizes[metric][ok])
        filtered_m = filtered_log_size(motion.t, motion.sizes[metric], cfg)[ok]
        motion_range = np.ptp(np.percentile(raw_m, [2, 98]))
        if motion_range < MIN_MOTION_RANGE:
            raise BadRecording("motion: the hand barely moved towards and away from the camera")
        trend = smooth_trend(tm, raw_m)
        lag, filtered_rms = best_lag(tm, trend, filtered_m)

        results[metric] = MetricResult(
            still_raw_mm=to_mm * float(np.std(raw - (slope * t + offset))),
            still_filtered_mm=to_mm * float(np.std(filtered[settled] - f_line)),
            still_drift_mm=to_mm * float(abs(slope) * (t[-1] - t[0])),
            still_fast_raw_mm=to_mm * float(np.std(raw - smooth_trend(t, raw))),
            still_fast_filtered_mm=to_mm * float(np.std(
                (filtered - smooth_trend(t, filtered))[settled])),
            motion_range_mm=to_mm * float(motion_range),
            motion_raw_mm=to_mm * float(np.sqrt(np.mean((raw_m - trend) ** 2))),
            motion_filtered_mm=to_mm * filtered_rms,
            filter_lag_ms=1000 * lag,
        )
    frames = len(still.t) + len(motion.t) - 2
    seconds = (still.t[-1] - still.t[0]) + (motion.t[-1] - motion.t[0])
    return Report(frames / seconds, float(still.detected.mean()),
                  float(motion.detected.mean()), results)


_ROWS = [
    ("Still: total wobble, raw (mm, std)", "still_raw_mm", ".1f"),
    ("Still: total wobble, filtered (mm, std)", "still_filtered_mm", ".1f"),
    ("Still: fast jitter only, raw (mm, std)", "still_fast_raw_mm", ".1f"),
    ("Still: fast jitter only, filtered (mm, std)", "still_fast_filtered_mm", ".1f"),
    ("Still: drift over the phase (mm)", "still_drift_mm", ".1f"),
    ("Motion: range covered (mm)", "motion_range_mm", ".0f"),
    ("Motion: raw noise around the trend (mm, RMS)", "motion_raw_mm", ".1f"),
    ("Motion: filtered error after removing lag (mm, RMS)", "motion_filtered_mm", ".1f"),
    ("Motion: filter lag (ms)", "filter_lag_ms", ".0f"),
]


def render(cfg: DepthConfig, report: Report | None = None,
           conditions: dict[str, str] | None = None) -> str:
    """The whole document. Without a report, every result reads "not measured yet"."""
    def cell(metric: str, field: str, fmt: str) -> str:
        if report is None:
            return NOT_MEASURED
        return format(getattr(report.metrics[metric], field), fmt)

    setup = {"Date": None, "Camera image": None, "Frames per second": None,
             "Processing per frame": None,
             "Hand found, still": None, "Hand found, motion": None}
    if report is not None:
        setup.update(conditions or {})
        setup["Frames per second"] = f"{report.fps:.1f}"
        setup["Hand found, still"] = f"{report.still_detection:.0%} of frames"
        setup["Hand found, motion"] = f"{report.motion_detection:.0%} of frames"

    lines = [
        "# Depth noise from apparent hand size",
        "",
        f"Status: **{NOT_MEASURED if report is None else 'measured'}**",
        "",
        "The robot's forward/back motion comes from how big the hand looks to the webcam. "
        "This page records how noisy that signal is, before any demonstrations are collected.",
        "",
        "To fill it in, run this at the webcam. It overwrites this file:",
        "",
        f"    {COMMAND}",
        "",
        "## Setup",
        "",
        "| | |", "|---|---|",
        *[f"| {name} | {value or NOT_MEASURED} |" for name, value in setup.items()],
        f"| Gain | {cfg.gain} m per unit of ln(size) |",
        f"| One Euro filter | min_cutoff {cfg.min_cutoff} Hz, beta {cfg.beta}, "
        f"derivative_cutoff {cfg.derivative_cutoff} Hz |",
        "",
        "## Results",
        "",
        "Millimetres are robot motion at the gain above, not hand motion.",
        "",
        "| | " + " | ".join(f"`{m}`" for m in SIZE_METRICS) + " |",
        "|---|" + "---|" * len(SIZE_METRICS),
        *[f"| {label} | " + " | ".join(cell(m, field, fmt) for m in SIZE_METRICS) + " |"
          for label, field, fmt in _ROWS],
        "",
        "## Method",
        "",
        "1. Still: the hand is held still. Total wobble is the spread around a straight line, "
        "and the line's slope is reported separately as drift. It includes real hand sway, which "
        "no filter can remove. Fast jitter is what remains around the smooth curve described in "
        "step 2, and is the part the filter is for.",
        "2. Motion: the hand moves slowly towards and away from the camera. There is no ground "
        f"truth, so the reference is a smooth curve (local quadratic, {2 * TREND_HALF_WINDOW} s "
        "window) through the raw data. Tremor slower than that window counts as intended motion, "
        "so the motion noise is a lower bound.",
        "3. Filtered values come from the same `DepthControl` code that drives the robot.",
        "4. Filter lag is the delay added by the filter. Camera and MediaPipe delay come on top "
        "and are not measured here.",
        "5. Hand tilt also changes apparent size and is not separated from depth.",
        "",
    ]
    return "\n".join(lines)
