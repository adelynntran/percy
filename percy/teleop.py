"""Turns a tracked hand into robot actions.

The clutch makes control relative, as in surgical robots. While it is held, the robot copies
how far your hand has moved since you pressed it. While it is released, the arm holds still,
so you can bring your hand back to a comfortable place, like lifting a mouse off the desk.
"""
from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from percy.camera import HandFrame
from percy.config import Config
from percy.depth import DepthControl
from percy.filters import OneEuroFilter, SampleBuffer
from percy.hand import hand_size, palm_center, pinch_ratio


@dataclass
class HandProfile:
    """What calibration learns about one person. Gains are metres of robot motion per unit."""
    lateral: float      # per image height
    vertical: float     # per image height
    depth: float        # per unit of ln(hand size)
    pinched: float      # thumb-index gap / hand size when pinching
    opened: float       # same, with the fingers open

    @property
    def pinch_close(self) -> float:
        return self.pinched + 0.30 * (self.opened - self.pinched)

    @property
    def pinch_open(self) -> float:
        return self.pinched + 0.70 * (self.opened - self.pinched)


class PinchDetector:
    """Two thresholds (hysteresis), and a change must last, so single bad frames are ignored.

    Opening must last longer than closing, because dropping the cube is the worse mistake.
    """

    CLOSE_AFTER = 0.08  # s
    OPEN_AFTER = 0.20

    def __init__(self, close_below: float, open_above: float):
        if not 0 < close_below < open_above:
            raise ValueError("the pinched gap must be positive and below the open gap")
        self.close_below, self.open_above = close_below, open_above
        self.closed = False
        self._changing_since: float | None = None

    def update(self, ratio: float, t: float) -> bool:
        changed = ratio > self.open_above if self.closed else ratio < self.close_below
        if not changed:
            self._changing_since = None
            return self.closed
        if self._changing_since is None:
            self._changing_since = t
        wait = self.OPEN_AFTER if self.closed else self.CLOSE_AFTER
        if t - self._changing_since >= wait - 1e-9:
            self.settle()
        return self.closed

    def settle(self) -> None:
        """Accept a change in progress without waiting."""
        if self._changing_since is not None:
            self.closed, self._changing_since = not self.closed, None


class FingerMotion:
    """Notices the fingers closing or opening, which also changes how large the hand looks."""

    WINDOW = 0.15       # s
    MIN_CHANGE = 0.35   # share of the way from pinched to open, within the window
    SETTLE = 0.20       # s to wait after the last such change

    def __init__(self, pinched: float, opened: float):
        self._threshold = self.MIN_CHANGE * (opened - pinched)
        self._recent: deque[tuple[float, float]] = deque()
        self._until = -math.inf

    def clear(self) -> None:
        self._recent.clear()
        self._until = -math.inf

    def update(self, ratio: float, t: float) -> None:
        if not math.isfinite(ratio):
            return
        self._recent.append((t, ratio))
        while t - self._recent[0][0] > self.WINDOW:
            self._recent.popleft()
        ratios = [r for _, r in self._recent]
        if max(ratios) - min(ratios) > self._threshold:
            self._until = t + self.SETTLE

    def moving(self, t: float) -> bool:
        return t < self._until


class HandTeleop:
    """Call observe() for each camera frame and step() for each control step."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        t = cfg.teleop
        self.profile = HandProfile(t.lateral_gain, t.vertical_gain, cfg.depth.gain,
                                   t.pinched, t.opened)
        self.depth = DepthControl(cfg.depth)
        self._filters = [
            OneEuroFilter(t.position_min_cutoff, t.position_beta, cfg.depth.derivative_cutoff)
            for _ in range(2)
        ]
        self.pinch = PinchDetector(self.profile.pinch_close, self.profile.pinch_open)
        self.fingers = FingerMotion(self.profile.pinched, self.profile.opened)
        self.gripper_closed = False
        self._positions = SampleBuffer()  # (right, up) in image heights
        self.pinch_value = math.nan
        self._anchor: np.ndarray | None = None
        self._moved = np.zeros(2)
        self._engaged = False
        self._pinch_seen = False

    def set_profile(self, profile: HandProfile) -> None:
        self.profile = profile
        self.depth.cfg.gain = profile.depth
        self.pinch = PinchDetector(profile.pinch_close, profile.pinch_open)
        self.fingers = FingerMotion(profile.pinched, profile.opened)
        self.release()

    def release(self) -> None:
        self._anchor = None
        self._engaged = False
        self.depth.step(0.0, 0.0, engaged=False)

    def forget_hand(self) -> None:
        """Stop, and treat the next hand as a new one. Used while two hands are visible."""
        self.release()
        self.depth.forget_hand()

    def reset(self) -> None:
        """Start of an episode: gripper open, clutch released."""
        self.release()
        self.gripper_closed = False

    def toggle_gripper(self) -> None:
        self.gripper_closed = not self.gripper_closed

    def observe(self, frame: HandFrame, read_pinch: bool = True) -> None:
        """read_pinch=False ignores the fingers, for when they are making another gesture."""
        if frame.landmarks is None:
            return
        if not self.depth.hand_visible(frame.t):  # new or returning hand
            for f in self._filters:
                f.reset()
            self._positions.clear()
            self.fingers.clear()
            self._anchor = None
            self._engaged = False  # so that a hand returning open does not drop the cube
        self.depth.observe(hand_size(frame.landmarks, self.depth.cfg.metric), frame.t)
        self._positions.add(frame.t, [
            f(value, frame.t) for f, value in zip(self._filters, hand_position(frame))
        ])
        if not read_pinch:
            return
        self.pinch_value = pinch_ratio(frame.landmarks)
        self.pinch.update(self.pinch_value, frame.t)
        self.fingers.update(self.pinch_value, frame.t)
        if not self._engaged:
            self.pinch.settle()

    def step(self, t: float, dt: float, engaged: bool, depth_key: int = 0) -> np.ndarray:
        """Motion in this control step as [right, away, up] in metres, seen from the user."""
        # A pinched hand always grips. Opening only counts if it happens while engaged, so
        # re-engaging with an open hand, or opening it while letting go of the clutch, never
        # drops a held cube: pinch, then open, to release it.
        if engaged:
            if self.pinch.closed and not (self._engaged and self._pinch_seen):
                self.gripper_closed = True
            elif self._engaged and self._pinch_seen and not self.pinch.closed:
                self.gripper_closed = False
        self._pinch_seen = self.pinch.closed
        self._engaged = engaged
        away = self.depth.step(t, dt, engaged, depth_key, frozen=self.fingers.moving(t))
        if not engaged or not self.depth.hand_visible(t):
            self._anchor = None
            return np.array([0.0, away, 0.0])
        position = self._positions.at(t - self.cfg.depth.read_delay)
        if self._anchor is None:
            self._anchor, self._moved = position, np.zeros(2)
        gains = np.array([self.profile.lateral, self.profile.vertical])
        delta = gains * (position - self._anchor) - self._moved
        limit = self.cfg.teleop.hand_max_speed * dt
        norm = np.linalg.norm(delta)
        if norm > limit:
            delta *= limit / norm
        self._moved += delta
        return np.array([delta[0], away, delta[1]])


def hand_position(frame: HandFrame) -> np.ndarray:
    """Palm centre as (right, up) from the user's point of view, in image heights.

    The camera faces the user, so moving right shifts the hand left in its image. Image y
    grows downwards.
    """
    x, y = palm_center(frame.landmarks)
    return np.array([-x, -y]) / frame.image_height


class Calibration:
    """Learns a comfortable range of motion, then how this hand looks pinched and open."""

    SECONDS = 8.0
    PINCH_SECONDS = 6.0
    MIN_PINCH_CONTRAST = 0.35
    MIN_SAMPLES = 60
    MIN_RANGE = {"left/right": 0.15, "up/down": 0.10, "forward/back": 0.08}
    # Keeps an unusually small sweep from making the arm twitchy.
    LIMITS = {"lateral": (0.3, 1.5), "vertical": (0.2, 1.2), "depth": (0.3, 1.5)}

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._samples: list[list[float]] = []
        self._pinches: list[float] = []

    def observe(self, frame: HandFrame) -> None:
        if frame.landmarks is not None:
            size = hand_size(frame.landmarks, self.cfg.depth.metric)
            if size > 0:
                self._samples.append([*hand_position(frame), math.log(size)])

    def clear(self, sweep: bool) -> None:
        """Forget one stage, so that it can be repeated."""
        (self._samples if sweep else self._pinches).clear()

    def observe_pinch(self, frame: HandFrame) -> None:
        if frame.landmarks is not None:
            self._pinches.append(pinch_ratio(frame.landmarks))

    def pinch_levels(self) -> tuple[float, float]:
        """Raises ValueError with a message for the user if no clear pinches were seen."""
        if len(self._pinches) < self.MIN_SAMPLES:
            raise ValueError("the hand was not visible for long enough")
        pinched, opened = np.percentile(self._pinches, [10, 90])
        if opened - pinched < self.MIN_PINCH_CONTRAST:
            raise ValueError("open your fingers wider between pinches")
        return max(float(pinched), 0.01), float(opened)

    def gains(self) -> tuple[float, float, float]:
        """Raises ValueError with a message for the user if the sweep was unusable."""
        if len(self._samples) < self.MIN_SAMPLES:
            raise ValueError("the hand was not visible for long enough")
        low, high = np.percentile(self._samples, [5, 95], axis=0)
        ranges = high - low
        for (name, minimum), value in zip(self.MIN_RANGE.items(), ranges):
            if value < minimum:
                raise ValueError(f"not enough {name} movement")
        ctl = self.cfg.controller
        span = np.subtract(ctl.workspace_high, ctl.workspace_low)  # x away, y right, z up
        t = self.cfg.teleop
        share = np.array([t.sensitivity, t.vertical_sensitivity, t.depth_sensitivity])
        gains = share * span[[1, 2, 0]] / ranges
        return tuple(float(np.clip(g, *limits))
                     for g, limits in zip(gains, self.LIMITS.values()))

    def finish(self) -> HandProfile:
        return HandProfile(*self.gains(), *self.pinch_levels())


def save_profile(path: Path, profile: HandProfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(profile), indent=2) + "\n")


def load_profile(path: Path) -> HandProfile | None:
    """None if there is no usable calibration, in which case the user calibrates again."""
    try:
        profile = HandProfile(**json.loads(path.read_text()))
        for name, (low, high) in Calibration.LIMITS.items():
            if not low <= getattr(profile, name) <= high:
                return None
        PinchDetector(profile.pinch_close, profile.pinch_open)  # raises if they make no sense
        return profile
    except (OSError, ValueError, TypeError):
        return None
