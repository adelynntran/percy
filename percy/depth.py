"""Forward/back control from apparent hand size, with a keyboard fallback.

A hand of real length L at distance Z appears f * L / Z pixels long. Taking the logarithm
turns "10% bigger" into the same step at any distance and for any hand:

    motion towards the user = gain * ln(size / size when the clutch engaged)

Moving your hand closer to the webcam brings the robot's hand closer too, to the near edge of the
table. Moving it back sends the robot's hand back, towards its own base.

Tilting the hand also changes its apparent size, and this cannot be told apart from depth. Two
things keep such changes from moving the arm: those smaller than a hold zone are ignored, and the
hand is not read while the fingers are closing or opening.
"""
from __future__ import annotations

import math

from percy.config import DepthConfig
from percy.filters import OneEuroFilter, SampleBuffer
from percy.hand import SIZE_METRICS

SOURCES = ("hand", "keys")


class DepthControl:
    """Call observe() for each camera frame and step() for each control step."""

    def __init__(self, cfg: DepthConfig):
        if cfg.source not in SOURCES:
            raise ValueError(f"depth.source must be one of {SOURCES}, got {cfg.source!r}")
        if cfg.metric not in SIZE_METRICS:
            raise ValueError(f"depth.metric must be one of {tuple(SIZE_METRICS)}")
        self.cfg, self.source = cfg, cfg.source
        self._filter = OneEuroFilter(cfg.min_cutoff, cfg.beta, cfg.derivative_cutoff)
        self._buffer = SampleBuffer()
        self._seen_at = -math.inf
        self.log_size: float | None = None  # filtered ln(size)
        self._release()

    def _release(self) -> None:
        """Forget the reference size. The next hand reading becomes the new zero."""
        self._anchor: float | None = None
        self._moved = 0.0

    def toggle_source(self) -> str:
        self.source = "keys" if self.source == "hand" else "hand"
        self._release()
        return self.source

    def hand_visible(self, t: float) -> bool:
        return t - self._seen_at <= self.cfg.hand_timeout

    def forget_hand(self) -> None:
        """Treat the next hand as a new one, even if it appears at once."""
        self._seen_at = -math.inf

    def observe(self, size: float | None, t: float) -> None:
        """Feed one camera frame. size is None when no hand was found."""
        if size is None or not math.isfinite(size) or size <= 0:
            return
        if not self.hand_visible(t):  # new or returning hand: do not blend with the old one
            self._filter.reset()
            self._buffer.clear()
            self._release()
        self.log_size = self._filter(math.log(size), t)
        self._buffer.add(t, self.log_size)
        self._seen_at = t

    def step(self, t: float, dt: float, engaged: bool, key: int = 0,
             frozen: bool = False) -> float:
        """Metres to move away from the user in this control step.

        key is +1 (away), -1 (closer) or 0. A held key always wins over the hand, and the hand
        takes over again from wherever it is, without a jump. frozen ignores the hand the same way.
        """
        if not engaged:
            self._release()
            return 0.0
        if key or self.source == "keys":
            self._release()
            return key * self.cfg.key_speed * dt
        if frozen or not self.hand_visible(t):
            self._release()
            return 0.0
        log_size = float(self._buffer.at(t - self.cfg.read_delay)[0])
        if self._anchor is None:
            self._anchor, self._moved = log_size, 0.0
            return 0.0
        wanted = -self.cfg.gain * (log_size - self._anchor) - self._moved
        # The arm trails the hand by the hold zone, so small wobbles never reach it.
        wanted = math.copysign(max(abs(wanted) - self.cfg.hold, 0.0), wanted)
        limit = self.cfg.max_speed * dt
        delta = max(-limit, min(limit, wanted))
        self._moved += delta
        return delta
