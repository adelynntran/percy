"""One Euro filter (Casiez, Roussel and Vogel, CHI 2012).

A low-pass filter whose cutoff rises with speed: heavy smoothing when the hand is still,
where jitter is visible, and light smoothing when it moves, where lag is what you notice.
"""
from __future__ import annotations

import math


class OneEuroFilter:
    def __init__(self, min_cutoff: float, beta: float, derivative_cutoff: float):
        self.min_cutoff, self.beta, self.derivative_cutoff = min_cutoff, beta, derivative_cutoff
        self.reset()

    def reset(self) -> None:
        self._t: float | None = None
        self._x = self._dx = 0.0

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._x, self._dx = t, x, 0.0
            return x
        dt = t - self._t
        if dt <= 0:
            raise ValueError("timestamps must increase")
        slope = (x - self._x) / dt
        self._dx += _alpha(self.derivative_cutoff, dt) * (slope - self._dx)
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        self._x += _alpha(cutoff, dt) * (x - self._x)
        self._t = t
        return self._x


def _alpha(cutoff: float, dt: float) -> float:
    r = 2 * math.pi * cutoff * dt
    return r / (r + 1)
