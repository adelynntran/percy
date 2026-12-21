"""One Euro filter (Casiez, Roussel and Vogel, CHI 2012).

A low-pass filter whose cutoff rises with speed: heavy smoothing when the hand is still,
where jitter is visible, and light smoothing when it moves, where lag is what you notice.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np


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


class SampleBuffer:
    """Recent samples, readable at any time in between by linear interpolation.

    A 30 fps camera feeding a 20 Hz loop delivers one frame in some steps and two in others.
    Using the newest frame turns steady motion into uneven steps. Reading at a fixed delay
    behind the present makes the steps even again.
    """

    def __init__(self) -> None:
        self._samples: deque[tuple[float, np.ndarray]] = deque(maxlen=30)

    def clear(self) -> None:
        self._samples.clear()

    def add(self, t: float, x) -> None:
        self._samples.append((t, np.atleast_1d(np.asarray(x, dtype=float))))

    def at(self, t: float) -> np.ndarray:
        """Value at time t, held constant outside the recorded range."""
        later = None
        for sample in reversed(self._samples):
            if sample[0] <= t:
                if later is None:
                    return sample[1].copy()
                w = (t - sample[0]) / (later[0] - sample[0])
                return (1 - w) * sample[1] + w * later[1]
            later = sample
        if later is None:
            raise ValueError("no samples")
        return later[1].copy()


def _alpha(cutoff: float, dt: float) -> float:
    r = 2 * math.pi * cutoff * dt
    return r / (r + 1)
