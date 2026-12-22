"""Thumbs-up detection."""
from __future__ import annotations

import numpy as np

from percy.hand import THUMB_TIP, WRIST, palm_center, reference_size

# (middle joint, tip) of each finger
INDEX, MIDDLE, RING, PINKY = (6, 8), (10, 12), (14, 16), (18, 20)
THUMB_BASE = 2
CURLED = 1.0


def hand_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Distance between two palms, in hand sizes, so it works at any distance."""
    size = max((reference_size(a) + reference_size(b)) / 2, 1e-6)
    return float(np.linalg.norm(palm_center(a) - palm_center(b)) / size)


def _reach(p: np.ndarray, finger: tuple[int, int]) -> float:
    """How far the tip is from the wrist compared to the middle joint. Above 1: stretched."""
    joint, tip = (np.linalg.norm(p[i] - p[WRIST]) for i in finger)
    return float(tip / max(joint, 1e-6))


def is_thumbs_up(p: np.ndarray) -> bool:
    """Four fingers curled, and the thumb pointing up, above the hand and clear of it.

    The last two conditions tell it from a fist and from a pinch with curled fingers."""
    if max(_reach(p, finger) for finger in (INDEX, MIDDLE, RING, PINKY)) >= CURLED:
        return False
    size = max(reference_size(p), 1e-6)
    thumb = p[THUMB_TIP] - p[THUMB_BASE]
    fingers = p[5:]
    upright = -thumb[1] > 0.7 * np.linalg.norm(thumb)  # within 45 degrees. Image y grows down.
    above = (fingers[:, 1].min() - p[THUMB_TIP, 1]) / size
    clear = np.linalg.norm(fingers - p[THUMB_TIP], axis=1).min() / size
    return bool(upright and above > 0.25 and clear > 0.4)


class ThumbsUpToggle:
    """Fires once per sign: it must be held briefly, then taken down before it can fire again."""

    HOLD = 0.3       # s
    TOLERANCE = 0.1  # s, bridges single misread frames
    REARM = 0.3      # s without the sign

    def __init__(self) -> None:
        self._since: float | None = None
        self._last_seen = -np.inf
        self._fired = False

    def visible(self, t: float) -> bool:
        return t - self._last_seen <= self.TOLERANCE

    def update(self, hands: list[np.ndarray], t: float) -> bool:
        """Feed every camera frame. Either hand may show the sign."""
        if any(is_thumbs_up(hand) for hand in hands):
            if not self.visible(t):
                self._since = t
            if t - self._last_seen > self.REARM:
                self._fired = False
            self._last_seen = t
            if not self._fired and t - self._since >= self.HOLD - 1e-9:
                self._fired = True
                return True
        return False
