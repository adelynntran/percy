"""Checks that MediaPipe loads and handles frames. Real hands are only tested at the webcam."""
import numpy as np
import pytest

from understudy.hand import HAND_MODEL, HandTracker


@pytest.mark.skipif(not HAND_MODEL.exists(), reason="run scripts/fetch_assets.py first")
def test_tracker_reports_no_hand_in_a_blank_frame():
    with HandTracker() as tracker:
        for t in (0.0, 0.0001, 0.1):  # the second would round to a repeated millisecond
            assert tracker.detect(np.zeros((480, 640, 3), dtype=np.uint8), t) is None


@pytest.mark.skipif(not HAND_MODEL.exists(), reason="run scripts/fetch_assets.py first")
def test_two_hand_tracker_loads():
    with HandTracker(max_hands=2) as tracker:
        assert tracker.detect_all(np.zeros((480, 640, 3), dtype=np.uint8), 0.0) == []
