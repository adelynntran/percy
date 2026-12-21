"""Webcam capture and hand tracking in a background thread.

Tracking takes most of a 30 fps frame period. Doing it next to the simulation would make the
arm stutter, so the control loop only collects finished results.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from understudy.gestures import hand_distance
from understudy.hand import HandTracker

PREVIEW_SIZE = (640, 360)
_FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16),
            (0, 17, 18, 19, 20), (5, 9, 13, 17)]


@dataclass
class HandFrame:
    t: float                      # time.perf_counter() when the image arrived
    landmarks: np.ndarray | None  # the hand, (21, 2) in unmirrored pixels. None unless exactly
                                  # one hand is visible, since two would be ambiguous.
    image_height: int
    hands: list[np.ndarray] = field(default_factory=list)  # every visible hand


def distinct_hands(hands: list[np.ndarray]) -> list[np.ndarray]:
    """MediaPipe sometimes reports the same hand twice. Drop the copy."""
    if len(hands) == 2 and hand_distance(*hands) < 0.35:
        return hands[:1]
    return hands


def open_camera(index: int) -> cv2.VideoCapture:
    camera = cv2.VideoCapture(index)
    # A request, not a guarantee. The report states what the camera actually delivered.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    camera.set(cv2.CAP_PROP_FPS, 30)
    ok = camera.isOpened() and camera.read()[0]
    if not ok:
        camera.release()
        raise SystemExit(
            "Could not read from the webcam. In System Settings > Privacy & Security > Camera, "
            "allow the app this terminal runs in, then quit and reopen that app. "
            "If the wrong camera is used, try --camera 1."
        )
    return camera


def draw_preview(frame_bgr: np.ndarray, hands: list[np.ndarray]) -> np.ndarray:
    """Small mirrored RGB image with the hand skeletons."""
    height, width = frame_bgr.shape[:2]
    view = cv2.flip(cv2.resize(frame_bgr, PREVIEW_SIZE), 1)
    for landmarks in hands:
        points = landmarks * [PREVIEW_SIZE[0] / width, PREVIEW_SIZE[1] / height]
        points[:, 0] = PREVIEW_SIZE[0] - 1 - points[:, 0]
        points = points.round().astype(np.int32)
        for chain in _FINGERS:
            cv2.polylines(view, [points[list(chain)]], False, (240, 240, 240), 2, cv2.LINE_AA)
        for i, p in enumerate(points):
            color = (0, 200, 255) if i in (4, 8) else (80, 200, 80)
            cv2.circle(view, (int(p[0]), int(p[1])), 5, color, -1, cv2.LINE_AA)
    return cv2.cvtColor(view, cv2.COLOR_BGR2RGB)


class HandCamera:
    """Create it on the main thread: macOS only asks for camera permission from there."""

    def __init__(self, index: int = 0, capture=None, tracker=None):
        self._tracker = tracker if tracker is not None else HandTracker(max_hands=2)
        try:
            self._capture = capture if capture is not None else open_camera(index)
        except BaseException:
            self._tracker.close()
            raise
        self._lock = threading.Lock()
        self._frames: deque[HandFrame] = deque(maxlen=60)
        self._preview: np.ndarray | None = None
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="hand-camera", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ok, frame = self._capture.read()
                if not ok:
                    raise RuntimeError("the webcam stopped sending frames")
                t = time.perf_counter()
                hands = distinct_hands(
                    self._tracker.detect_all(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t))
                preview = draw_preview(frame, hands)
                only_hand = hands[0] if len(hands) == 1 else None
                with self._lock:
                    self._frames.append(HandFrame(t, only_hand, frame.shape[0], hands))
                    self._preview = preview
        except BaseException as error:  # handed to the main thread by drain()
            self._error = error

    def drain(self) -> list[HandFrame]:
        """Every frame since the last call, oldest first, so that filters see all of them."""
        if self._error is not None:
            raise RuntimeError(f"hand tracking stopped: {self._error}") from self._error
        with self._lock:
            frames = list(self._frames)
            self._frames.clear()
        return frames

    def preview(self) -> np.ndarray | None:
        with self._lock:
            return self._preview

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)
        if self._thread.is_alive():
            return  # still inside a camera read: releasing now could crash. Exit cleans up.
        self._capture.release()
        self._tracker.close()

    def __enter__(self) -> "HandCamera":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
