"""MediaPipe hand tracking and apparent hand size."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from understudy.config import ROOT

HAND_MODEL = ROOT / "assets" / "hand_landmarker.task"
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17  # MCP = knuckle
THUMB_TIP, INDEX_TIP = 4, 8
PALM = (0, 5, 9, 13, 17)


def _wrist_to_middle(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[MIDDLE_MCP] - p[WRIST]))


def _palm_width(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[INDEX_MCP] - p[PINKY_MCP]))


def _palm_area(p: np.ndarray) -> float:
    """Square root of the wrist/index/pinky triangle's area, so it scales like a length."""
    a, b = p[INDEX_MCP] - p[WRIST], p[PINKY_MCP] - p[WRIST]
    return float(np.sqrt(abs(a[0] * b[1] - a[1] * b[0]) / 2))


def reference_size(landmarks_px: np.ndarray) -> float:
    """Hand size that survives tilting. Tilting forwards shortens the palm and turning sideways
    narrows it, so take whichever is less affected. A palm is about 1.5 times as long as wide
    (measured in the recording behind docs/depth_noise.md)."""
    return max(_wrist_to_middle(landmarks_px), 1.5 * _palm_width(landmarks_px))


SIZE_METRICS = {
    "wrist_to_middle": _wrist_to_middle,
    "palm_width": _palm_width,
    "palm_area": _palm_area,
    "palm_max": reference_size,
}


def hand_size(landmarks_px: np.ndarray, metric: str) -> float:
    """Apparent hand size in pixels. landmarks_px is (21, 2), in pixels.

    Only palm points are used, because they barely move when the fingers pinch.
    """
    if landmarks_px.shape != (21, 2):
        raise ValueError(f"expected (21, 2) landmarks, got {landmarks_px.shape}")
    return SIZE_METRICS[metric](landmarks_px)


def palm_center(landmarks_px: np.ndarray) -> np.ndarray:
    return landmarks_px[list(PALM)].mean(axis=0)


def pinch_ratio(landmarks_px: np.ndarray) -> float:
    """Thumb-to-index gap relative to hand size, so it does not depend on distance."""
    gap = np.linalg.norm(landmarks_px[THUMB_TIP] - landmarks_px[INDEX_TIP])
    return float(gap / max(reference_size(landmarks_px), 1e-6))


class HandTracker:
    """Finds hands in a video. All processing is local."""

    def __init__(self, model_path: Path = HAND_MODEL, max_hands: int = 1):
        # Imported here so that everything else works without loading MediaPipe.
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"{model_path} not found. Run: uv run python scripts/fetch_assets.py"
            )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_hands,
            )
        )
        self._last_ms = -1

    def detect(self, frame_rgb: np.ndarray, t: float) -> np.ndarray | None:
        """The first hand from detect_all(), or None."""
        hands = self.detect_all(frame_rgb, t)
        return hands[0] if hands else None

    def detect_all(self, frame_rgb: np.ndarray, t: float) -> list[np.ndarray]:
        """(21, 2) landmarks in pixels for each visible hand. t is in seconds."""
        self._last_ms = max(self._last_ms + 1, int(t * 1000))  # must strictly increase
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        hands = self._landmarker.detect_for_video(image, self._last_ms).hand_landmarks
        # MediaPipe divides x by width and y by height. Undo it, or sizes depend on hand angle.
        height, width = frame_rgb.shape[:2]
        return [np.array([[p.x * width, p.y * height] for p in hand]) for hand in hands]

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
