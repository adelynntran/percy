"""MediaPipe hand tracking and apparent hand size."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from understudy.config import ROOT

HAND_MODEL = ROOT / "assets" / "hand_landmarker.task"
WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP = 0, 5, 9, 17  # MCP = knuckle


def _wrist_to_middle(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[MIDDLE_MCP] - p[WRIST]))


def _palm_width(p: np.ndarray) -> float:
    return float(np.linalg.norm(p[INDEX_MCP] - p[PINKY_MCP]))


def _palm_area(p: np.ndarray) -> float:
    """Square root of the wrist/index/pinky triangle's area, so it scales like a length."""
    a, b = p[INDEX_MCP] - p[WRIST], p[PINKY_MCP] - p[WRIST]
    return float(np.sqrt(abs(a[0] * b[1] - a[1] * b[0]) / 2))


SIZE_METRICS = {
    "wrist_to_middle": _wrist_to_middle,
    "palm_width": _palm_width,
    "palm_area": _palm_area,
}


def hand_size(landmarks_px: np.ndarray, metric: str) -> float:
    """Apparent hand size in pixels. landmarks_px is (21, 2), in pixels.

    Only palm points are used, because they barely move when the fingers pinch.
    """
    if landmarks_px.shape != (21, 2):
        raise ValueError(f"expected (21, 2) landmarks, got {landmarks_px.shape}")
    return SIZE_METRICS[metric](landmarks_px)


class HandTracker:
    """Finds one hand in a video. All processing is local."""

    def __init__(self, model_path: Path = HAND_MODEL):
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
                num_hands=1,
            )
        )
        self._last_ms = -1

    def detect(self, frame_rgb: np.ndarray, t: float) -> np.ndarray | None:
        """(21, 2) landmarks in pixels, or None if no hand is visible. t is in seconds."""
        self._last_ms = max(self._last_ms + 1, int(t * 1000))  # must strictly increase
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
        hands = self._landmarker.detect_for_video(image, self._last_ms).hand_landmarks
        if not hands:
            return None
        # MediaPipe divides x by width and y by height. Undo it, or sizes depend on hand angle.
        height, width = frame_rgb.shape[:2]
        return np.array([[p.x * width, p.y * height] for p in hands[0]])

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
