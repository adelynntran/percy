"""Measure how noisy hand-size depth is, and write docs/depth_noise.md.

    uv run python scripts/measure_depth_noise.py

Takes about a minute at the webcam: hold a hand still, then move it slowly towards and away
from the camera. Only hand sizes and timestamps are saved (in runs/), never images. This does
not record demonstrations and does not run the robot.

    --reanalyse runs/depth_noise.npz    redo the report from the last recording, no webcam
"""
from __future__ import annotations

import argparse
import math
import os
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from understudy.config import ROOT, load_config
from understudy.depth_noise import BadRecording, Recording, analyse, render
from understudy.hand import INDEX_MCP, MIDDLE_MCP, PINKY_MCP, SIZE_METRICS, WRIST
from understudy.hand import HandTracker, hand_size

DOC = ROOT / "docs" / "depth_noise.md"
RAW = ROOT / "runs" / "depth_noise.npz"
WINDOW = "Depth noise measurement"
STILL_SECONDS, MOTION_SECONDS, HALF_CYCLE = 10.0, 20.0, 2.5
SETTLE_SECONDS = 5.0  # after pressing SPACE. 2 s was too short in the first recording.


class Cancelled(Exception):
    pass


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


def show(frame, points, lines: list[str], progress: float) -> int:
    """Draw a mirrored preview and return the pressed key."""
    view = cv2.flip(frame, 1)
    width = view.shape[1]
    if points is not None:
        for i in (WRIST, INDEX_MCP, MIDDLE_MCP, PINKY_MCP):
            cv2.circle(view, (int(width - 1 - points[i, 0]), int(points[i, 1])), 7, (0, 220, 0), -1)
    cv2.rectangle(view, (0, 0), (width, 30 + 40 * len(lines)), (30, 30, 30), -1)
    for i, line in enumerate(lines):
        cv2.putText(view, line, (20, 42 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(view, (0, view.shape[0] - 12), (int(width * progress), view.shape[0]),
                  (0, 200, 0), -1)
    cv2.imshow(WINDOW, view)
    key = cv2.waitKey(1) & 0xFF
    if key in (ord("q"), 27):
        raise Cancelled
    return key


def read(camera, tracker, start: float):
    ok, frame = camera.read()
    if not ok:
        raise BadRecording("the webcam stopped sending frames")
    t = time.perf_counter() - start
    return frame, t, tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)


def wait_for_space(camera, tracker, start: float, lines: list[str]) -> None:
    while True:
        frame, _, points = read(camera, tracker, start)
        status = "Hand found. Press SPACE to start, Q to quit." if points is not None \
            else "No hand found yet."
        if show(frame, points, [*lines, status], 0.0) == ord(" ") and points is not None:
            break
    until = time.perf_counter() + SETTLE_SECONDS
    while (left := until - time.perf_counter()) > 0:
        frame, _, points = read(camera, tracker, start)
        show(frame, points, [*lines, f"Get into position and hold. Starting in {math.ceil(left)}"], 0.0)


def record(camera, tracker, start: float, seconds: float, instruction,
           busy: list[float]) -> Recording:
    """busy collects our own time per frame, to tell a slow camera from slow processing."""
    times, sizes = [], {m: [] for m in SIZE_METRICS}
    began = time.perf_counter() - start
    while True:
        frame, t, points = read(camera, tracker, start)
        elapsed = t - began
        if elapsed >= seconds:
            break
        times.append(t)
        for metric in SIZE_METRICS:
            sizes[metric].append(math.nan if points is None else hand_size(points, metric))
        show(frame, points, [instruction(elapsed)], elapsed / seconds)
        busy.append(time.perf_counter() - start - t)
    return Recording(np.array(times), {m: np.array(v) for m, v in sizes.items()})


def measure(camera_index: int) -> tuple[Recording, Recording, dict[str, str]]:
    with HandTracker() as tracker:
        camera = open_camera(camera_index)
        try:
            start = time.perf_counter()
            frame, _, _ = read(camera, tracker, start)
            conditions = {"Date": date.today().isoformat(),
                          "Camera image": f"{frame.shape[1]} x {frame.shape[0]}"}
            busy: list[float] = []
            wait_for_space(camera, tracker, start, [
                "1/2 STILL: open hand, palm to camera, 50 cm away."])
            still = record(camera, tracker, start, STILL_SECONDS, lambda _t: "Hold still",
                           busy)
            wait_for_space(camera, tracker, start, [
                "2/2 MOTION: move about 15 cm towards and away, slowly.",
                "Keep the palm facing the camera."])
            motion = record(
                camera, tracker, start, MOTION_SECONDS,
                lambda t: "Slowly TOWARDS the camera" if int(t / HALF_CYCLE) % 2 == 0
                else "Slowly AWAY from the camera", busy)
            conditions["Processing per frame"] = f"{1000 * np.median(busy):.0f} ms (median)"
        finally:
            camera.release()
            cv2.destroyAllWindows()
            cv2.waitKey(1)  # macOS closes the window on the next event
    return still, motion, conditions


def save_raw(path: Path, still: Recording, motion: Recording, conditions: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"still_t": still.t, "motion_t": motion.t}
    for metric in SIZE_METRICS:
        arrays[f"still_{metric}"] = still.sizes[metric]
        arrays[f"motion_{metric}"] = motion.sizes[metric]
    np.savez_compressed(path, **arrays, date=conditions["Date"],
                        camera_image=conditions["Camera image"],
                        processing=conditions["Processing per frame"])


def load_raw(path: Path) -> tuple[Recording, Recording, dict[str, str]]:
    with np.load(path, allow_pickle=False) as f:
        still, motion = (
            Recording(f[f"{phase}_t"], {m: f[f"{phase}_{m}"] for m in SIZE_METRICS})
            for phase in ("still", "motion"))
        processing = str(f["processing"]) if "processing" in f else "not recorded"
        return still, motion, {"Date": str(f["date"]), "Camera image": str(f["camera_image"]),
                               "Processing per frame": processing}


def write_report(doc: Path, cfg, still, motion, conditions) -> None:
    """Analyse first, so that a bad recording leaves the existing document untouched."""
    text = render(cfg, analyse(still, motion, cfg), conditions)
    doc.parent.mkdir(parents=True, exist_ok=True)
    tmp = doc.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, doc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--reanalyse", type=Path, metavar="NPZ")
    args = parser.parse_args()
    cfg = load_config().depth
    try:
        if args.reanalyse:
            still, motion, conditions = load_raw(args.reanalyse)
        else:
            still, motion, conditions = measure(args.camera)
            save_raw(RAW, still, motion, conditions)
        write_report(DOC, cfg, still, motion, conditions)
    except Cancelled:
        raise SystemExit("Cancelled. Nothing was changed.")
    except BadRecording as error:
        raise SystemExit(f"Not usable, {DOC.name} was not changed. {error}. Please try again.")
    print(DOC.read_text())
    print(f"Written to {DOC}")


if __name__ == "__main__":
    main()
