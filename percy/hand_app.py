"""The interactive hand-control loop, shared by practice and demonstration recording."""
from __future__ import annotations

import time
from collections import deque

import glfw
import numpy as np

from percy.config import ROOT
from percy.gestures import ThumbsUpToggle
from percy.hand import SIZE_METRICS
from percy.teleop import (
    Calibration, HandTeleop, hand_position, load_profile, save_profile,
)

CALIBRATION_FILE = ROOT / "runs" / "calibration.json"
SESSION_FILE = ROOT / "runs" / "last_session.npz"
HELP = [
    ("Thumb up or SPACE", "start / stop following"),
    ("Pinch or G", "gripper"),
    ("F / V", "away / closer by keyboard"),
    ("T", "depth from hand or keys only"),
    ("K", "redo calibration"),
    ("R", "new episode"),
    ("C", "change camera"),
    ("Q", "quit"),
]
GREEN, GREY, RED = (0.2, 0.8, 0.3), (0.45, 0.45, 0.45), (0.85, 0.25, 0.2)
YELLOW = (0.95, 0.75, 0.1)


class HandControlApp:
    help = HELP
    MIN_FPS = 20.0  # below this the arm follows late and in jerks. A webcam gives about 30.

    def __init__(self, env, window, camera, seed: int = 0, calibration_file=CALIBRATION_FILE):
        self.env, self.window, self.camera, self.seed = env, window, camera, seed
        self.calibration_file = calibration_file
        self.teleop = HandTeleop(env.cfg)
        self.sign = ThumbsUpToggle()
        self.following = False  # the clutch, toggled by a thumbs-up or SPACE
        self._sign_visible = False
        self._two_hands = False
        self._away_speed = 0.0  # m/s, smoothed, for the display
        self._log: deque[tuple] = deque(maxlen=60 * 60 * 30)  # an hour at 30 fps
        self.latency = self.fps = 0.0
        self._first_frame_t: float | None = None
        self._frame_times: deque[float] = deque()  # of the last second
        self._note, self._note_until = "", 0.0
        # Two calibration stages, "sweep" then "pinch". Each waits for SPACE, then runs.
        self._calibration: Calibration | None = None
        self._calibration_stage = "sweep"
        self._calibration_started: float | None = None

        profile = load_profile(calibration_file)
        if profile is None:
            self.start_calibration()
        else:
            self.teleop.set_profile(profile)
        env.reset(seed)

    def run(self) -> None:
        try:
            while self.window.is_open() and self.tick():
                pass
        finally:
            self.save_log()

    # ---- one control step --------------------------------------------------------------

    def tick(self) -> bool:
        """Returns False when the user quits."""
        for key in self.window.pop_presses():
            if key == glfw.KEY_Q:
                return False
            self.on_key(key)
        frames = self.camera.drain()
        now = time.perf_counter()
        self._update_camera_stats(frames, now)
        move, engaged = np.zeros(3), False
        if self._calibration is not None:
            self._calibrate(frames, now)
        else:
            for frame in frames:
                self._observe(frame)
            held = self.window.key_down
            engaged = self.following and not self._pause_reason()
            move = self.teleop.step(now, self.env.dt, engaged,
                                    held(glfw.KEY_F) - held(glfw.KEY_V))
        self._away_speed += 0.3 * (move[1] / self.env.dt - self._away_speed)
        right, away = self.window.screen_axes()
        delta = move[0] * right + move[1] * away + move[2] * np.array([0.0, 0.0, 1.0])
        self.advance(np.array([*delta, float(self.teleop.gripper_closed)]), engaged)
        self.update_hud(time.perf_counter())
        return True

    def advance(self, action: np.ndarray, engaged: bool) -> None:
        """Run one control step. engaged: the user is steering the robot right now."""
        self.env.step(action, self.window.on_substep)

    def start_episode(self, seed: int) -> None:
        self.seed = seed
        self.following = False
        self.teleop.reset()
        self.env.reset(seed)

    def _observe(self, frame) -> None:
        if self.sign.update(frame.hands, frame.t):
            self.toggle_following()
        self._two_hands = len(frame.hands) > 1
        self._sign_visible = self.sign.visible(frame.t)
        if self._two_hands:
            self.teleop.forget_hand()
        else:
            # A thumbs-up moves the thumb off the index finger, which looks like letting go.
            self.teleop.observe(frame, read_pinch=not self._sign_visible)
        tele = self.teleop
        gap = tele.pinch_value if frame.landmarks is not None else np.nan
        self._log.append((frame.t, gap, tele.pinch.closed, tele.gripper_closed,
                          self.following, len(frame.hands),
                          *(hand_position(frame) if frame.landmarks is not None else (np.nan,) * 2),
                          *(measure(frame.landmarks) if frame.landmarks is not None else np.nan
                            for measure in SIZE_METRICS.values()),
                          *self.env.ee_pos))

    def _pause_reason(self) -> str:
        return "two hands" if self._two_hands else "thumb up" if self._sign_visible else ""

    def toggle_following(self) -> None:
        self.following = not self.following
        self.note("GO" if self.following else "STOPPED", 1.0)

    def save_log(self, path=SESSION_FILE) -> None:
        if self._log:
            columns = ("t", "finger_gap", "pinched", "gripper_closed", "following", "hands",
                       "right", "up", *SIZE_METRICS, "ee_x", "ee_y", "ee_z")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **dict(zip(columns, map(np.array, zip(*self._log)))))

    def on_key(self, key: int) -> None:
        if key == glfw.KEY_C:
            self.window.next_camera()
        elif key == glfw.KEY_K:
            if self._calibration is None:
                self.start_calibration()
            else:
                self._calibration = None
                self.note("Calibration cancelled, nothing changed")
        elif self._calibration is not None:
            if key == glfw.KEY_SPACE and self._calibration_started is None:
                self._calibration_started = time.perf_counter()
        elif key == glfw.KEY_SPACE:
            self.toggle_following()
        elif key == glfw.KEY_G:
            self.teleop.toggle_gripper()
        elif key == glfw.KEY_T:
            self.note(f"Depth from: {self.teleop.depth.toggle_source()}")
        elif key == glfw.KEY_R:
            self.start_episode(self.seed + 1)

    # ---- calibration -------------------------------------------------------------------

    def start_calibration(self) -> None:
        self._calibration = Calibration(self.env.cfg)
        self.following = False
        self._calibration_stage, self._calibration_started = "sweep", None
        self.teleop.release()

    def _calibrate(self, frames, now: float) -> None:
        if self._calibration_started is None:
            return
        calibration, sweeping = self._calibration, self._calibration_stage == "sweep"
        for frame in frames:
            if frame.t >= self._calibration_started:
                (calibration.observe if sweeping else calibration.observe_pinch)(frame)
        if now - self._calibration_started < self._stage_seconds():
            return
        self._calibration_started = None
        try:
            if sweeping:
                calibration.gains()
                self._calibration_stage = "pinch"
                return
            profile = calibration.finish()
        except ValueError as error:
            calibration.clear(sweeping)
            self.note(f"Try again: {error}")
            return
        self.teleop.set_profile(profile)
        save_profile(self.calibration_file, profile)
        self._calibration = None
        self.note("Calibrated")

    def _stage_seconds(self) -> float:
        sweeping = self._calibration_stage == "sweep"
        return Calibration.SECONDS if sweeping else Calibration.PINCH_SECONDS

    # ---- display -----------------------------------------------------------------------

    def note(self, text: str, seconds: float = 3.0) -> None:
        self._note, self._note_until = text, time.perf_counter() + seconds

    def _update_camera_stats(self, frames, now: float) -> None:
        # Counted over the last second, so that it also falls when no frames arrive at all.
        self._frame_times.extend(frame.t for frame in frames)
        while self._frame_times and self._frame_times[0] <= now - 1.0:
            self._frame_times.popleft()
        self.fps = float(len(self._frame_times))
        if frames:
            if self._first_frame_t is None:
                self._first_frame_t = frames[0].t
            self.latency += 0.1 * ((now - frames[-1].t) - self.latency)

    def camera_slow(self, now: float) -> bool:
        started = self._first_frame_t is not None and now - self._first_frame_t >= 1.0
        return started and self.fps < self.MIN_FPS

    def update_hud(self, now: float) -> None:
        w, env, tele = self.window, self.env, self.teleop
        visible = tele.depth.hand_visible(now) if self._calibration is None else True
        paused = self._pause_reason() if self.following else ""
        engaged = self.following and not paused
        w.inset = self.camera.preview()
        w.inset_border = (YELLOW if paused else RED if not visible else GREEN if engaged
                          else GREY)

        lines = [self._note] if now < self._note_until else []
        if self._calibration is not None and self._calibration_started is None:
            lines += (["CALIBRATION 1/2", "Press SPACE (K skips), then sweep",
                       "your open hand: left, right, up,", "down, forward and back."]
                      if self._calibration_stage == "sweep" else
                      ["CALIBRATION 2/2", "Press SPACE, then slowly pinch and",
                       "open WIDE, again and again.", "Hold each for about a second."])
        elif self._calibration is not None:
            left = max(self._stage_seconds() - (now - self._calibration_started), 0)
            lines += (["Left, right, up, down,", f"forward, back: {left:.0f} s"]
                      if self._calibration_stage == "sweep" else
                      ["Pinch, hold, open WIDE, hold...", f"{left:.0f} s"])
        else:
            if self.camera_slow(now):
                lines += [f"SLOW CAMERA: {self.fps:.0f} fps", "Pause other heavy programs"]
            lines += self.task_message()
        w.message = "\n".join(lines)

        clutch = (f"PAUSED ({paused})" if paused else "NO HAND" if not visible
                  else "FOLLOWING" if engaged else "stopped")
        rows = self.help + [
            ("", ""),
            ("Robot", clutch),
            ("Gripper", "CLOSED" if tele.gripper_closed else "OPEN"),
            ("Finger gap", f"{tele.pinch_value:.2f} (grips below {tele.pinch.close_below:.2f})"),
            ("Forward/back", "AWAY from you" if self._away_speed > 0.02 else
             "CLOSER to you" if self._away_speed < -0.02 else "still"),
            ("Depth from", tele.depth.source),
            ("Camera", f"{self.fps:.0f} fps, {1000 * self.latency:.0f} ms old"),
            *self.status_rows(),
        ]
        w.hud_left = "\n".join(r[0] for r in rows)
        w.hud_right = "\n".join(r[1] for r in rows)

    def task_message(self) -> list[str]:
        return ["SUCCESS! R: new cube"] if self.env.is_success() else []

    def status_rows(self) -> list[tuple[str, str]]:
        return [("Episode seed", str(self.seed))]
