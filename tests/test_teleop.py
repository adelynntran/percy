"""Hand teleoperation on a synthetic hand, ending with full pick-and-place episodes."""
import threading
import time

import glfw
import numpy as np
import pytest
from synthetic_hand import landmarks

from percy import hand_app
from percy.camera import HandCamera, HandFrame
from percy.config import load_config
from percy.env import PickPlaceEnv
from percy.hand import pinch_ratio
from percy.teleop import (
    Calibration, HandProfile, HandTeleop, PinchDetector, load_profile, save_profile,
)

DT = 0.05


class Rig:
    """Two camera frames per control step, no real clock."""

    def __init__(self, noise_px=0.0):
        self.cfg = load_config()
        self.teleop = HandTeleop(self.cfg)
        self.t, self.noise, self.rng = 0.0, noise_px, np.random.default_rng(0)

    def frame(self, distance, **hand):
        points = None
        if distance is not None:
            points = landmarks(distance, **hand) + self.rng.normal(0, self.noise, (21, 2))
        return HandFrame(self.t, points, 720)

    def step(self, distance=0.5, engaged=True, key=0, **hand):
        for _ in range(2):
            self.t += DT / 2
            self.teleop.observe(self.frame(distance, **hand))
        return self.teleop.step(self.t, DT, engaged, key)

    def run(self, seconds=2.0, **kwargs):
        return np.array([self.step(**kwargs) for _ in range(round(seconds / DT))])


def test_directions_and_scale():
    for hand, axis in [(dict(right=0.05), 0), (dict(up=0.05), 2)]:
        rig = Rig()
        rig.run()
        moved = rig.run(seconds=5, **hand).sum(axis=0)
        gain = {0: rig.teleop.profile.lateral, 2: rig.teleop.profile.vertical}[axis]
        expected = np.zeros(3)
        expected[axis] = gain * 0.05 * 1000 / 0.5 / 720
        np.testing.assert_allclose(moved, expected, atol=1e-3)


def test_fastest_hand_motion_never_exceeds_the_controller_limit():
    rig = Rig()
    rig.run()
    moves = rig.run(distance=0.25, right=0.2, up=0.2)
    fastest = np.linalg.norm(moves, axis=1).max()
    assert 0.9 * rig.cfg.controller.max_delta < fastest <= rig.cfg.controller.max_delta


def test_clutch_holds_still_and_does_not_jump():
    rig = Rig()
    rig.run()
    assert not rig.run(engaged=False, right=0.15, up=0.1, distance=0.4).any()
    assert np.abs(rig.run(right=0.15, up=0.1, distance=0.4)).max() < 1e-3


def test_lost_hand_stops_and_returns_without_a_jump():
    rig = Rig()
    rig.run()
    rig.run(seconds=0.5, distance=None)
    assert not rig.run(distance=None).any()
    assert np.abs(rig.run(right=0.15)).max() < 1e-9


def test_pinch_hysteresis():
    pinch = PinchDetector(0.25, 0.45)
    states = [pinch.update(r, i) for i, r in enumerate(
        (0.8, 0.35, 0.2, 0.2, 0.35, 0.44, 0.5, 0.5, 0.35))]
    assert states == [False, False, False, True, True, True, True, False, False]
    with pytest.raises(ValueError):
        PinchDetector(0.5, 0.4)


def test_short_glitches_do_not_move_the_gripper():
    pinch, t = PinchDetector(0.3, 0.6), 0.0

    def feed(ratio, frames):
        nonlocal t
        for _ in range(frames):
            t += 1 / 30
            pinch.update(ratio, t)
        return pinch.closed

    assert not feed(0.9, 10)
    assert not feed(0.1, 2) and not feed(0.9, 1)   # 2 bad frames: no grip
    assert feed(0.1, 5)
    for _ in range(5):
        assert feed(0.9, 5) and feed(0.1, 1)       # 5 bad frames: no drop
    assert not feed(0.9, 8)


def test_tilting_the_hand_does_not_look_like_opening():
    pinched = landmarks(0.5, pinch=0.8)
    centre = pinched.mean(axis=0)
    for squash in ([1.0, 0.6], [0.6, 1.0]):  # tilted forwards, turned sideways
        tilted = centre + (pinched - centre) * squash
        assert pinch_ratio(tilted) < 1.1 * pinch_ratio(pinched)


def test_hand_returning_open_does_not_drop_the_cube():
    rig = Rig()
    rig.run(seconds=0.5)
    rig.run(seconds=0.5, pinch=1.0)
    rig.run(seconds=0.5, distance=None)
    rig.run(seconds=1.0, pinch=0.0)
    assert rig.teleop.gripper_closed


def test_repositioning_with_an_open_hand_does_not_drop_the_cube():
    rig = Rig()
    tele = rig.teleop
    rig.run(seconds=0.5)
    rig.run(seconds=0.5, pinch=1.0)
    assert tele.gripper_closed
    rig.run(seconds=0.5, pinch=0.0, engaged=False)
    assert tele.gripper_closed
    rig.run(seconds=0.5, pinch=0.0)  # re-engaged with an open hand
    assert tele.gripper_closed
    rig.run(seconds=0.5, pinch=1.0)
    rig.run(seconds=0.5, pinch=0.0)
    assert not tele.gripper_closed


@pytest.mark.parametrize("before, after", [(0.0, 1.0), (1.0, 0.0)])
def test_the_arm_stays_put_forward_and_back_while_the_fingers_move(before, after):
    """A real hand looks larger or smaller as it pinches, which is not depth."""
    rig = Rig()
    rig.run(pinch=before)
    assert np.abs(rig.run(seconds=1.5, pinch=after, distance=0.45)[:, 1]).max() < 1e-9
    assert rig.run(seconds=2.0, pinch=after, distance=0.38)[:, 1].sum() < -0.02  # then it works


def test_sideways_motion_continues_while_the_fingers_move():
    rig = Rig()
    rig.run()
    moved = rig.run(seconds=0.3, pinch=1.0, right=0.05)
    assert moved[:, 0].sum() > 0.01


def test_a_pinch_made_before_engaging_still_grips():
    rig = Rig()
    rig.run(seconds=0.5, pinch=1.0, engaged=False)
    assert not rig.teleop.gripper_closed
    rig.run(seconds=0.1, pinch=1.0)
    assert rig.teleop.gripper_closed

def sweep(cfg, right=0.12, up=0.08, depth=0.08, frames=240):
    calibration = Calibration(cfg)
    for i, a in enumerate(np.linspace(0, 6 * np.pi, frames)):
        points = landmarks(0.5 + depth * np.sin(a / 3), right=right * np.sin(a),
                           up=up * np.cos(a))
        calibration.observe(HandFrame(i / 30, points, 720))
        pinched = landmarks(0.5, pinch=0.8 * (i // 30 % 2))  # tips never quite meet
        calibration.observe_pinch(HandFrame(i / 30, pinched, 720))
    return calibration


def test_calibration_maps_a_sweep_to_the_workspace(tmp_path):
    cfg = load_config()
    gains = sweep(cfg).finish()
    wide = sweep(cfg, right=0.2).finish()
    assert wide.lateral < gains.lateral  # bigger sweeps need less gain
    for name, (low, high) in Calibration.LIMITS.items():
        assert low <= getattr(gains, name) <= high
    save_profile(tmp_path / "c.json", gains)
    assert load_profile(tmp_path / "c.json") == gains


def test_pinch_calibration_separates_this_hands_pinch_from_open():
    profile = sweep(load_config()).finish()
    pinched, opened = pinch_ratio(landmarks(0.5, pinch=0.8)), pinch_ratio(landmarks(0.5))
    assert pinched < profile.pinch_close < profile.pinch_open < opened


def test_pinch_calibration_without_pinching_is_refused():
    calibration = Calibration(load_config())
    for i in range(180):
        calibration.observe_pinch(HandFrame(i / 30, landmarks(0.5), 720))
    with pytest.raises(ValueError, match="wider"):
        calibration.pinch_levels()


def test_steady_motion_stays_even_when_camera_and_control_rates_differ():
    """30 fps into 20 Hz: one frame in some steps, two in others."""
    teleop, t_frame, moves = HandTeleop(load_config()), 0.0, []
    for i in range(1, 101):
        t = i * DT
        while t_frame + 1 / 30 + 0.02 <= t:  # tracking takes 20 ms
            t_frame += 1 / 30
            teleop.observe(HandFrame(t_frame, landmarks(0.5, right=0.05 * t_frame), 720))
        moves.append(teleop.step(t, DT, True)[0])
    steady = np.array(moves[60:])
    assert steady.std() < 0.03 * steady.mean()


@pytest.mark.parametrize("change, message", [
    (dict(right=0.01), "left/right"), (dict(up=0.0, depth=0.05), "up/down"),
    (dict(depth=0.005), "forward/back"), (dict(frames=20), "visible"),
])
def test_poor_calibration_is_refused(change, message):
    with pytest.raises(ValueError, match=message):
        sweep(load_config(), **change).finish()


@pytest.mark.parametrize("content", [None, "not json", "{}", "[1]",
                                     '{"lateral": 99, "vertical": 0.5, "depth": 0.6}',
                                     '{"lateral": 0.7, "vertical": 0.5, "depth": 0.6}',
                                     '{"lateral": 0.7, "vertical": 0.5, "depth": 0.6, '
                                     '"pinched": 0.5, "opened": 0.4}',
                                     # the format before pinch levels were stored
                                     '{"lateral": 0.7, "vertical": 0.5, "depth": 0.6, '
                                     '"pinch_close": 0.25, "pinch_open": 0.33}'])
def test_unusable_calibration_files_are_ignored(tmp_path, content):
    path = tmp_path / "c.json"
    if content is not None:
        path.write_text(content)
    assert load_profile(path) is None


# ---- a simulated person using the clutch to finish the whole task --------------------------

class Person:
    """Looks at the robot, moves a noisy hand to correct what they see, and re-centres the
    hand with the clutch when it leaves its comfortable range."""

    COMFORT = np.array([0.12, 0.08, 0.08])  # right, away from the camera, up

    def __init__(self, env):
        self.env, self.hand = env, np.zeros(3)
        self.phase, self.wait, self.recentre = 0, 0, False
        self.grasp = None

    def act(self):
        env, c, g = self.env, self.env.cube_pos, self.env.target_pos
        above, low = 0.12, 0.022
        goals = [([*c[:2], above], 0, 0), ([*c[:2], low], 0, 4), (None, 1, 10),
                 ([*env.ee_pos[:2], above], 1, 0), ([*g[:2], above], 1, 4),
                 ([*g[:2], low + 0.005], 1, 4), (None, 0, 10), ([*g[:2], above], 0, 10**6)]
        goal, pinch, hold = goals[self.phase]
        error = np.zeros(3) if goal is None else np.array(goal) - env.ee_pos
        if np.linalg.norm(error) < 0.008:
            self.wait += 1
            if self.wait > hold:
                self.phase, self.wait = self.phase + 1, 0
        if self.recentre:
            self.hand *= 0.6
            self.recentre = np.abs(self.hand).max() > 0.005
            return self.hand, pinch, False
        # Front camera: right is +y, away is -x.
        wanted = np.array([error[1], -error[0], error[2]])
        self.hand = self.hand + np.clip(0.12 * wanted, -0.012, 0.012)
        self.recentre = bool((np.abs(self.hand) > self.COMFORT).any())
        return self.hand, pinch, not self.recentre


@pytest.mark.parametrize("seed", range(6))
def test_simulated_person_completes_the_task_through_the_hand_pipeline(seed):
    rig = Rig(noise_px=0.7)
    rig.teleop.set_profile(HandProfile(0.8, 0.6, 0.8, 0.01, 0.84))
    env = PickPlaceEnv(rig.cfg)
    env.reset(seed)
    person, clutch_uses, was_engaged = Person(env), 0, False
    for _ in range(1200):  # one minute
        (right, forward, up), pinch, engaged = person.act()
        clutch_uses += engaged and not was_engaged
        was_engaged = engaged
        move = rig.step(distance=0.5 + forward, right=right, up=up, pinch=pinch, engaged=engaged)
        env.step(np.array([-move[1], move[0], move[2], float(rig.teleop.gripper_closed)]))
        if env.is_success():
            break
    assert env.is_success(), f"stuck in phase {person.phase}"
    assert clutch_uses > 1  # the clutch was really exercised


# ---- threads and the app loop --------------------------------------------------------------

class FakeCapture:
    def __init__(self, frames=None):
        self.left, self.released = frames, False

    def read(self):
        time.sleep(0.002)
        if self.left is not None:
            self.left -= 1
            if self.left < 0:
                return False, None
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    def release(self):
        self.released = True


class FakeTracker:
    closed = False

    def detect_all(self, _frame, _t):
        return [landmarks(0.5)]

    def close(self):
        self.closed = True


def test_camera_thread_delivers_every_frame_in_order_and_shuts_down():
    capture, tracker = FakeCapture(), FakeTracker()
    with HandCamera(capture=capture, tracker=tracker) as camera:
        frames, deadline = [], time.time() + 5
        while len(frames) < 10 and time.time() < deadline:
            frames += camera.drain()
            time.sleep(0.005)
        assert camera.preview().shape == (360, 640, 3)
    times = [f.t for f in frames]
    assert len(frames) >= 10 and times == sorted(set(times))
    assert capture.released and tracker.closed
    assert "hand-camera" not in [t.name for t in threading.enumerate()]


def test_camera_failure_reaches_the_main_thread():
    with HandCamera(capture=FakeCapture(frames=2), tracker=FakeTracker()) as camera:
        time.sleep(0.3)
        with pytest.raises(RuntimeError, match="stopped sending frames"):
            camera.drain()


class FakeWindow:
    """The parts of SimWindow the app uses, without a display."""

    def __init__(self):
        self.held, self.presses = set(), []

    def key_down(self, key):
        return key in self.held

    def pop_presses(self):
        presses, self.presses = self.presses, []
        return presses

    def screen_axes(self):
        return np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0])

    def next_camera(self):
        pass

    def on_substep(self):
        pass


def test_app_calibrates_then_follows_then_quits(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(hand_app.time, "perf_counter", lambda: clock[0])
    hand, second = dict(distance=0.5), []

    def frame(t):
        hands = [landmarks(**hand), *second]
        return HandFrame(t, hands[0] if len(hands) == 1 else None, 720, hands)

    class Camera:
        def drain(self):
            clock[0] += DT
            return [frame(clock[0] - DT / 2), frame(clock[0])]

        def preview(self):
            return None

    env, window = PickPlaceEnv(load_config()), FakeWindow()
    app = hand_app.HandControlApp(env, window, Camera(), calibration_file=tmp_path / "c.json")
    start = env.ee_pos
    app.tick()
    assert "CALIBRATION" in window.message

    window.presses.append(glfw.KEY_SPACE)
    for a in np.linspace(0, 6 * np.pi, round(Calibration.SECONDS / DT) + 2):
        hand.update(distance=0.5 + 0.08 * np.sin(a / 3), right=0.12 * np.sin(a),
                    up=0.08 * np.cos(a))
        app.tick()
    assert "2/2" in window.message
    window.presses.append(glfw.KEY_SPACE)
    for i in range(round(Calibration.PINCH_SECONDS / DT) + 2):
        hand.update(distance=0.5, right=0.0, up=0.0, pinch=float(i // 20 % 2))
        app.tick()
    hand.update(pinch=0.0)
    assert (tmp_path / "c.json").exists()
    assert not app.teleop.gripper_closed
    assert np.linalg.norm(env.ee_pos - start) < 0.002  # the arm ignores the sweep

    hand.update(distance=0.5, right=0.0, up=0.0)
    for _ in range(20):
        app.tick()
    assert not app.following

    def show_thumbs_up(seconds=0.6):
        hand["thumbs_up"] = True
        for _ in range(round(seconds / DT)):
            app.tick()
        hand["thumbs_up"] = False
        for _ in range(12):
            app.tick()

    show_thumbs_up()
    assert app.following
    before = env.ee_pos
    hand.update(right=0.05)
    for _ in range(40):
        app.tick()
    moved = env.ee_pos - before
    assert moved[1] > 0.03 and abs(moved[0]) < 0.005 and abs(moved[2]) < 0.005
    assert "FOLLOWING" in window.hud_right

    # With two hands visible the arm waits, even though the control hand moves.
    before = env.ee_pos
    second[:] = [landmarks(0.5, right=-0.3)]
    hand.update(right=0.15, up=0.1)
    for _ in range(20):
        app.tick()
    assert "PAUSED" in window.hud_right
    assert np.linalg.norm(env.ee_pos - before) < 0.015  # only what was already on its way
    second.clear()
    hand.update(right=0.0, up=0.0)
    before = env.ee_pos
    for _ in range(20):
        app.tick()
    assert np.linalg.norm(env.ee_pos - before) < 0.003  # no jump afterwards

    # Stopping with a thumbs-up must not drop what the gripper holds.
    hand.update(pinch=1.0)
    for _ in range(10):
        app.tick()
    assert app.teleop.gripper_closed
    hand.update(pinch=0.0)
    show_thumbs_up()
    assert not app.following and app.teleop.gripper_closed
    before = env.ee_pos
    hand.update(right=0.1)
    for _ in range(20):
        app.tick()
    assert np.linalg.norm(env.ee_pos - before) < 0.002

    window.presses.append(glfw.KEY_SPACE)
    app.tick()
    assert app.following
    app.save_log(tmp_path / "log.npz")
    with np.load(tmp_path / "log.npz") as log:
        assert set(log["hands"]) == {1, 2} and len(log["t"]) == len(log["finger_gap"])

    window.presses.append(glfw.KEY_R)
    app.tick()
    assert app.seed == 1 and not app.teleop.gripper_closed and not app.following
    window.presses.append(glfw.KEY_Q)
    assert app.tick() is False
