"""Recording demonstrations, driven by a simulated person instead of a webcam."""
import glfw
import numpy as np
import pytest
from synthetic_hand import landmarks
from test_teleop import DT, FakeWindow, Person

from percy import collect, hand_app
from percy.camera import HandFrame
from percy.config import load_config
from percy.demos import episode_paths, load_episode, observation_block, replay_error
from percy.env import PickPlaceEnv
from percy.teleop import HandProfile, save_profile


class Session:
    """A CollectApp with a fake clock, camera and window."""

    def __init__(self, tmp_path, monkeypatch, cfg=None):
        self.clock = 100.0
        monkeypatch.setattr(hand_app.time, "perf_counter", lambda: self.clock)
        monkeypatch.setattr(hand_app, "SESSION_FILE", tmp_path / "log.npz")
        save_profile(tmp_path / "c.json", HandProfile(0.8, 0.6, 0.8, 0.01, 0.84))
        self.hand = dict(distance=0.5)
        self.steps, self.every = 0, 1  # the camera delivers in every n-th step
        self.dir = tmp_path / "demos"
        self.env, self.window = PickPlaceEnv(cfg or load_config()), FakeWindow()
        self.app = collect.CollectApp(self.env, self.window, self, self.dir, goal=20,
                                      calibration_file=tmp_path / "c.json")

    def drain(self):
        frames = []
        self.steps += 1
        if self.steps % self.every:
            self.clock += DT
            return []
        for _ in range(2):
            self.clock += DT / 2
            points = landmarks(**self.hand)
            frames.append(HandFrame(self.clock, points, 720, [points]))
        return frames

    def preview(self):
        return None

    def press(self, key):
        self.window.presses.append(key)
        self.app.tick()

    def ticks(self, n):
        for _ in range(n):
            self.app.tick()

    def complete_task(self):
        """Works like a person: steers, and uses SPACE to re-centre the hand."""
        person = Person(self.env)
        for _ in range(1200):
            (right, forward, up), pinch, engaged = person.act()
            self.hand = dict(distance=0.5 + forward, right=right, up=up, pinch=pinch)
            if engaged != self.app.following:
                self.window.presses.append(glfw.KEY_SPACE)
            self.app.tick()
            if self.app._finished is not None:
                return
        raise AssertionError(f"stuck in phase {person.phase}")


def test_a_finished_task_saves_itself_and_replays_exactly(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    for i in range(2):
        s.complete_task()
        assert "SUCCESS" in " ".join(s.app.task_message())
        assert len(episode_paths(s.dir)) == i
        s.ticks(round(s.app.REVIEW_SECONDS / DT) + 2)
        assert len(episode_paths(s.dir)) == i + 1 and s.app.seed == i + 1
        assert not s.app.following and not s.app.teleop.gripper_closed

    fresh = PickPlaceEnv(load_config())
    for i, path in enumerate(episode_paths(s.dir)):
        episode = load_episode(path)
        assert replay_error(fresh, episode) is None
        assert (episode.meta.seed, episode.meta.source, episode.meta.success) == (i, "human", True)
        assert 0 < episode.engaged.sum() < len(episode)  # pauses are kept but marked
        paused = episode.actions[~episode.engaged]
        assert not paused[:, :3].any()
        start = observation_block(episode.observations[0], "cube_pos")
        np.testing.assert_array_equal(episode.meta.cube_start_pose[:3], start)


def test_a_slow_camera_warns_and_is_stored(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    s.ticks(40)
    assert "SLOW" not in s.window.message
    s.every = 5  # 8 fps
    s.ticks(40)
    assert "SLOW CAMERA: 8 fps" in s.window.message
    s.every = 10**9  # no frames at all
    s.ticks(40)
    assert "SLOW CAMERA: 0 fps" in s.window.message
    s.every = 1
    s.ticks(40)
    assert "SLOW" not in s.window.message

    s.complete_task()
    assert s.app._finished.meta.slow_camera == 0 and "CHOPPY" not in s.window.message
    s.press(glfw.KEY_D)
    monkeypatch.setattr(s.app, "MIN_FPS", 1000.0)  # every frame rate is too slow
    s.complete_task()
    s.ticks(1)
    assert "CHOPPY" in s.window.message
    s.press(glfw.KEY_S)
    assert load_episode(episode_paths(s.dir)[0]).meta.slow_camera == 1


def test_discarding_repeats_the_same_cube(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    cube = s.env.cube_pos
    s.complete_task()
    s.press(glfw.KEY_D)
    s.ticks(100)
    assert not episode_paths(s.dir) and s.app.seed == 0
    np.testing.assert_allclose(s.env.cube_pos[:2], cube[:2], atol=1e-4)
    s.complete_task()  # and the second attempt is a clean recording
    s.press(glfw.KEY_S)
    assert replay_error(PickPlaceEnv(load_config()), load_episode(episode_paths(s.dir)[0])) is None


def test_unfinished_work_cannot_be_saved(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    s.press(glfw.KEY_SPACE)
    s.ticks(20)
    s.press(glfw.KEY_S)
    assert not episode_paths(s.dir) and "Not finished" in s.window.message


def test_a_new_session_continues_and_fills_gaps(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    for _ in range(3):
        s.complete_task()
        s.press(glfw.KEY_S)
    assert (Session(tmp_path, monkeypatch).app.saved, s.app.seed) == (3, 3)
    episode_paths(s.dir)[1].unlink()  # a demonstration deleted by hand
    again = Session(tmp_path, monkeypatch)
    assert (again.app.saved, again.app.seed) == (2, 1)
    again.complete_task()
    again.press(glfw.KEY_S)
    assert (again.app.saved, again.app.seed) == (3, 3)  # not position 2 a second time


def test_other_settings_are_refused(tmp_path, monkeypatch):
    s = Session(tmp_path, monkeypatch)
    s.complete_task()
    s.press(glfw.KEY_S)
    cfg = load_config()
    cfg.controller.max_delta = 0.01
    with pytest.raises(SystemExit, match="different settings"):
        Session(tmp_path, monkeypatch, cfg)
