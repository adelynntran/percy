import json

import numpy as np
import pytest

from understudy.config import load_config
from understudy.demos import (
    Episode, EpisodeMeta, EpisodeRecorder, episode_paths, load_episode, save_episode,
)
from understudy.env import OBSERVATION_DIM, OBSERVATION_LAYOUT, PickPlaceEnv
from understudy.scripted import ScriptedPickPlace

SEED = 3


def block(observation, name):
    names = list(OBSERVATION_LAYOUT)
    start = sum(OBSERVATION_LAYOUT[n] for n in names[:names.index(name)])
    return observation[..., start:start + OBSERVATION_LAYOUT[name]]


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv(load_config())


@pytest.fixture(scope="module")
def recorded(env):
    """A scripted episode plus the exact final simulator state."""
    env.reset(SEED)
    start = block(env.observation(), "cube_pos"), block(env.observation(), "cube_quat")
    expert, recorder = ScriptedPickPlace(env), EpisodeRecorder()
    while not env.is_success():
        assert len(recorder) < 400
        action = expert.act()
        recorder.add(env.observation(), action, env.data.time)
        env.step(action)
    meta = EpisodeMeta(SEED, np.concatenate(start).tolist(), True, env.cfg.sim.control_hz,
                       "scripted")
    return recorder.finish(meta), env.data.qpos.copy()


def small_episode(**changes):
    parts = dict(
        observations=np.zeros((3, OBSERVATION_DIM)), actions=np.zeros((3, 4)),
        timestamps=np.arange(3) * 0.05,
        meta=EpisodeMeta(0, [0.5, 0, 0.02, 1, 0, 0, 0], True, 20, "scripted"),
    )
    return Episode(**{**parts, **changes})


def test_observation_matches_simulator(env):
    env.reset(SEED)
    env.step(np.array([0.01, 0.0, 0.0, 1.0]))
    obs = env.observation()
    assert obs.shape == (OBSERVATION_DIM,)
    np.testing.assert_array_equal(block(obs, "ee_pos"), env.ee_pos)
    np.testing.assert_array_equal(block(obs, "ee_target"), env.controller.x_target)
    np.testing.assert_array_equal(block(obs, "cube_minus_ee"), env.cube_pos - env.ee_pos)
    np.testing.assert_array_equal(block(obs, "target_minus_cube"), env.target_pos - env.cube_pos)
    np.testing.assert_allclose(np.linalg.norm(block(obs, "cube_quat")), 1.0)
    assert block(obs, "gripper_width")[0] == env.gripper_width


def test_round_trip_is_exact(recorded, tmp_path):
    episode, _ = recorded
    loaded = load_episode(save_episode(tmp_path, episode))
    for name in ("observations", "actions", "timestamps"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(episode, name))
    assert loaded.meta == episode.meta


def test_replaying_a_loaded_episode_reproduces_it(env, recorded, tmp_path):
    episode, final_qpos = recorded
    loaded = load_episode(save_episode(tmp_path, episode))
    env.reset(loaded.meta.seed)
    for observation, action in zip(loaded.observations, loaded.actions):
        np.testing.assert_array_equal(env.observation(), observation)
        env.step(action)
    np.testing.assert_array_equal(env.data.qpos, final_qpos)
    assert env.is_success()


def test_files_are_numbered_and_never_overwritten(tmp_path):
    paths = [save_episode(tmp_path, small_episode()) for _ in range(3)]
    assert [p.name for p in paths] == [f"episode_000{i}.npz" for i in range(3)]
    paths[1].unlink()  # a discarded demo leaves a gap, which must not be refilled
    assert save_episode(tmp_path, small_episode()).name == "episode_0003.npz"
    assert len(episode_paths(tmp_path)) == 3
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("changes", [
    dict(actions=np.zeros((2, 4))),
    dict(observations=np.full((3, OBSERVATION_DIM), np.nan)),
    dict(actions=np.full((3, 4), 0.5)),
    dict(timestamps=np.zeros(3)),
    dict(meta=EpisodeMeta(0, [0.5, 0, 0.02, 1, 0, 0, 0], True, 20, "unknown")),
])
def test_bad_episodes_are_not_saved(tmp_path, changes):
    with pytest.raises(ValueError):
        save_episode(tmp_path, small_episode(**changes))
    assert not list(tmp_path.iterdir())


def test_empty_recording_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        EpisodeRecorder().finish(small_episode().meta)


@pytest.mark.parametrize("field, value, message", [
    ("format_version", 99, "format version"),
    ("observation_layout", json.dumps(dict(reversed(OBSERVATION_LAYOUT.items()))), "layout"),
])
def test_incompatible_files_are_refused(tmp_path, field, value, message):
    path = save_episode(tmp_path, small_episode())
    with np.load(path) as f:
        content = dict(f)
    np.savez(path, **{**content, field: value})
    with pytest.raises(ValueError, match=message):
        load_episode(path)
