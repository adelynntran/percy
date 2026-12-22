"""Training, checkpoints and autonomous attempts, on scripted demonstrations."""
import glfw
import numpy as np
import pytest
import torch
from test_teleop import FakeWindow

from percy.config import load_config
from percy.demos import recording_settings, save_episode
from percy.env import OBSERVATION_DIM, PickPlaceEnv
from percy.policy import BCPolicy, load_checkpoint
from percy.policy_app import PolicyApp
from percy.rollout import Attempt, run_attempts
from percy.scripted import ScriptedPickPlace, record_scripted_episode
from percy.train import load_demonstrations, split_episodes, steering_steps, train


@pytest.fixture(scope="module")
def cfg():
    cfg = load_config()
    cfg.training.steps, cfg.training.hidden = 300, [64, 64]
    return cfg


@pytest.fixture(scope="module")
def env(cfg):
    return PickPlaceEnv(cfg)


@pytest.fixture(scope="module")
def episodes(env):
    return [record_scripted_episode(env, seed) for seed in range(6)]


@pytest.fixture(scope="module")
def checkpoint(episodes, cfg):
    return train(episodes, cfg)


class ScriptedPolicy:
    """Stands in for the network, to test the rollout without depending on training luck."""

    def __init__(self, env):
        self.expert = ScriptedPickPlace(env)

    def plan(self, observation):
        return self.expert.act()[None]


def seeds(episodes):
    return [e.meta.seed for e in episodes]


def test_split_is_by_episode_repeatable_and_limited(episodes):
    training, validation = split_episodes(episodes, 0.1, seed=0)
    assert len(training) == 5 and len(validation) == 1
    assert sorted(seeds(training) + seeds(validation)) == list(range(6))
    again = split_episodes(episodes, 0.1, seed=0)
    assert (seeds(training), seeds(validation)) == tuple(map(seeds, again))
    training, validation = split_episodes(episodes, 0.1, seed=0, count=3)
    assert len(training) == 2 and len(validation) == 1
    for count in (0, 1, 7):
        with pytest.raises(ValueError, match="cannot use"):
            split_episodes(episodes, 0.1, seed=0, count=count)


def test_only_steering_steps_are_used_and_chunks_skip_pauses(env):
    episode = record_scripted_episode(env, 0)
    episode.engaged[10:20] = False
    observations, chunks = steering_steps([episode], chunk=4)
    assert len(observations) == len(chunks) == len(episode) - 10
    np.testing.assert_array_equal(observations[10], episode.observations[20])
    np.testing.assert_array_equal(chunks[9], episode.actions[[9, 20, 21, 22]])
    np.testing.assert_array_equal(chunks[-1][0], episode.actions[-1])
    assert not chunks[-1][1:, :3].any()  # past the end the arm stays put
    assert (chunks[-1][1:, 3] == episode.actions[-1, 3]).all()


def test_normalization_uses_the_training_split_and_survives_constant_inputs(
        checkpoint, episodes):
    training = [e for e in episodes if e.meta.seed in checkpoint.train_seeds]
    observations, _ = steering_steps(training, 1)
    policy = checkpoint.policy
    np.testing.assert_allclose(policy.obs_mean, observations.mean(axis=0), atol=1e-6)
    varies = observations.std(axis=0) > 1e-4
    assert not varies.all()  # the target never moves
    np.testing.assert_allclose(policy.obs_std[varies], observations.std(axis=0)[varies], rtol=1e-4)
    assert (policy.obs_std[~varies] == 1).all()


def test_training_learns_and_is_repeatable(checkpoint, episodes, cfg):
    x, y = (torch.tensor(a, dtype=torch.float32) for a in steering_steps(episodes, 1))
    always_average = 1.0  # the loss on normalized deltas of a policy that ignores its input
    assert checkpoint.history[-1]["train_delta"] < 0.5 * always_average
    assert checkpoint.history[-1]["train_grip"] < 0.2
    weights = train(episodes, cfg).policy.state_dict()
    for name, value in checkpoint.policy.state_dict().items():
        assert torch.equal(value, weights[name]), name


def test_checkpoint_round_trip(checkpoint, episodes, cfg, tmp_path):
    checkpoint.save(tmp_path / "p.pt")
    loaded = load_checkpoint(tmp_path / "p.pt", cfg)
    observation = episodes[0].observations[30]
    plan = loaded.policy.plan(observation)
    assert plan.shape == (cfg.training.chunk, 4) and np.isin(plan[:, 3], (0, 1)).all()
    np.testing.assert_array_equal(plan, checkpoint.policy.plan(observation))
    for name in ("source", "seed", "train_seeds", "validation_seeds", "training", "settings",
                 "history"):
        assert getattr(loaded, name) == getattr(checkpoint, name), name
    assert loaded.source == "scripted" and "SCRIPTED" in loaded.describe()
    assert loaded.seen_seeds == set(range(6))
    assert loaded.settings == recording_settings(cfg)


def test_checkpoint_refuses_other_settings(checkpoint, tmp_path):
    checkpoint.save(tmp_path / "p.pt")
    other = load_config()
    other.controller.max_delta = 0.01
    with pytest.raises(ValueError, match="controller.max_delta"):
        load_checkpoint(tmp_path / "p.pt", other)


def test_demonstrations_that_do_not_belong_together_are_refused(episodes, cfg, tmp_path):
    with pytest.raises(ValueError, match="no demonstrations"):
        load_demonstrations(tmp_path, cfg)
    path = save_episode(tmp_path, episodes[0])
    other = load_config()
    other.task.success_radius = 0.1
    with pytest.raises(ValueError, match="task.success_radius"):
        load_demonstrations(tmp_path, other)
    second = save_episode(tmp_path, episodes[0])
    with pytest.raises(ValueError, match="same cube position"):
        load_demonstrations(tmp_path, cfg)
    second.unlink()
    human = load_demonstrations(tmp_path, cfg)[0]
    human.meta.seed, human.meta.source = 99, "human"
    save_episode(tmp_path, human)
    with pytest.raises(ValueError, match="mixes human and scripted"):
        load_demonstrations(tmp_path, cfg)
    assert path.exists()


def test_attempt_ends_in_success_or_timeout(env):
    attempt = Attempt(env, ScriptedPolicy(env), 10_000)
    while attempt.result is None:
        attempt.step()
    assert attempt.result == "success" and env.is_success()
    attempt = Attempt(env, ScriptedPolicy(env), 10_000, max_seconds=1.0)
    for _ in range(20):
        assert attempt.result is None
        attempt.step()
    assert attempt.result == "timeout"


def test_a_plan_is_carried_out_before_looking_again(env):
    class Counter:
        looks = 0

        def plan(self, observation):
            self.looks += 1
            assert observation.shape == (OBSERVATION_DIM,)
            return np.zeros((8, 4))

    policy = Counter()
    attempt = Attempt(env, policy, 0)
    for _ in range(9):
        attempt.step()
    assert policy.looks == 2
    attempt.look_again()
    attempt.step()
    assert policy.looks == 3


def test_training_positions_cannot_be_used_for_testing(env, checkpoint):
    with pytest.raises(ValueError, match=r"\[5\]"):
        run_attempts(env, checkpoint, range(5, 7))


@pytest.fixture
def app(env, checkpoint):
    app = PolicyApp(env, FakeWindow(), checkpoint, max_seconds=15.0)
    app.attempt.policy = ScriptedPolicy(env)
    return app


def press(app, key):
    app.window.presses.append(key)
    return app.tick()


def test_window_starts_paused_and_p_switches(app):
    start = app.env.ee_pos
    for _ in range(10):
        app.tick()
    assert app.attempt.steps == 0 and "PAUSED" in app.window.message
    np.testing.assert_allclose(app.env.ee_pos, start, atol=1e-3)
    press(app, glfw.KEY_P)
    assert app.attempt.steps == 1 and "POLICY DRIVING" in app.window.message
    assert "10000" in app.window.hud_right and "SCRIPTED" in app.window.hud_right
    press(app, glfw.KEY_P)
    assert app.attempt.steps == 1 and "PAUSED" in app.window.message


def test_window_shows_success_then_moves_on(app):
    press(app, glfw.KEY_P)
    while app.attempt.result is None:
        app.tick()
    assert "SUCCESS" in app.window.message
    press(app, glfw.KEY_N)
    assert app.attempt.seed == 10_001 and app.attempt.result is None
    app.max_seconds = 0.1
    press(app, glfw.KEY_R)
    app.tick()
    assert app.attempt.seed == 10_001 and "TIMEOUT" in app.window.message
    assert press(app, glfw.KEY_Q) is False


def test_pausing_keeps_hold_of_the_cube(app):
    press(app, glfw.KEY_P)
    while app.env.cube_pos[2] < 0.1:
        app.tick()
    press(app, glfw.KEY_P)
    for _ in range(40):
        app.tick()
    assert app.env.cube_pos[2] > 0.1
