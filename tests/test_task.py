import numpy as np
import pytest

from understudy.config import load_config
from understudy.env import PickPlaceEnv
from understudy.scripted import run_scripted_episode


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv(load_config())


def test_scripted_pick_and_place_from_random_positions(env):
    failed = [seed for seed in range(30) if not run_scripted_episode(env, seed)]
    assert not failed, f"failed seeds: {failed}"


def test_held_cube_does_not_slip(env):
    """Grasp, lift, then hold for 10 simulated seconds."""
    env.reset(cube_xy=np.array([0.5, 0.0]))
    goal = np.array([0.5, 0.0, 0.02])
    while np.linalg.norm(goal - env.controller.x_target) > 1e-6:
        env.step(np.array([*(goal - env.controller.x_target), 0]))
    for _ in range(10):
        env.step(np.array([0, 0, 0, 1.0]))
    for _ in range(15):
        env.step(np.array([0, 0, 0.01, 1.0]))
    offset = env.cube_pos - env.ee_pos
    assert env.cube_pos[2] > 0.15
    for _ in range(200):
        env.step(np.array([0, 0, 0, 1.0]))
    assert np.linalg.norm(env.cube_pos - env.ee_pos - offset) < 0.001


def test_same_seed_gives_identical_trajectory(env):
    def rollout():
        run_scripted_episode(env, seed=7)
        return env.data.qpos.copy()

    np.testing.assert_array_equal(rollout(), rollout())


def test_success_needs_release_and_position(env):
    target = env.target_pos[:2]
    for cube_xy, expected in [(target, True), (target + [0.025, 0], True),
                              (target + [0.035, 0], False), (np.array([0.5, 0.0]), False)]:
        env.reset(cube_xy=cube_xy)
        env.step(np.zeros(4))
        assert env.is_success() is expected, cube_xy


def test_spawns_stay_inside_region_and_differ(env):
    s, spawns = env.cfg.scene, []
    for seed in range(100):
        env.reset(seed)
        spawns.append(env.cube_pos[:2])
    spawns = np.array(spawns)
    assert (spawns >= [s.spawn_x[0], s.spawn_y[0]]).all()
    assert (spawns <= [s.spawn_x[1], s.spawn_y[1]]).all()
    assert len(np.unique(spawns, axis=0)) == 100
