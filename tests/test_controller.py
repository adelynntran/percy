import mujoco
import numpy as np
import pytest

from understudy.config import load_config
from understudy.controller import orientation_error
from understudy.env import START_POS, PickPlaceEnv


@pytest.fixture(scope="module")
def env():
    return PickPlaceEnv(load_config())


def drive_to(env, goal, max_steps=100):
    for _ in range(max_steps):
        env.step(np.array([*(goal - env.controller.x_target), 0.0]))
        if np.allclose(env.controller.x_target, goal, atol=1e-6):
            break
    for _ in range(10):
        env.step(np.zeros(4))


def tilt(env):
    return np.linalg.norm(orientation_error(env.data.site("tcp").xmat))


def test_jacobian_matches_finite_differences(env):
    """If this fails, the maths is wrong and nothing downstream can be trusted."""
    env.reset(0)
    ctl, q, eps = env.controller, env.controller.q_target, 1e-6
    ctl.pose_error(q, np.zeros(3))
    jac = np.zeros((3, env.model.nv))
    mujoco.mj_jacSite(env.model, ctl.data, jac, None, ctl.site)
    for i in range(7):
        dq = np.eye(7)[i] * eps
        numeric = (ctl.pose_error(q - dq, np.zeros(3)) - ctl.pose_error(q + dq, np.zeros(3)))
        np.testing.assert_allclose(jac[:, ctl.dadr[i]], numeric[:3] / (2 * eps), atol=1e-5)


def test_reaches_whole_workspace_pointing_down(env):
    low, high = env.controller.low, env.controller.high
    corners = np.array(np.meshgrid(*zip(low, high))).T.reshape(-1, 3)
    for goal in corners:
        env.reset(cube_xy=np.array([-0.15, 0.4]))  # cube out of the way
        drive_to(env, goal)
        assert np.linalg.norm(env.ee_pos - goal) < 0.002, goal
        assert tilt(env) < np.deg2rad(1), goal


def test_target_is_clamped_to_workspace(env):
    env.reset(cube_xy=np.array([-0.15, 0.4]))
    for _ in range(100):
        env.step(np.array([0, 0, -1.0, 0]))
    assert env.controller.x_target[2] == pytest.approx(env.controller.low[2])
    assert env.ee_pos[2] > 0.01


def test_speed_limit(env):
    env.reset(0)
    env.step(np.array([10.0, 10.0, 0, 0]))
    moved = np.linalg.norm(env.controller.x_target - START_POS)
    assert moved == pytest.approx(env.cfg.controller.max_delta)


def test_holds_still_without_commands(env):
    env.reset(0)
    start = env.ee_pos
    for _ in range(100):
        env.step(np.zeros(4))
    assert np.linalg.norm(env.ee_pos - start) < 1e-3
