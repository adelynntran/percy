"""Velocity feedforward must keep removing the servo lag."""
import numpy as np
import pytest

from understudy.config import load_config
from understudy.env import PickPlaceEnv

SPEED, DISTANCE = 0.2, 0.15  # m/s, m
MAX_LAG_WITH_FEEDFORWARD = 0.001  # m. Measured 0.31 to 0.34 mm; about 20 mm without.
DIRECTIONS = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, -1]}


def worst_lag(env: PickPlaceEnv, direction: list[int]) -> float:
    """Largest |target - hand| after each control step, over the second half of a move."""
    env.reset(cube_xy=np.array([-0.15, 0.4]))  # cube out of the way
    steps = round(DISTANCE / (SPEED * env.dt))
    action = np.array([*(np.array(direction) * SPEED * env.dt), 0.0])
    lags = []
    for _ in range(steps):
        env.step(action)
        lags.append(np.linalg.norm(env.controller.x_target - env.ee_pos))
    return max(lags[steps // 2:])


@pytest.fixture(scope="module")
def envs():
    # "shipped" uses the default config untouched, so turning feedforward off there fails too.
    off = load_config()
    off.controller.velocity_feedforward = False
    return {"shipped": PickPlaceEnv(load_config()), "off": PickPlaceEnv(off)}


@pytest.mark.parametrize("axis", DIRECTIONS)
def test_feedforward_removes_tracking_lag(envs, axis):
    with_ff = worst_lag(envs["shipped"], DIRECTIONS[axis])
    without_ff = worst_lag(envs["off"], DIRECTIONS[axis])
    assert with_ff < MAX_LAG_WITH_FEEDFORWARD
    assert without_ff > 10 * with_ff
