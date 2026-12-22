"""The success map: positions, failure sorting and the checks against chance."""
import numpy as np
import pytest

from percy.config import load_config
from percy.env import PickPlaceEnv
from percy.map_figure import draw_map
from percy.policy_map import (
    Try, check_new_positions, demonstration_effect, load_tries, nearest_distance, position_effect,
    position_grid, rank_correlation, run_try, save_tries, seed_positions, sort_failure,
    success_table,
)
from percy.scripted import ScriptedPickPlace


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def env(cfg):
    return PickPlaceEnv(cfg)


def make_try(**changes):
    return Try(**{**dict(policy="a", cube_x=0.5, cube_y=0.0, success=False, seconds=120.0,
                         height=0.1, distance=0.2, held=False, hand_motion=0.1), **changes})


def test_grid_covers_the_spawn_region_evenly(cfg):
    grid = position_grid(cfg, 0.025)
    assert grid.shape == (96, 2) and len(np.unique(grid.round(9), axis=0)) == 96
    np.testing.assert_allclose(grid.min(axis=0), [0.4125, -0.1875])
    np.testing.assert_allclose(grid.max(axis=0), [0.5875, 0.0875])
    with pytest.raises(ValueError, match="do not fit"):
        position_grid(cfg, 0.03)


def test_positions_from_demonstrations_are_refused(env):
    demos = seed_positions(env, range(3))
    env.reset(2)
    np.testing.assert_array_equal(demos[2], env.cube_pos[:2])
    check_new_positions(demos + 0.002, demos)
    with pytest.raises(ValueError, match="from a demonstration"):
        check_new_positions(np.array([[0.4, -0.2], demos[1] + 0.0005]), demos)


@pytest.mark.parametrize("changes, expected", [
    (dict(height=0.0), ("kept moving", "never lifted the cube")),
    (dict(height=0.0, hand_motion=0.001), ("froze", "never lifted the cube")),
    (dict(height=0.0, distance=0.05), ("kept moving", "never lifted the cube")),
    (dict(distance=0.05), ("kept moving", "ended near the target")),
    (dict(distance=0.2), ("kept moving", "ended elsewhere")),
    (dict(distance=0.02, held=True, hand_motion=0.0), ("froze", "held it over the target")),
    (dict(distance=0.02), ("kept moving", "ended near the target")),
    (dict(distance=0.05, held=True), ("kept moving", "ended near the target")),
    (dict(distance=0.2, held=True), ("kept moving", "ended elsewhere")),
])
def test_failures_are_sorted(changes, expected):
    assert sort_failure(make_try(**changes), 0.03) == expected


def test_a_success_is_not_a_failure():
    with pytest.raises(ValueError):
        sort_failure(make_try(success=True), 0.03)


class Scripted:
    """The scripted task, standing still from step `stop` on."""

    def __init__(self, env, stop=10**9):
        self.expert, self.stop, self.steps, self.grip = ScriptedPickPlace(env), stop, 0, 0.0

    def plan(self, observation):
        self.steps += 1
        if self.steps > self.stop:
            return np.array([[0, 0, 0, self.grip]])
        action = self.expert.act()
        self.grip = action[3]
        return action[None]


def test_tries_in_the_simulator(env):
    xy = (0.5125, -0.0125)
    done = run_try(env, Scripted(env), "script", xy, 15.0)
    assert done.success and done.height > 0.05 and done.distance < 0.03 and not done.held
    assert (done.cube_x, done.cube_y) == xy
    # Stops above the cube, then with the cube in the air.
    early = run_try(env, Scripted(env, stop=5), "script", xy, 15.0)
    assert sort_failure(early, 0.03) == ("froze", "never lifted the cube")
    held = run_try(env, Scripted(env, stop=42), "script", xy, 15.0)
    assert held.held and sort_failure(held, 0.03) == ("froze", "ended elsewhere")


def test_tries_survive_the_csv(tmp_path):
    tries = [make_try(cube_x=0.4125), make_try(success=True, held=True, distance=1 / 3)]
    save_tries(tmp_path / "t.csv", tries)
    assert load_tries(tmp_path / "t.csv") == tries


def test_success_table_needs_every_combination():
    tries = [make_try(policy=p, cube_x=x, success=p == "b") for p in "ba" for x in (0.5, 0.4)]
    positions, table, names = success_table(tries)
    assert names == ["a", "b"] and positions[:, 0].tolist() == [0.4, 0.5]
    assert table.tolist() == [[0, 0], [1, 1]]
    with pytest.raises(ValueError, match="every policy"):
        success_table(tries[:3])


def test_position_effect_tells_a_pattern_from_luck():
    rng = np.random.default_rng(0)
    luck = (rng.random((10, 96)) < 0.4).astype(float)
    pattern = (rng.random((10, 96)) < np.linspace(0, 0.8, 96)).astype(float)
    assert position_effect(luck, 500)[2] > 0.05
    assert position_effect(pattern, 500)[2] < 0.01
    # Good and bad networks alone are not a pattern on the table.
    uneven = (rng.random((10, 96)) < np.linspace(0, 1, 10)[:, None]).astype(float)
    assert position_effect(uneven, 500)[2] > 0.05


def test_rank_correlation_handles_ties():
    assert rank_correlation(np.array([1, 2, 3, 9]), np.array([0, 1, 5, 6])) == pytest.approx(1)
    assert rank_correlation(np.array([1, 1, 2, 2]), np.array([3, 3, 0, 0])) == pytest.approx(-1)


def test_demonstration_effect_finds_a_real_link_only(cfg):
    grid, rng = position_grid(cfg, 0.025), np.random.default_rng(1)
    demos = np.column_stack([rng.uniform(0.4, 0.6, 21), rng.uniform(-0.2, 0.1, 21)])
    r, p = demonstration_effect(grid, -nearest_distance(grid, demos), demos, cfg, draws=200)
    assert r == pytest.approx(-1) and p < 0.01
    _, p = demonstration_effect(grid, grid[:, 0], demos, cfg, draws=200)  # depends on x only
    assert p > 0.05


def test_a_harder_side_is_not_taken_for_a_lack_of_demonstrations(cfg):
    """All demonstrations are on the right, and success only depends on left or right."""
    grid, rng = position_grid(cfg, 0.025), np.random.default_rng(1)
    demos = np.column_stack([rng.uniform(0.4, 0.6, 21), rng.uniform(0.0, 0.1, 21)])
    share = grid[:, 1] + rng.normal(0, 0.03, len(grid))
    assert demonstration_effect(grid, share, demos, cfg, draws=200)[1] < 0.05
    assert demonstration_effect(grid, share, demos, cfg, remove_trend=True, draws=200)[1] > 0.05


def test_the_picture_is_written(cfg, tmp_path):
    tries = [make_try(policy=p, cube_x=x, cube_y=y, success=x > 0.5, height=float(y > 0))
             for p in "ab" for x, y in position_grid(cfg, 0.05)]
    draw_map(tmp_path / "m.png", tries, np.array([[0.5, 0.0]]), 0.05, cfg, "caption")
    assert (tmp_path / "m.png").stat().st_size > 10_000
