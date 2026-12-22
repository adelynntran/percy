"""Hand-size depth control on synthetic landmarks. No webcam or MediaPipe model needed."""
import math

import numpy as np
import pytest
from synthetic_hand import landmarks

from percy.config import load_config
from percy.depth import DepthControl
from percy.filters import OneEuroFilter
from percy.hand import SIZE_METRICS, hand_size

DT = 0.05


class Rig:
    """Runs camera and control in lockstep and adds up the commanded motion."""

    def __init__(self, **overrides):
        self.cfg = load_config().depth
        for name, value in overrides.items():
            setattr(self.cfg, name, value)
        self.control = DepthControl(self.cfg)
        self.t = self.position = 0.0

    def run(self, distance, seconds=2.0, engaged=True, key=0):
        """distance: metres, or None for no hand. Returns the motion of each step."""
        moves = []
        for _ in range(round(seconds / DT)):
            self.t += DT
            size = None if distance is None else hand_size(landmarks(distance), self.cfg.metric)
            self.control.observe(size, self.t)
            moves.append(self.control.step(self.t, DT, engaged, key))
        self.position += sum(moves)
        return np.array(moves)


@pytest.mark.parametrize("metric", SIZE_METRICS)
def test_size_is_inverse_to_distance_and_ignores_roll_and_pinch(metric):
    near, far = hand_size(landmarks(0.4), metric), hand_size(landmarks(0.8), metric)
    assert near / far == pytest.approx(2.0)
    assert hand_size(landmarks(0.4, roll=0.7), metric) == pytest.approx(near)
    assert hand_size(landmarks(0.4, pinch=1.0), metric) == pytest.approx(near)


@pytest.mark.parametrize("metric", SIZE_METRICS)
def test_hand_towards_camera_brings_the_robot_closer_by_gain_times_log_ratio(metric):
    rig = Rig(metric=metric, hold=0.0)
    rig.run(0.5)
    rig.run(0.4, seconds=5)
    assert rig.position == pytest.approx(-rig.cfg.gain * math.log(0.5 / 0.4), rel=1e-3)
    rig.run(0.5, seconds=5)
    assert rig.position == pytest.approx(0.0, abs=1e-3)


def test_tilting_the_hand_barely_moves_the_robot():
    """Reaching forwards tips the hand, which must not read as forward/back motion."""
    flat = landmarks(0.5)
    centre = flat.mean(axis=0)
    for squash in ([1.0, 0.75], [0.75, 1.0]):  # tipped forwards, turned sideways
        tilted = centre + (flat - centre) * squash
        change = math.log(hand_size(tilted, "palm_max") / hand_size(flat, "palm_max"))
        assert abs(change) < 0.02


def test_small_wobbles_do_not_move_the_arm_but_a_real_move_does():
    rig = Rig()
    rig.run(0.5)
    wobble = 0.8 * rig.cfg.hold / rig.cfg.gain
    for sign in (1, -1, 1, -1):
        assert not rig.run(0.5 * math.exp(sign * wobble), seconds=0.5).any()
    rig.run(0.4, seconds=5)
    moved = rig.cfg.gain * math.log(0.5 / 0.4) - rig.cfg.hold
    assert rig.position == pytest.approx(-moved, rel=1e-2)


def test_speed_limit():
    rig = Rig()
    rig.run(0.6)
    moves = rig.run(0.3)
    assert moves.min() == pytest.approx(-rig.cfg.max_speed * DT)


def test_clutch_lets_the_hand_reposition():
    rig = Rig()
    rig.run(0.5)
    assert not rig.run(0.35, engaged=False).any()
    assert np.abs(rig.run(0.35)).max() < 1e-3  # re-engaging does not jump


def test_losing_the_hand_stops_and_does_not_jump_on_return():
    rig = Rig()
    rig.run(0.5)
    rig.run(None, seconds=0.5)
    assert not rig.run(None).any()
    assert np.abs(rig.run(0.35)).max() < 1e-9


def test_brief_dropout_keeps_the_reference():
    rig = Rig(hold=0.0)
    rig.run(0.5)
    rig.run(None, seconds=0.1)
    rig.run(0.4, seconds=5)
    assert rig.position == pytest.approx(-rig.cfg.gain * math.log(0.5 / 0.4), rel=1e-3)


@pytest.mark.parametrize("distance", [None, 0.5])
def test_keys_work_in_hand_mode_with_or_without_a_hand(distance):
    rig = Rig()
    rig.run(distance)
    assert rig.run(distance, seconds=1, key=1).sum() == pytest.approx(rig.cfg.key_speed)
    assert rig.run(distance, seconds=1, key=-1).sum() == pytest.approx(-rig.cfg.key_speed)


def test_hand_resumes_without_a_jump_after_a_key():
    rig = Rig()
    rig.run(0.5)
    rig.run(0.35, key=1)
    assert np.abs(rig.run(0.35)).max() < 1e-3


def test_keys_mode_ignores_the_hand_and_keys_need_the_clutch():
    rig = Rig(source="keys")
    rig.run(0.5)
    assert not rig.run(0.3).any()
    assert not rig.run(0.3, engaged=False, key=1).any()
    assert rig.control.toggle_source() == "hand"
    rig.run(0.3)
    assert rig.run(0.25).sum() < 0


@pytest.mark.parametrize("size", [0.0, -1.0, float("nan"), float("inf")])
def test_unusable_sizes_count_as_no_hand(size):
    control = DepthControl(load_config().depth)
    control.observe(size, 1.0)
    assert not control.hand_visible(1.0)
    assert control.step(1.0, DT, engaged=True) == 0.0


@pytest.mark.parametrize("field", ["source", "metric"])
def test_bad_config_is_rejected(field):
    with pytest.raises(ValueError, match=field):
        Rig(**{field: "nonsense"})


def test_one_euro_filter_cuts_jitter_and_beta_cuts_lag():
    t = np.arange(300) / 30
    noise = np.random.default_rng(0).normal(0, 0.01, len(t))
    still = OneEuroFilter(1.0, 0.0, 1.0)
    out = np.array([still(x, ti) for x, ti in zip(noise, t)])
    assert out[30:].std() < 0.5 * noise.std()

    def ramp_lag(beta):
        f = OneEuroFilter(1.0, beta, 1.0)
        return t[-1] - [f(ti, ti) for ti in t][-1]

    assert ramp_lag(10.0) < 0.3 * ramp_lag(0.0)
