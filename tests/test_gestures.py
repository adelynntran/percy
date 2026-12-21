"""Peace-sign detection on synthetic hands."""
import pytest
from synthetic_hand import landmarks

from understudy.camera import distinct_hands
from understudy.gestures import PeaceSignToggle, is_peace_sign

FPS = 30
OPEN, PEACE = landmarks(0.5), landmarks(0.5, peace=True)


def count(frames, toggle=None):
    toggle = toggle or PeaceSignToggle()
    return sum(toggle.update(hands, i / FPS) for i, hands in enumerate(frames))


@pytest.mark.parametrize("pose", [dict(), dict(roll=0.5), dict(roll=-0.5), dict(distance=0.9)])
def test_recognises_the_sign_at_any_distance_and_roll(pose):
    pose = {"distance": 0.5, **pose}
    assert is_peace_sign(landmarks(**pose, peace=True))
    assert not is_peace_sign(landmarks(**pose))
    assert not is_peace_sign(landmarks(**pose, pinch=1.0))


def test_a_fist_and_a_pointing_finger_are_not_the_sign():
    fist = landmarks(0.5, peace=True)
    fist[9:13] = fist[13:17] + [20, 0]
    assert not is_peace_sign(fist)  # index still stretched: pointing
    fist[5:9] = fist[13:17] + [40, 0]
    assert not is_peace_sign(fist)


def test_sign_fires_once_per_showing():
    assert count([[OPEN]] * 10 + [[PEACE]] * 60 + [[OPEN]] * 20) == 1
    assert count(([[PEACE]] * 15 + [[OPEN]] * 15) * 2) == 2


def test_misread_frames_neither_block_nor_repeat_the_sign():
    flickering = ([[PEACE]] * 4 + [[OPEN]]) * 8
    assert count(flickering) == 1


def test_a_short_flash_does_nothing():
    assert count([[OPEN]] * 10 + [[PEACE]] * 5 + [[OPEN]] * 30) == 0


def test_either_hand_can_show_it():
    other = landmarks(0.5, right=-0.25, peace=True)
    assert count([[OPEN, other]] * 20) == 1


def test_the_same_hand_reported_twice_is_one_hand():
    assert len(distinct_hands([OPEN, OPEN + 3.0])) == 1
    assert len(distinct_hands([OPEN, landmarks(0.5, right=-0.2)])) == 2
