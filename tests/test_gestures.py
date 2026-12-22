"""Thumbs-up detection on synthetic hands."""
import pytest
from synthetic_hand import landmarks

from percy.camera import distinct_hands
from percy.gestures import ThumbsUpToggle, is_thumbs_up

FPS = 30
OPEN, THUMB = landmarks(0.5), landmarks(0.5, thumbs_up=True)


def count(frames, toggle=None):
    toggle = toggle or ThumbsUpToggle()
    return sum(toggle.update(hands, i / FPS) for i, hands in enumerate(frames))


@pytest.mark.parametrize("pose", [dict(), dict(roll=0.5), dict(roll=-0.5), dict(distance=0.9)])
def test_recognises_the_sign_at_any_distance_and_roll(pose):
    pose = {"distance": 0.5, **pose}
    assert is_thumbs_up(landmarks(**pose, thumbs_up=True))
    assert not is_thumbs_up(landmarks(**pose))
    assert not is_thumbs_up(landmarks(**pose, pinch=1.0))


def test_similar_hands_are_not_the_sign():
    fist = THUMB.copy()
    fist[3:5] = fist[[6, 10]] + [15, 0]  # thumb laid across the fingers
    pinch = THUMB.copy()
    pinch[4] = pinch[8] + [5, -5]  # curled fingers, thumb on the index finger
    pointing = THUMB.copy()
    pointing[7:9] = pointing[6] + [[-50, 0], [-100, 0]]  # index finger stretched
    upside_down = THUMB * [1, -1] + [0, 720]
    for hand in (fist, pinch, pointing, upside_down):
        assert not is_thumbs_up(hand)


def test_sign_fires_once_per_showing():
    assert count([[OPEN]] * 10 + [[THUMB]] * 60 + [[OPEN]] * 20) == 1
    assert count(([[THUMB]] * 15 + [[OPEN]] * 15) * 2) == 2


def test_misread_frames_neither_block_nor_repeat_the_sign():
    flickering = ([[THUMB]] * 4 + [[OPEN]]) * 8
    assert count(flickering) == 1


def test_a_short_flash_does_nothing():
    assert count([[OPEN]] * 10 + [[THUMB]] * 5 + [[OPEN]] * 30) == 0


def test_either_hand_can_show_it():
    other = landmarks(0.5, right=-0.25, thumbs_up=True)
    assert count([[OPEN, other]] * 20) == 1


def test_the_same_hand_reported_twice_is_one_hand():
    assert len(distinct_hands([OPEN, OPEN + 3.0])) == 1
    assert len(distinct_hands([OPEN, landmarks(0.5, right=-0.2)])) == 2
