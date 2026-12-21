"""A fake hand for tests that must not need a webcam."""
import numpy as np

FOCAL_PX = 1000.0  # 1280 x 720 image


def landmarks(distance: float, roll: float = 0.0, pinch: float = 0.0,
              right: float = 0.0, up: float = 0.0, peace: bool = False) -> np.ndarray:
    """Pinhole projection of a flat hand facing the camera. All lengths in metres.

    right and up are from the user's point of view, so right means smaller image x.
    """
    hand = np.zeros((21, 2))
    hand[1:5] = [[0.03, 0.02], [0.05, 0.05], [0.06, 0.08], [0.07, 0.10]]  # thumb
    for finger, x in enumerate([0.03, 0.01, -0.01, -0.03]):
        for joint in range(4):
            hand[5 + 4 * finger + joint] = [x, 0.09 + 0.025 * joint]
    if peace:
        for joint in range(4):  # spread index and middle, curl ring and little finger
            hand[5 + joint, 0] += 0.01 * joint
            hand[13 + joint, 1] = hand[17 + joint, 1] = (0.09, 0.115, 0.10, 0.08)[joint]
        hand[4] = [0.0, 0.08]
    hand[4] += pinch * (hand[8] - hand[4])  # thumb tip to index tip
    c, s = np.cos(roll), np.sin(roll)
    return hand @ np.array([[c, s], [-s, c]]) * FOCAL_PX / distance + [
        640 - right * FOCAL_PX / distance, 360 - up * FOCAL_PX / distance]
