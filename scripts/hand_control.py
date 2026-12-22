"""Drive the arm with your bare hand through the webcam.

    uv run python scripts/hand_control.py

Show a peace sign (or tap SPACE) to start: once you take it down, the robot copies your hand.
Show it again to stop, for example to bring your hand back to a comfortable place. The arm waits
while the sign or a second hand is visible. Pinch thumb and index finger to grip.

No demonstrations or images are recorded. Hand position, hand size, finger gaps and clutch
states of the latest session are kept in runs/last_session.npz, to help tune the gestures.
"""
from __future__ import annotations

import argparse

from percy.camera import HandCamera
from percy.config import DEFAULT_CONFIG, load_config
from percy.env import PickPlaceEnv
from percy.hand_app import HandControlApp
from percy.window import SimWindow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    env = PickPlaceEnv(load_config(args.config))
    with HandCamera(args.camera) as camera, SimWindow(env, "Percy: hand control") as window:
        app = HandControlApp(env, window, camera, args.seed)
        app.run()


if __name__ == "__main__":
    main()
