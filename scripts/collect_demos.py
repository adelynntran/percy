"""Record demonstrations with your hand.

    uv run python scripts/collect_demos.py              # up to 20 demonstrations
    uv run python scripts/collect_demos.py --goal 50    # continue to 50 later

Controls are the same as in hand_control.py. Finish the task and it saves by itself after three
seconds, then moves on to the next cube. Press D to throw an attempt away and try the same cube
again. You can quit at any time and continue later. No images are saved.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from percy.camera import HandCamera
from percy.collect import CollectApp
from percy.config import DEFAULT_CONFIG, ROOT, load_config
from percy.env import PickPlaceEnv
from percy.window import SimWindow


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "demos")
    parser.add_argument("--goal", type=int, default=20)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    env = PickPlaceEnv(load_config(args.config))
    with HandCamera(args.camera) as camera, SimWindow(env, "Percy: recording") as window:
        app = CollectApp(env, window, camera, args.out, args.goal)
        app.run()
    print(f"{app.saved} demonstrations in {args.out}")
    print("Check them with: uv run python scripts/replay_demos.py")


if __name__ == "__main__":
    main()
