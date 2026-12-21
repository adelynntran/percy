"""Open the scene in MuJoCo's own viewer, for looking at contacts, joints and forces.

    uv run mjpython scripts/inspect_scene.py

This is the one script that needs mjpython on macOS. The physics is not stepped.
"""
import time

import mujoco
import mujoco.viewer

from understudy.config import load_config
from understudy.env import PickPlaceEnv


def main() -> None:
    env = PickPlaceEnv(load_config())
    env.reset(seed=0)
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            mujoco.mj_forward(env.model, env.data)
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    main()
