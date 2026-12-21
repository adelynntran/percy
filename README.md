# Understudy

A simulated robot arm that learns a pick-and-place task by watching a person do it.

Status: milestone 1 of 6. The scene and the inverse kinematics controller work, and the arm can be driven from the keyboard.

## Setup (macOS, Apple silicon)

    brew install uv
    uv sync
    uv run python scripts/fetch_assets.py

## Run

    uv run python scripts/keyboard_control.py     # drive the arm
    uv run mjpython scripts/inspect_scene.py      # MuJoCo's own viewer, for debugging
    uv run pytest                                 # tests

## Credits

The Panda model comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0).
