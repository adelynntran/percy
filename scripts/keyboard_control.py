"""Drive the arm with the keyboard.

    uv run python scripts/keyboard_control.py

Plain python is right here. Do not use mjpython.
"""
from __future__ import annotations

import argparse

import glfw
import numpy as np

from understudy.config import DEFAULT_CONFIG, load_config
from understudy.env import PickPlaceEnv
from understudy.window import SimWindow

HELP = [
    ("Arrows", "move left / right / away / closer"),
    ("A / Z", "up / down"),
    ("G", "toggle gripper"),
    ("R", "new episode"),
    ("C", "change camera"),
    ("Mouse", "drag: orbit, scroll: zoom"),
    ("Q", "quit"),
]


def read_direction(window: SimWindow) -> np.ndarray:
    right, away = window.screen_axes()
    up = np.array([0.0, 0.0, 1.0])
    held = window.key_down
    direction = (
        right * (held(glfw.KEY_RIGHT) - held(glfw.KEY_LEFT))
        + away * (held(glfw.KEY_UP) - held(glfw.KEY_DOWN))
        + up * (held(glfw.KEY_A) - held(glfw.KEY_Z))
    )
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 0 else direction


def update_hud(window: SimWindow, env: PickPlaceEnv, seed: int, closed: bool) -> None:
    x, y, z = env.ee_pos * 100
    error_mm = 1000 * np.linalg.norm(env.ee_pos - env.controller.x_target)
    rows = HELP + [
        ("", ""),
        ("Episode seed", str(seed)),
        ("Hand (cm)", f"{x:5.1f} {y:5.1f} {z:5.1f}"),
        ("Tracking error", f"{error_mm:.1f} mm"),
        ("Gripper", f"{'CLOSE' if closed else 'OPEN'} ({env.gripper_width * 100:.1f} cm)"),
        ("Task", "SUCCESS" if env.is_success() else "in progress"),
    ]
    window.hud_left = "\n".join(r[0] for r in rows)
    window.hud_right = "\n".join(r[1] for r in rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    env = PickPlaceEnv(cfg)
    seed, closed = args.seed, False
    env.reset(seed)

    with SimWindow(env, "Understudy: keyboard control") as window:
        while window.is_open():
            for key in window.pop_presses():
                if key == glfw.KEY_Q:
                    return
                if key == glfw.KEY_G:
                    closed = not closed
                elif key == glfw.KEY_C:
                    window.next_camera()
                elif key == glfw.KEY_R:
                    seed, closed = seed + 1, False
                    env.reset(seed)
            delta = read_direction(window) * cfg.teleop.keyboard_speed * env.dt
            env.step(np.array([*delta, float(closed)]), window.on_substep)
            update_hud(window, env, seed, closed)


if __name__ == "__main__":
    main()
