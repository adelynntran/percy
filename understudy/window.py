"""A small GLFW window that draws the simulation and reports real key press/release state.

Why not mujoco.viewer? On macOS launch_passive only runs under mjpython, and OpenCV's camera
window crashes there. The built-in viewer also binds SPACE and most letters to its own
shortcuts and never tells us when a key is released, which a hold-to-engage clutch needs.
This window runs under plain python.
"""
from __future__ import annotations

import time

import glfw
import mujoco
import numpy as np

from understudy.env import PickPlaceEnv

# name: (azimuth, elevation, distance, lookat)
CAMERAS = {
    "front": (180.0, -28.0, 1.35, (0.40, 0.02, 0.12)),
    "top": (180.0, -75.0, 1.30, (0.45, 0.02, 0.0)),
    "three-quarter": (145.0, -25.0, 1.45, (0.38, 0.02, 0.15)),
}


class SimWindow:
    FPS = 60

    def __init__(self, env: PickPlaceEnv, title: str = "Understudy", size=(1280, 800)):
        self.env = env
        if not glfw.init():
            raise RuntimeError("could not initialise GLFW (is a display available?)")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(*size, title, None, None)
        if not self.win:
            glfw.terminate()
            raise RuntimeError("could not create a window")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)

        self.cam, self.opt = mujoco.MjvCamera(), mujoco.MjvOption()
        self.scene = mujoco.MjvScene(env.model, maxgeom=2000)
        retina = glfw.get_framebuffer_size(self.win)[0] > glfw.get_window_size(self.win)[0]
        font = mujoco.mjtFontScale.mjFONTSCALE_200 if retina else mujoco.mjtFontScale.mjFONTSCALE_100
        self.ctx = mujoco.MjrContext(env.model, font.value)

        self.hud_left = self.hud_right = ""
        self._pressed: list[int] = []
        self._cursor = glfw.get_cursor_pos(self.win)
        self._camera_index = -1
        self.next_camera()
        glfw.set_key_callback(self.win, self._on_key)
        glfw.set_cursor_pos_callback(self.win, self._on_mouse_move)
        glfw.set_scroll_callback(self.win, self._on_scroll)

        self._last_draw = 0.0
        self._sim_clock = time.perf_counter()

    # ---- input -------------------------------------------------------------------------

    def key_down(self, key: int) -> bool:
        """True while the key is physically held."""
        return glfw.get_key(self.win, key) == glfw.PRESS

    def pop_presses(self) -> list[int]:
        """Keys pressed since the last call (one entry per press, no auto-repeat)."""
        pressed, self._pressed = self._pressed, []
        return pressed

    def screen_axes(self) -> tuple[np.ndarray, np.ndarray]:
        """World directions that look like "right" and "away from me" on screen, snapped to
        the nearest table axis so that arrow keys always match what you see."""
        az = np.deg2rad(round(self.cam.azimuth / 90.0) * 90.0)
        away = np.round([np.cos(az), np.sin(az), 0.0])
        right = np.round([np.sin(az), -np.cos(az), 0.0])
        return right, away

    def _on_key(self, _win, key, _scancode, action, _mods) -> None:
        if action == glfw.PRESS:
            self._pressed.append(key)

    def _on_mouse_move(self, win, x, y) -> None:
        dx, dy = x - self._cursor[0], y - self._cursor[1]
        self._cursor = (x, y)
        if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
            move = mujoco.mjtMouse.mjMOUSE_ROTATE_V
        elif glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS:
            move = mujoco.mjtMouse.mjMOUSE_MOVE_V
        else:
            return
        height = glfw.get_window_size(win)[1]
        mujoco.mjv_moveCamera(self.env.model, move, dx / height, dy / height, self.cam)

    def _on_scroll(self, _win, _dx, dy) -> None:
        zoom = mujoco.mjtMouse.mjMOUSE_ZOOM
        mujoco.mjv_moveCamera(self.env.model, zoom, 0, -0.05 * dy, self.cam)

    # ---- drawing -----------------------------------------------------------------------

    def next_camera(self) -> None:
        self._camera_index = (self._camera_index + 1) % len(CAMERAS)
        view = list(CAMERAS.values())[self._camera_index]
        self.cam.azimuth, self.cam.elevation, self.cam.distance, self.cam.lookat[:] = view

    def is_open(self) -> bool:
        return not glfw.window_should_close(self.win)

    def draw(self) -> None:
        rect = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.win))
        mujoco.mjv_updateScene(self.env.model, self.env.data, self.opt, None, self.cam,
                               mujoco.mjtCatBit.mjCAT_ALL.value, self.scene)
        mujoco.mjr_render(rect, self.scene, self.ctx)
        if self.hud_left:
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               rect, self.hud_left, self.hud_right, self.ctx)
        glfw.swap_buffers(self.win)
        glfw.poll_events()
        self._last_draw = time.perf_counter()

    def on_substep(self) -> None:
        """Pass to env.step(). Keeps simulated time equal to wall-clock time and redraws."""
        self._sim_clock += self.env.model.opt.timestep
        now = time.perf_counter()
        if now - self._sim_clock > 0.25:  # far behind (window dragged, laptop slept)
            self._sim_clock = now
        if now - self._last_draw >= 0.9 / self.FPS:
            self.draw()
        ahead = self._sim_clock - time.perf_counter()
        if ahead > 0.001:
            time.sleep(ahead)

    def close(self) -> None:
        self.ctx.free()
        glfw.destroy_window(self.win)
        glfw.terminate()

    def __enter__(self) -> "SimWindow":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
