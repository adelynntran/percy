"""A scripted pick-and-place, used to test the environment without a human.

It sees the exact cube position and follows fixed phases. It is a test tool, not the
project's result: the policy will be trained on human demonstrations.
"""
from __future__ import annotations

import numpy as np

from understudy.env import PickPlaceEnv


class ScriptedPickPlace:
    HOVER = 0.15

    def __init__(self, env: PickPlaceEnv, speed: float = 0.3):
        self.env = env
        self.step_size = speed * env.dt
        self.phase = 0
        self.wait = 0

    def act(self) -> np.ndarray:
        env, grasp_z = self.env, self.env.cfg.scene.cube_half_size
        cube, goal = env.cube_pos, env.target_pos
        # (where to go, gripper closed?, steps to wait after arriving)
        phases = [
            (np.array([*cube[:2], self.HOVER]), 0, 2),
            (np.array([*cube[:2], grasp_z]), 0, 2),
            (env.controller.x_target, 1, 8),
            (np.array([*env.controller.x_target[:2], self.HOVER]), 1, 2),
            (np.array([*goal[:2], self.HOVER]), 1, 4),
            (np.array([*goal[:2], grasp_z + 0.003]), 1, 4),
            (env.controller.x_target, 0, 8),
            (np.array([*goal[:2], self.HOVER]), 0, 10**9),
        ]
        goal_pos, grip, hold = phases[self.phase]
        error = goal_pos - env.controller.x_target
        dist = np.linalg.norm(error)
        if dist < 1e-3:
            self.wait += 1
            if self.wait >= hold:
                self.phase, self.wait = self.phase + 1, 0
            return np.array([0, 0, 0, grip], dtype=float)
        return np.array([*(error * min(1.0, self.step_size / dist)), grip])


def run_scripted_episode(env: PickPlaceEnv, seed: int, max_steps: int = 400) -> bool:
    env.reset(seed)
    expert = ScriptedPickPlace(env)
    for _ in range(max_steps):
        env.step(expert.act())
        if env.is_success():
            return True
    return False
