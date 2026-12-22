"""A scripted pick-and-place, used to test the environment without a human.

It sees the exact cube position and follows fixed phases. It is a test tool, not the
project's result: the policy will be trained on human demonstrations.
"""
from __future__ import annotations

import numpy as np

from percy.demos import Episode, EpisodeMeta, EpisodeRecorder, recording_settings
from percy.env import PickPlaceEnv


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


def record_scripted_episode(env: PickPlaceEnv, seed: int, hold_steps: int = 10,
                            max_steps: int = 400) -> Episode:
    """A demonstration in the same format as a person's, marked as scripted. Like a person's, it
    ends once success has lasted hold_steps."""
    env.reset(seed)
    expert, recorder, held = ScriptedPickPlace(env), EpisodeRecorder(), 0
    while held < hold_steps:
        if len(recorder) >= max_steps:
            raise RuntimeError(f"the script did not finish seed {seed}")
        action = expert.act()
        recorder.add(env.observation(), action, env.data.time)
        env.step(action)
        held = held + 1 if env.is_success() else 0
    start = recorder.first_observation("cube_pos", "cube_quat")
    return recorder.finish(EpisodeMeta(
        seed=seed, cube_start_pose=start.tolist(), success=True,
        control_hz=env.cfg.sim.control_hz, source="scripted",
        settings=recording_settings(env.cfg),
    ))
