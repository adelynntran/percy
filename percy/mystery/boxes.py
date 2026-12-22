"""Boxes that look identical, and three ways to touch them.

Every touch starts with the box put back in the middle of the table, at rest, and the hand
already next to it. What happens is then recorded for 1.6 s.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from percy.config import Config
from percy.env import PickPlaceEnv
from percy.scene import GRIPPER_CLOSED, GRIPPER_OPEN

KINDS = ("nudge", "lift", "shake")
STEPS = 32       # control steps in a recording, 1.6 s
CHANNELS = 10    # 7 joint torques in Nm, then the box's x, y, z in metres
MIDDLE = np.array([0.5, 0.0])
EARTH = 9.81

NUDGE_FROM = -0.07           # m, the closed fingers start this far in front of the box
NUDGE_SPEED = (0.17, 0.33)   # m/s, from strength 0 to 1
NUDGE_STEPS = 9
LIFT_HEIGHT = (0.03, 0.07)   # m
LIFT_STEPS = 8
SHAKE_WIDTH = (0.015, 0.035)  # m to each side, after a lift of medium height
SHAKE_HZ = 2.0
GRASP_STEPS = 8              # closing the fingers, not recorded


@dataclass(frozen=True)
class Box:
    """The hidden truth."""
    mass: float      # kg
    friction: float  # sliding, against the table
    offset: float    # m from the middle to the centre of mass, along x


@dataclass(frozen=True)
class Touch:
    kind: int        # index into KINDS
    strength: float  # 0 (gentle) to 1 (hard)


def between(low_high: tuple[float, float], share: float) -> float:
    low, high = low_high
    return low + share * (high - low)


def hand_motion(touch: Touch, dt: float) -> np.ndarray:
    """How far the hand moves in each recorded step, (STEPS, 3) in metres."""
    motion = np.zeros((STEPS, 3))
    kind = KINDS[touch.kind]
    if kind == "nudge":
        motion[:NUDGE_STEPS, 0] = between(NUDGE_SPEED, touch.strength) * dt
        return motion
    height = between(LIFT_HEIGHT, touch.strength if kind == "lift" else 0.5)
    motion[:LIFT_STEPS, 2] = height / LIFT_STEPS
    if kind == "shake":
        t = np.arange(STEPS - LIFT_STEPS + 1) * dt
        x = between(SHAKE_WIDTH, touch.strength) * np.sin(2 * np.pi * SHAKE_HZ * t)
        motion[LIFT_STEPS:, 0] = np.diff(x)
    return motion


def _prepare_scene(spec: mujoco.MjSpec) -> None:
    # Two surfaces in contact slide with the larger of their frictions. An almost frictionless
    # table leaves that to the box. (The fingers have 1.0, so they always hold on equally well.)
    spec.geom("table").friction[0] = 0.01
    # MuJoCo simplifies bodies whose weight sits in the middle, and then ignores a later change.
    box = spec.body("cube")
    box.explicitinertial = True
    box.mass, box.ipos, box.inertia = 0.05, [0.005, 0, 0], [2e-5] * 3


class MysteryEnv(PickPlaceEnv):
    def __init__(self, cfg: Config, gravity: float = EARTH):
        sim = replace(cfg.sim, timestep=cfg.mystery.physics_step)
        super().__init__(replace(cfg, sim=sim), _prepare_scene)
        self.model.opt.gravity[:] = [0, 0, -gravity]

    def set_box(self, box: Box) -> None:
        m, body = self.model, self.model.body("cube").id
        side = 2 * self.cfg.scene.cube_half_size
        m.body_mass[body] = box.mass
        m.body_ipos[body] = [box.offset, 0, 0]
        # Simplification: as hard to turn around its centre of mass as an even box.
        m.body_inertia[body] = box.mass * side**2 / 6
        m.geom_friction[self._cube_geom, 0] = box.friction
        mujoco.mj_setConst(m, self.data)

    def touch(self, touch: Touch, shift: np.ndarray) -> np.ndarray:
        """Put the box down `shift` (2,) metres from the middle and touch it.
        Returns what a perfect sensor would record, (STEPS, CHANNELS)."""
        nudge = KINDS[touch.kind] == "nudge"
        half = self.cfg.scene.cube_half_size
        self._place(MIDDLE + shift, [MIDDLE[0] + (NUDGE_FROM if nudge else 0), MIDDLE[1], half],
                    closed=nudge)
        if not nudge:
            for _ in range(GRASP_STEPS):
                self.step(np.array([0, 0, 0, 1.0]))
        joints, record = self.controller.dadr, np.empty((STEPS, CHANNELS))
        for i, motion in enumerate(hand_motion(touch, self.dt)):
            torques = []
            self.step(np.array([*motion, 1.0]),
                      lambda: torques.append(self.data.qfrc_actuator[joints].copy()))
            record[i] = [*np.mean(torques, axis=0), *(self.cube_pos - [*MIDDLE, half])]
        return record

    def _place(self, box_xy, hand, closed: bool) -> None:
        d = self.data
        mujoco.mj_resetData(self.model, d)
        q = self.controller.reset(np.array(hand))
        d.qpos[self.controller.qadr] = d.ctrl[self._arm_act] = q
        d.qpos[self._finger_qadr] = 0.0 if closed else 0.04
        d.ctrl[self._grip_act] = GRIPPER_CLOSED if closed else GRIPPER_OPEN
        d.qpos[self._cube_qadr:self._cube_qadr + 7] = [
            *box_xy, self.cfg.scene.cube_half_size, 1, 0, 0, 0]
        mujoco.mj_forward(self.model, d)
        self.steps = 0
