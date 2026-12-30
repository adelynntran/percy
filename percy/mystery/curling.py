"""The curling game: touches that may fail, and one final action for each job.

Every push goes along +y, to Percy's left. The box is put back before everything that is done to it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import mujoco
import numpy as np

from percy.config import Config
from percy.mystery.boxes import MIDDLE, STEPS, Box, MysteryEnv, between

JOBS = ("line", "straight", "egg")
PUSH, LIFT = 0, 1
CHANNELS = 16  # 7 joint torques (Nm), hand x y z, box x y z (m), box rotation vector (rad)

APPROACH = 0.015             # m, the hand starts this far from the box, or this far above its grip
CLEARANCE = 0.004            # m, a failed touch ends at least this far before the box
CONTACT = 0.043              # m, from the middle of the hand to the middle of the box it pushes
PUSH_SPEED = (0.10, 0.25)    # m/s, from strength 0 to 1
PUSH_LENGTH = 0.05           # m, with the hand against the box
PUSH_RAMP = 4                # steps until full speed
LIFT_HEIGHT = (0.03, 0.07)   # m, from strength 0 to 1
LIFT_PHASES = (4, 8, 8)      # steps: down to the box, close the fingers, up. Then hold still.
SIDE = 0.012                 # m, how far from the middle a left or right push touches the box

SPEEDS = np.linspace(0.30, 0.90, 25)            # m/s, final actions for the line
SIDES = np.linspace(-SIDE, SIDE, 13)            # m, for straight. Negative is left, nearer to Percy.
FORCES = np.linspace(0.40, 4.20, 77)            # N, for the egg
ACTIONS = {"line": SPEEDS, "straight": SIDES, "egg": FORCES}
STRAIGHT_SPEED = 0.6         # m/s
FINAL_RAMP = 8               # steps
FINAL_GAP = 0.003            # m between hand and box at the start of a final push
STOP = -0.05                 # m, y of the box when the hand of a final push stops
REST_STEPS = 80              # wait at most this long for the box to come to rest


@dataclass(frozen=True)
class Touch:
    kind: int        # PUSH or LIFT
    side: float      # m along x from the middle of the box. 0 for a lift.
    strength: float  # 0 (gentle) to 1 (firm)


# What Percy may choose from.
CHOICES = tuple([Touch(PUSH, side, s) for side in (-SIDE, 0.0, SIDE) for s in (0.0, 1.0)]
                + [Touch(LIFT, 0.0, s) for s in (0.0, 1.0)])


def planned_path(touch: Touch, dt: float) -> np.ndarray:
    """(STEPS + 1, 4): where the hand should be before and after every step, measured from the
    middle of the box's place, and whether the fingers should close. A failed touch has the same
    plan as one that works."""
    motion, close = np.zeros((STEPS, 3)), np.ones(STEPS)
    if touch.kind == PUSH:
        start = [touch.side, -CONTACT - APPROACH, 0]
        speed = between(PUSH_SPEED, touch.strength)
        ramp = np.minimum(np.arange(1, STEPS + 1) / PUSH_RAMP, 1)
        travelled = np.minimum(np.cumsum(ramp * speed * dt), APPROACH + PUSH_LENGTH)
        motion[:, 1] = np.diff(travelled, prepend=0)
    else:
        start = [0, 0, APPROACH]
        down, grasp, up = LIFT_PHASES
        motion[:down, 2] = -APPROACH / down
        motion[down + grasp:down + grasp + up, 2] = between(LIFT_HEIGHT, touch.strength) / up
        close[:down] = 0
    places = np.vstack([start, start + np.cumsum(motion, axis=0)])
    return np.column_stack([places, np.append(close[0], close)])


def stop_early(path: np.ndarray, distance: float) -> np.ndarray:
    """The same path, but the hand stops for good after `distance` metres and leaves the fingers
    as they are."""
    places, close = path[:, :3], path[:, 3]
    steps = np.linalg.norm(np.diff(places, axis=0), axis=1)
    travelled = np.append(0, np.cumsum(steps))
    if distance >= travelled[-1]:
        raise ValueError("the hand would not stop early")
    i = int(np.searchsorted(travelled, distance, side="right")) - 1
    end = places[i] + (places[i + 1] - places[i]) * (distance - travelled[i]) / steps[i]
    out = path.copy()
    out[i + 1:, :3], out[i + 1:, 3] = end, close[i]
    return out


class CurlingEnv(MysteryEnv):
    def __init__(self, cfg: Config):
        # Final pushes are faster than anything else Percy does.
        fast = replace(cfg.controller, max_delta=1.0 / cfg.sim.control_hz)
        super().__init__(replace(cfg, controller=fast))
        self._half = cfg.scene.cube_half_size

    def touch(self, touch: Touch, shift: np.ndarray, stop: float | None = None) -> np.ndarray:
        """Put the box down `shift` (2,) metres from its place and touch it. With `stop`, the hand
        stops after that many metres. Returns what perfect sensors record, (STEPS, CHANNELS)."""
        place = np.array([*MIDDLE, self._half])
        path = planned_path(touch, self.dt)
        if stop is not None:
            path = stop_early(path, stop)
        self._place(MIDDLE + shift, place + path[0, :3], closed=touch.kind == PUSH)
        joints, record = self.controller.dadr, np.empty((STEPS, CHANNELS))
        for i, motion in enumerate(np.diff(path[:, :3], axis=0)):
            torques = []
            self.step(np.array([*motion, path[i + 1, 3]]),
                      lambda: torques.append(self.data.qfrc_actuator[joints].copy()))
            record[i] = [*np.mean(torques, axis=0), *(self.ee_pos - place),
                         *(self.cube_pos - place), *self.box_rotation()]
        return record

    def box_rotation(self) -> np.ndarray:
        turned = np.zeros(3)
        mujoco.mju_quat2Vel(turned, self.data.qpos[self._cube_qadr + 3:self._cube_qadr + 7], 1.0)
        return turned

    def final_push(self, speed: float, side: float, shift: np.ndarray) -> tuple[float, float]:
        """Speed up evenly, stop at once and let the box slide until it rests. Returns how far it
        went past the place where the hand stopped it (m), and how far it turned (rad)."""
        steps = speed * self.dt * np.arange(1, FINAL_RAMP + 1) / FINAL_RAMP
        start = STOP - steps.sum()
        hand = [MIDDLE[0] + side, start - CONTACT - FINAL_GAP, self._half]
        self._place([MIDDLE[0] + shift[0], start + shift[1]], hand, closed=True)
        for step in steps:
            self.step(np.array([0, step, 0, 1.0]))
        for _ in range(REST_STEPS):
            self.step(np.array([0, 0, 0, 1.0]))
            moving = self.data.qvel[self._cube_dadr:self._cube_dadr + 6]
            if np.linalg.norm(moving[:3]) < 0.001 and np.linalg.norm(moving[3:]) < 0.02:
                break
        return float(self.cube_pos[1] - STOP), float(self.box_rotation()[2])

    def holds(self, force: float, shift: np.ndarray) -> bool:
        """Grip with at most `force` newtons, lift the box 6 cm and wait. Is it still there?"""
        m, grip = self.model, self._grip_act
        before = m.actuator_forcelimited[grip], m.actuator_forcerange[grip].copy()
        m.actuator_forcelimited[grip], m.actuator_forcerange[grip] = 1, [-force, force]
        try:
            self._place(MIDDLE + shift, [*MIDDLE, self._half], closed=False)
            for rise in [0] * 12 + [0.005] * 12 + [0] * 12:
                self.step(np.array([0, 0, rise, 1.0]))
            return bool(self.cube_pos[2] - self._half > 0.05)
        finally:
            m.actuator_forcelimited[grip], m.actuator_forcerange[grip] = before

    def least_force(self, box: Box, shift: np.ndarray, precision: float = 0.015) -> float:
        """The smallest force (N) that holds the box, a little rounded up."""
        low, high = 10.0 * box.mass, 13.0 * box.mass
        while self.holds(low, shift):
            low, high = low / 1.3, low
        while not self.holds(high, shift):
            low, high = high, high * 1.3
            if high > 40:
                raise RuntimeError(f"cannot lift {box}")
        while high / low > 1 + precision:
            middle = (low * high) ** 0.5
            low, high = (low, middle) if self.holds(middle, shift) else (middle, high)
        return high
