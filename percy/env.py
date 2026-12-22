"""The pick-and-place environment. Teleop, replay and the policy all go through step()."""
from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from percy.config import Config
from percy.controller import EEController
from percy.scene import (
    ARM_ACTUATORS, FINGER_JOINTS, GRIPPER_ACTUATOR, GRIPPER_CLOSED, GRIPPER_OPEN, build_model,
)

START_POS = np.array([0.45, 0.0, 0.16])
FINGER_BODIES = ("left_finger", "right_finger")

# Name and size of each block in the observation vector, in order.
OBSERVATION_LAYOUT = {
    "joint_pos": 7,
    "joint_vel": 7,
    "gripper_width": 1,
    "ee_pos": 3,
    "ee_target": 3,  # the controller's target, which actions move. Without it the state is hidden.
    "cube_pos": 3,
    "cube_quat": 4,
    "target_pos": 3,
    "cube_minus_ee": 3,
    "target_minus_cube": 3,
}
OBSERVATION_DIM = sum(OBSERVATION_LAYOUT.values())


class PickPlaceEnv:
    """Action: [dx, dy, dz, grip]. Deltas are metres per control step in the world frame.
    grip > 0.5 closes the gripper, otherwise it opens."""

    def __init__(self, cfg: Config, edit_scene: Callable[[mujoco.MjSpec], None] | None = None):
        self.cfg = cfg
        self.model = build_model(cfg, edit_scene)
        self.data = mujoco.MjData(self.model)
        self.controller = EEController(self.model, cfg.controller)
        self.dt = 1.0 / cfg.sim.control_hz
        self.substeps = round(self.dt / cfg.sim.timestep)
        if not np.isclose(self.substeps * cfg.sim.timestep, self.dt):
            raise ValueError("control period must be a whole number of physics steps")

        m = self.model
        self._tcp = m.site("tcp").id
        self._arm_act = np.array([m.actuator(n).id for n in ARM_ACTUATORS])
        self._grip_act = m.actuator(GRIPPER_ACTUATOR).id
        self._finger_qadr = np.array([m.joint(n).qposadr[0] for n in FINGER_JOINTS])
        self._cube_qadr = m.joint("cube_free").qposadr[0]
        self._cube_dadr = m.joint("cube_free").dofadr[0]
        self._cube_geom = m.geom("cube").id
        self._finger_bodies = {m.body(n).id for n in FINGER_BODIES}
        # Servo: force = kp (ctrl - q) - kd qdot. Adding (kd / kp) * qdot_desired to ctrl
        # cancels the damping drag that otherwise makes the arm trail about 0.1 s behind.
        kp, kd = -m.actuator_biasprm[self._arm_act, 1], -m.actuator_biasprm[self._arm_act, 2]
        self._ff_time = kd / kp if cfg.controller.velocity_feedforward else np.zeros(7)
        self.steps = 0

    # ---- state -------------------------------------------------------------------------

    @property
    def ee_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._tcp].copy()

    @property
    def cube_pos(self) -> np.ndarray:
        return self.data.qpos[self._cube_qadr:self._cube_qadr + 3].copy()

    @property
    def target_pos(self) -> np.ndarray:
        return np.array([*self.cfg.scene.target_pos, 0.0])

    @property
    def gripper_width(self) -> float:
        """Distance between the fingers: 0 (shut) to 0.08 m (open)."""
        return float(self.data.qpos[self._finger_qadr].sum())

    def observation(self) -> np.ndarray:
        """State vector described by OBSERVATION_LAYOUT."""
        d, ctl = self.data, self.controller
        ee, cube, target = self.ee_pos, self.cube_pos, self.target_pos
        return np.concatenate([
            d.qpos[ctl.qadr], d.qvel[ctl.dadr], [self.gripper_width],
            ee, ctl.x_target, cube, d.qpos[self._cube_qadr + 3:self._cube_qadr + 7], target,
            cube - ee, target - cube,
        ])

    def cube_touched_by_gripper(self) -> bool:
        for c in self.data.contact[: self.data.ncon]:
            if self._cube_geom in c.geom:
                bodies = {int(self.model.geom_bodyid[g]) for g in c.geom}
                if bodies & self._finger_bodies:
                    return True
        return False

    def is_success(self) -> bool:
        """Cube centre near the target centre, resting on the table, and released."""
        task, cube = self.cfg.task, self.cube_pos
        speed = np.linalg.norm(self.data.qvel[self._cube_dadr:self._cube_dadr + 3])
        return bool(
            np.linalg.norm(cube[:2] - self.target_pos[:2]) < task.success_radius
            and abs(cube[2] - self.cfg.scene.cube_half_size) < 0.005
            and speed < task.rest_speed
            and not self.cube_touched_by_gripper()
        )

    # ---- dynamics ----------------------------------------------------------------------

    def reset(self, seed: int | None = None, cube_xy: np.ndarray | None = None) -> None:
        """Same seed, same episode. cube_xy overrides the random spawn position."""
        s, d = self.cfg.scene, self.data
        if cube_xy is None:
            rng = np.random.default_rng(seed)
            cube_xy = np.array([rng.uniform(*s.spawn_x), rng.uniform(*s.spawn_y)])

        mujoco.mj_resetData(self.model, d)
        q = self.controller.reset(START_POS)
        d.qpos[self.controller.qadr] = q
        d.qpos[self._finger_qadr] = 0.04
        d.qpos[self._cube_qadr:self._cube_qadr + 7] = [*cube_xy, s.cube_half_size, 1, 0, 0, 0]
        d.ctrl[self._arm_act] = q
        d.ctrl[self._grip_act] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, d)
        self.steps = 0

    def step(self, action: np.ndarray, on_substep: Callable[[], None] | None = None) -> None:
        """Advance one control period (1 / control_hz seconds).

        on_substep runs after every physics step. The window uses it to draw at 60 fps even
        though control runs at 20 Hz. It must not change the simulation.
        """
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError(f"bad action: {action}")
        q_from = self.controller.q_target.copy()
        q_to = self.controller.step(action[:3], self.ee_pos)
        self.data.ctrl[self._grip_act] = GRIPPER_CLOSED if action[3] > 0.5 else GRIPPER_OPEN

        feedforward = self._ff_time * (q_to - q_from) / self.dt
        for i in range(1, self.substeps + 1):
            # Interpolate, so 20 Hz commands become smooth motion instead of 20 small jerks.
            self.data.ctrl[self._arm_act] = (
                q_from + (q_to - q_from) * i / self.substeps + feedforward
            )
            mujoco.mj_step(self.model, self.data)
            if on_substep is not None:
                on_substep()
        # mj_step leaves positions derived from the previous substep. Refresh them.
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
