"""End-effector control through damped least-squares (DLS) differential IK.

The problem. We choose where the hand should be, but the motors want 7 joint angles q.
Near the current q, hand motion is linear in joint motion:

    dx = J(q) dq        dx: 6 numbers (3 position, 3 rotation), J: the 6x7 Jacobian

Inverting J directly blows up near singular poses (arm stretched out), where a tiny hand
motion needs a huge joint motion. DLS trades a little accuracy for bounded joint motion:

    minimise |J dq - e|^2 + lambda^2 |dq|^2
    =>  dq = J^T (J J^T + lambda^2 I)^-1 e

e is the pose error. The linear model only holds locally, so we repeat for a few iterations.

The Panda has 7 joints for a 6D pose, so one internal motion (swinging the elbow) leaves the
hand still. The nullspace term uses it to stay near a comfortable home posture:

    dq += (I - J^+ J) k (q_home - q)
"""
from __future__ import annotations

import mujoco
import numpy as np

from understudy.config import ControllerConfig
from understudy.scene import ARM_JOINTS

HOME_QPOS = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, -np.pi / 4])
# Gripper pointing straight down, fingers opening along world y (w, x, y, z).
TOP_DOWN_QUAT = np.array([0.0, 1.0, 0.0, 0.0])


class EEController:
    """Turns end-effector deltas into arm joint targets.

    IK runs on a private MjData, starting from the last commanded joints. It is pure
    geometry, so contacts and servo lag in the real simulation cannot destabilise it.
    """

    def __init__(self, model: mujoco.MjModel, cfg: ControllerConfig):
        self.model, self.cfg = model, cfg
        self.data = mujoco.MjData(model)
        self.site = model.site("tcp").id
        joints = [model.joint(n) for n in ARM_JOINTS]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.dadr = np.array([j.dofadr[0] for j in joints])
        self.q_low, self.q_high = np.array([j.range for j in joints]).T
        self.low = np.array(cfg.workspace_low)
        self.high = np.array(cfg.workspace_high)
        self.q_target = HOME_QPOS.copy()
        self.x_target = np.zeros(3)

    def reset(self, x: np.ndarray) -> np.ndarray:
        """Restart with the hand target at x. Returns the matching joint angles."""
        self.x_target = np.clip(x, self.low, self.high)
        self.q_target = self.solve(self.x_target, HOME_QPOS, max_iters=200)
        return self.q_target.copy()

    def step(self, delta: np.ndarray, x_actual: np.ndarray) -> np.ndarray:
        """Move the hand target by delta (metres) and return new joint targets."""
        delta = _clip_norm(np.asarray(delta, dtype=float), self.cfg.max_delta)
        target = np.clip(self.x_target + delta, self.low, self.high)
        # If the hand is blocked, do not let the target run away from it (windup).
        target = x_actual + _clip_norm(target - x_actual, self.cfg.max_lead)
        self.x_target = np.clip(target, self.low, self.high)

        q = self.solve(self.x_target, self.q_target, self.cfg.max_iters)
        dq = np.clip(q - self.q_target, -self.cfg.max_joint_step, self.cfg.max_joint_step)
        self.q_target = self.q_target + dq
        return self.q_target.copy()

    def solve(self, x: np.ndarray, q_init: np.ndarray, max_iters: int) -> np.ndarray:
        cfg, q = self.cfg, q_init.copy()
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        for _ in range(max_iters):
            err = self.pose_error(q, x)
            if (np.linalg.norm(err[:3]) < cfg.pos_tol
                    and np.linalg.norm(err[3:]) < cfg.rot_tol):
                break
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site)
            J = np.vstack([jacp, jacr])[:, self.dadr]
            dq = J.T @ np.linalg.solve(J @ J.T + cfg.damping**2 * np.eye(6), err)
            nullspace = np.eye(7) - np.linalg.pinv(J) @ J
            dq += nullspace @ (cfg.nullspace_gain * (HOME_QPOS - q))
            q = np.clip(q + dq, self.q_low, self.q_high)
        return q

    def pose_error(self, q: np.ndarray, x: np.ndarray) -> np.ndarray:
        """6D error (position, rotation vector) in world frame at joint angles q."""
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)  # mj_jacSite needs this
        return np.concatenate([
            x - self.data.site_xpos[self.site],
            orientation_error(self.data.site_xmat[self.site]),
        ])


def orientation_error(xmat: np.ndarray) -> np.ndarray:
    """World-frame rotation vector taking the current orientation to top-down."""
    current, inverse, diff, rotvec = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(current, np.asarray(xmat).ravel())
    mujoco.mju_negQuat(inverse, current)
    mujoco.mju_mulQuat(diff, TOP_DOWN_QUAT, inverse)
    mujoco.mju_quat2Vel(rotvec, diff, 1.0)
    return rotvec


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n <= limit else v * (limit / n)
