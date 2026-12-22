"""Builds the MuJoCo model: Panda + table + cube + target zone.

The Menagerie files stay untouched on disk. We load panda.xml with MjSpec (MuJoCo's
model-editing API) and add everything else in code, so sizes come from the config.
"""
from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np

from percy.config import ROOT, Config

PANDA_XML = ROOT / "assets" / "franka_emika_panda" / "panda.xml"
ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
FINGER_JOINTS = ["finger_joint1", "finger_joint2"]
ARM_ACTUATORS = [f"actuator{i}" for i in range(1, 8)]
GRIPPER_ACTUATOR = "actuator8"
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0
MAX_FINGER_TRAVEL = 0.04
TCP_OFFSET = 0.1034  # hand frame to the point between the finger pads

BOX = mujoco.mjtGeom.mjGEOM_BOX
FLOOR_Z = -0.75


def build_model(cfg: Config, edit: Callable[[mujoco.MjSpec], None] | None = None
                ) -> mujoco.MjModel:
    """edit changes the finished scene just before it is compiled."""
    if not PANDA_XML.exists():
        raise FileNotFoundError(
            f"{PANDA_XML} not found. Run: uv run python scripts/fetch_assets.py"
        )
    spec = mujoco.MjSpec.from_file(str(PANDA_XML))
    spec.modelname = "percy"
    spec.option.timestep = cfg.sim.timestep
    # Elliptic friction cones and a high impratio stop a held cube from slowly creeping.
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    _configure_robot(spec, cfg)
    _add_visuals(spec)
    _add_table(spec)
    _add_task_objects(spec, cfg)
    if edit is not None:
        edit(spec)
    return spec.compile()


def _configure_robot(spec: mujoco.MjSpec, cfg: Config) -> None:
    # The real Franka cancels its own weight internally. Without this the position
    # servos sag by several millimetres.
    for body in spec.body("link0").find_all("body"):
        body.gravcomp = 1.0

    # TCP = tool centre point, the point the controller moves.
    spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET], size=[0.004] * 3, group=4)

    # Menagerie's gripper servo: force = gain * ctrl - kp * width - kd * velocity.
    # Scaling kp and kd (and the gain, so 255 still means fully open) grips harder.
    kp = cfg.scene.gripper_kp
    act = spec.actuator(GRIPPER_ACTUATOR)
    act.gainprm[0] = kp * MAX_FINGER_TRAVEL / GRIPPER_OPEN
    act.biasprm[1] = -kp
    act.biasprm[2] = -10.0 * np.sqrt(kp / 100.0)


def _add_visuals(spec: mujoco.MjSpec) -> None:
    vis = spec.visual
    vis.global_.offwidth, vis.global_.offheight = 1920, 1080
    vis.headlight.ambient = [0.35, 0.35, 0.35]
    vis.headlight.diffuse = [0.35, 0.35, 0.35]
    vis.headlight.specular = [0, 0, 0]
    vis.quality.shadowsize = 4096
    # Scene extent sets zoom speed and clipping planes.
    spec.stat.center = [0.4, 0, 0.2]
    spec.stat.extent = 1.2

    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.75, 0.80, 0.86], rgb2=[0.35, 0.40, 0.48], width=512, height=3072,
    )
    spec.worldbody.add_light(
        pos=[0.9, -0.8, 1.8], dir=[-0.3, 0.45, -1.0], diffuse=[0.6, 0.6, 0.6],
        specular=[0.2, 0.2, 0.2], castshadow=True,
    )


def _add_table(spec: mujoco.MjSpec) -> None:
    world = spec.worldbody
    wood, metal = [0.80, 0.72, 0.62, 1], [0.35, 0.36, 0.38, 1]
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, FLOOR_Z],
                   size=[4, 4, 0.05], rgba=[0.45, 0.48, 0.52, 1])
    world.add_geom(name="table", type=BOX, pos=[0.30, 0, -0.02], size=[0.55, 0.50, 0.02],
                   rgba=wood)
    leg_half = (-FLOOR_Z - 0.04) / 2
    for i, (x, y) in enumerate([(-0.2, -0.45), (-0.2, 0.45), (0.8, -0.45), (0.8, 0.45)]):
        world.add_geom(name=f"leg{i}", type=BOX, pos=[x, y, -0.04 - leg_half],
                       size=[0.025, 0.025, leg_half], rgba=metal, contype=0, conaffinity=0)


def _add_task_objects(spec: mujoco.MjSpec, cfg: Config) -> None:
    s = cfg.scene
    world = spec.worldbody
    world.add_geom(name="target", type=BOX, pos=[*s.target_pos, 0.0005],
                   size=[s.target_half_size, s.target_half_size, 0.0005],
                   rgba=[0.15, 0.65, 0.35, 1], contype=0, conaffinity=0)

    cx, cy = np.mean(s.spawn_x), np.mean(s.spawn_y)
    world.add_geom(name="spawn_region", type=BOX, pos=[cx, cy, 0.0002],
                   size=[np.ptp(s.spawn_x) / 2, np.ptp(s.spawn_y) / 2, 0.0002],
                   rgba=[0.25, 0.35, 0.55, 0.18], contype=0, conaffinity=0)

    h = s.cube_half_size
    cube = world.add_body(name="cube", pos=[cx, cy, h])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(name="cube", type=BOX, size=[h, h, h], mass=s.cube_mass,
                  friction=s.cube_friction, condim=4, rgba=[0.85, 0.25, 0.20, 1])
