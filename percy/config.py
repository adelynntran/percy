"""Typed config. Unknown or missing keys raise an error instead of being ignored."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


@dataclass
class SimConfig:
    timestep: float
    control_hz: int


@dataclass
class SceneConfig:
    cube_half_size: float
    cube_mass: float
    cube_friction: list[float]
    spawn_x: list[float]
    spawn_y: list[float]
    target_pos: list[float]
    target_half_size: float
    gripper_kp: float


@dataclass
class ControllerConfig:
    workspace_low: list[float]
    workspace_high: list[float]
    max_delta: float
    max_lead: float
    damping: float
    nullspace_gain: float
    max_iters: int
    pos_tol: float
    rot_tol: float
    max_joint_step: float
    velocity_feedforward: bool


@dataclass
class TaskConfig:
    success_radius: float
    rest_speed: float


@dataclass
class TeleopConfig:
    keyboard_speed: float
    hand_max_speed: float
    sensitivity: float
    vertical_sensitivity: float
    depth_sensitivity: float
    lateral_gain: float
    vertical_gain: float
    position_min_cutoff: float
    position_beta: float
    pinched: float
    opened: float


@dataclass
class DepthConfig:
    source: str
    metric: str
    gain: float
    max_speed: float
    key_speed: float
    hand_timeout: float
    min_cutoff: float
    beta: float
    derivative_cutoff: float
    read_delay: float


@dataclass
class TrainingConfig:
    hidden: list[int]
    chunk: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    steps: int
    validation_fraction: float


@dataclass
class MysteryConfig:
    seed: int
    physics_step: float
    boxes: dict[str, int]
    touches_per_box: int
    mass: list[float]
    heavy_mass: list[float]
    friction: list[float]
    offset: list[float]
    torque_noise: float
    position_noise: float
    placement: float


@dataclass
class CurlingConfig:
    seed: int
    boxes: dict[str, int]
    mass: list[float]
    friction: list[float]
    offset: list[float]
    placement: float
    line: list[float]
    touches_per_box: int
    repeats: int
    dropped: float
    main_weight: float
    tie: float
    torque_noise: float
    hand_noise: float
    position_noise: float
    rotation_noise: float
    pass_marks: dict[str, float | None]


@dataclass
class Config:
    sim: SimConfig
    scene: SceneConfig
    controller: ControllerConfig
    task: TaskConfig
    teleop: TeleopConfig
    depth: DepthConfig
    training: TrainingConfig
    mystery: MysteryConfig
    curling: CurlingConfig


_SECTIONS = {
    "sim": SimConfig,
    "scene": SceneConfig,
    "controller": ControllerConfig,
    "task": TaskConfig,
    "teleop": TeleopConfig,
    "depth": DepthConfig,
    "training": TrainingConfig,
    "mystery": MysteryConfig,
    "curling": CurlingConfig,
}


def load_config(path: str | Path = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    if set(raw) != set(_SECTIONS):
        raise ValueError(f"config sections {sorted(raw)} != expected {sorted(_SECTIONS)}")
    sections = {}
    for name, cls in _SECTIONS.items():
        expected = {f.name for f in fields(cls)}
        if set(raw[name]) != expected:
            raise ValueError(f"[{name}] mismatched keys: {sorted(set(raw[name]) ^ expected)}")
        sections[name] = cls(**raw[name])
    return Config(**sections)
