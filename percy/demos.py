"""Demonstration storage: one compressed .npz file per episode.

Row t holds the observation before step t and the action taken in it. Values are float64 so
that replaying the actions from the same start reproduces the episode exactly.

Every step since the reset is stored, because a replay needs all of them. `engaged` marks the
steps where the person was steering. Train only on those: pauses would teach the policy to freeze.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from percy.config import Config
from percy.env import OBSERVATION_DIM, OBSERVATION_LAYOUT, START_POS, PickPlaceEnv

FORMAT_VERSION = 2
SOURCES = ("human", "scripted")
_FILE_NAME = re.compile(r"episode_(\d{4,})\.npz")


def observation_block(observations: np.ndarray, name: str) -> np.ndarray:
    """One named part of an observation, or of a (T, OBSERVATION_DIM) array."""
    names = list(OBSERVATION_LAYOUT)
    start = sum(OBSERVATION_LAYOUT[n] for n in names[:names.index(name)])
    return observations[..., start:start + OBSERVATION_LAYOUT[name]]


@dataclass
class EpisodeMeta:
    seed: int
    cube_start_pose: list[float]  # x, y, z, then quaternion w, x, y, z
    success: bool
    control_hz: int
    source: str  # "human" or "scripted", so test data can never pass as a demonstration
    settings: dict = field(default_factory=dict)  # see recording_settings()
    # Share of the steering time with a slow camera. None if it was not measured.
    slow_camera: float | None = None


def recording_settings(cfg: Config) -> dict:
    """Everything that changes what an action does or what success means. Demonstrations made
    with different settings must not be mixed."""
    sections = {name: asdict(getattr(cfg, name)) for name in ("sim", "scene", "controller", "task")}
    # Through JSON and back, so that it compares equal to what a file returns.
    return json.loads(json.dumps({**sections, "start_pos": START_POS.tolist()}))


@dataclass
class Episode:
    observations: np.ndarray  # (T, OBSERVATION_DIM)
    actions: np.ndarray       # (T, 4): dx, dy, dz in metres, grip (0 open, 1 close)
    timestamps: np.ndarray    # (T,) simulated seconds since reset
    engaged: np.ndarray       # (T,) bool, True where the person was steering
    meta: EpisodeMeta

    def __len__(self) -> int:
        return len(self.actions)

    def validate(self) -> None:
        n = len(self.actions)
        shapes = {
            "observations": (self.observations, (n, OBSERVATION_DIM)),
            "actions": (self.actions, (n, 4)),
            "timestamps": (self.timestamps, (n,)),
            "engaged": (self.engaged, (n,)),
        }
        if n == 0:
            raise ValueError("episode is empty")
        for name, (array, shape) in shapes.items():
            if array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, expected {shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"{name} contains NaN or infinity")
        if self.engaged.dtype != bool or not self.engaged.any():
            raise ValueError("engaged must be boolean and true somewhere")
        if not np.isin(self.actions[:, 3], (0.0, 1.0)).all():
            raise ValueError("gripper commands must be 0 or 1")
        if (np.diff(self.timestamps) <= 0).any():
            raise ValueError("timestamps must increase")
        if len(self.meta.cube_start_pose) != 7:
            raise ValueError("cube_start_pose needs 7 numbers")
        if self.meta.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.meta.source!r}")


class EpisodeRecorder:
    """Collects steps in memory. Nothing reaches the disk until save_episode()."""

    def __init__(self) -> None:
        self._rows: list[tuple[np.ndarray, np.ndarray, float, bool]] = []

    def __len__(self) -> int:
        return len(self._rows)

    def add(self, observation: np.ndarray, action: np.ndarray, timestamp: float,
            engaged: bool = True) -> None:
        self._rows.append((
            np.array(observation, dtype=np.float64),
            np.array(action, dtype=np.float64),
            float(timestamp),
            bool(engaged),
        ))

    def first_observation(self, *blocks: str) -> np.ndarray:
        """The named blocks of the observation right after the reset."""
        return np.concatenate([observation_block(self._rows[0][0], b) for b in blocks])

    def finish(self, meta: EpisodeMeta) -> Episode:
        if not self._rows:
            raise ValueError("episode is empty")
        observations, actions, timestamps, engaged = zip(*self._rows)
        episode = Episode(np.stack(observations), np.stack(actions), np.array(timestamps),
                          np.array(engaged), meta)
        episode.validate()
        return episode


def episode_paths(directory: Path) -> list[Path]:
    """Saved episodes in recording order."""
    found = [(int(m[1]), p) for p in Path(directory).glob("*.npz")
             if (m := _FILE_NAME.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def save_episode(directory: Path, episode: Episode) -> Path:
    """Write to the next free episode_NNNN.npz. Never overwrites, never leaves a partial file."""
    episode.validate()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    existing = episode_paths(directory)
    index = int(_FILE_NAME.fullmatch(existing[-1].name)[1]) + 1 if existing else 0

    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(
                f,
                format_version=FORMAT_VERSION,
                observation_layout=json.dumps(OBSERVATION_LAYOUT),
                observations=episode.observations,
                actions=episode.actions,
                timestamps=episode.timestamps,
                engaged=episode.engaged,
                meta=json.dumps(vars(episode.meta)),
            )
        while True:
            path = directory / f"episode_{index:04d}.npz"
            try:
                os.link(tmp, path)  # fails if the name is taken, unlike a rename
                return path
            except FileExistsError:
                index += 1
    finally:
        os.unlink(tmp)


def load_episode(path: Path) -> Episode:
    with np.load(path, allow_pickle=False) as f:
        version = int(f["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(f"{path}: format version {version}, expected {FORMAT_VERSION}")
        # Compare as ordered pairs: the same names in a different order is a different layout.
        layout = list(json.loads(str(f["observation_layout"])).items())
        if layout != list(OBSERVATION_LAYOUT.items()):
            raise ValueError(f"{path}: observation layout differs from this code's layout")
        meta = EpisodeMeta(**json.loads(str(f["meta"])))
        episode = Episode(f["observations"], f["actions"], f["timestamps"], f["engaged"], meta)
    episode.validate()
    return episode


def replay_error(env: PickPlaceEnv, episode: Episode, on_substep=None) -> str | None:
    """Repeat the recorded actions and compare every observation. None means a perfect match."""
    if episode.meta.settings != recording_settings(env.cfg):
        return "recorded with different settings"
    env.reset(episode.meta.seed)
    for i, (observation, action) in enumerate(zip(episode.observations, episode.actions)):
        if not np.array_equal(env.observation(), observation):
            return f"differs from the recording at step {i}"
        env.step(action, on_substep)
    if env.is_success() != episode.meta.success:
        return "ends differently from the recording"
    return None
