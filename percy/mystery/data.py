"""Making, saving and loading the touches.

Every set is two files. data/mystery/NAME.npz holds only what Percy could feel and see, with
noise. data/mystery/truth/NAME.npz holds the box properties and the outcomes without noise. Only
the scoring may open the second one.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from percy.config import ROOT, Config, load_config
from percy.demos import recording_settings
from percy.mystery.boxes import CHANNELS, EARTH, KINDS, STEPS, Box, MysteryEnv, Touch

DATA = ROOT / "data" / "mystery"
SETS = ("train", "validation", "test", "heavy", "zero_gravity")  # the order feeds the seeds
TOUCH_SIZE = len(KINDS) + 1  # the kind as one-hot, then the strength


# ---- making --------------------------------------------------------------------------------


def draw_box(cfg: Config, name: str, index: int) -> tuple[Box, list[Touch], np.ndarray, np.random.Generator]:
    """A box, its touches, where it is put down each time, and the source of its sensor noise.

    Each has its own random stream, so the touches say nothing about the box. The streams depend
    only on the seed, the set and the index, not on how the work is divided."""
    m = cfg.mystery
    hidden, plan, noise = (np.random.default_rng([m.seed, SETS.index(name), index, stream])
                           for stream in range(3))
    low, high = m.heavy_mass if name == "heavy" else m.mass
    box = Box(mass=float(np.exp(hidden.uniform(np.log(low), np.log(high)))),
              friction=float(hidden.uniform(*m.friction)), offset=float(hidden.uniform(*m.offset)))
    touches = [Touch(int(plan.integers(len(KINDS))), float(plan.uniform()))
               for _ in range(m.touches_per_box)]
    shifts = plan.uniform(-m.placement, m.placement, (m.touches_per_box, 2))
    return box, touches, shifts, noise


def sensor_noise(cfg: Config) -> np.ndarray:
    """Standard deviation for each channel, (CHANNELS,)."""
    return np.array([cfg.mystery.torque_noise] * 7 + [cfg.mystery.position_noise] * 3)


@lru_cache(maxsize=2)
def _worker_env(config_path: str, gravity: float) -> MysteryEnv:
    return MysteryEnv(load_config(config_path), gravity)


def _run_box(job) -> tuple[dict, dict]:
    config_path, name, index = job
    env = _worker_env(config_path, 0.0 if name == "zero_gravity" else EARTH)
    box, touches, shifts, noise = draw_box(env.cfg, name, index)
    env.set_box(box)
    clean = np.stack([env.touch(t, s) for t, s in zip(touches, shifts)])
    outcome = clean + sensor_noise(env.cfg) * noise.standard_normal(clean.shape)
    percy = dict(kind=np.array([t.kind for t in touches]),
                 strength=np.array([t.strength for t in touches], np.float32),
                 outcome=outcome.astype(np.float32))
    return percy, dict(**asdict(box), clean=clean.astype(np.float32))


def make_set(config_path: Path, name: str, workers: int, directory: Path = DATA,
             report: Callable[[int, int], None] = lambda done, total: None) -> None:
    count = load_config(config_path).mystery.boxes[name]
    jobs = [(str(config_path), name, i) for i in range(count)]
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(_run_box, jobs, chunksize=4):
            rows.append(row)
            report(len(rows), count)
    for folder, part in ((directory, 0), (directory / "truth", 1)):
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{name}.npz",
                            **{k: np.stack([r[part][k] for r in rows]) for k in rows[0][part]})


def settings(cfg: Config) -> dict:
    """What the data depends on."""
    return {"mystery": asdict(cfg.mystery), "robot": recording_settings(cfg)}


def save_settings(cfg: Config, directory: Path = DATA) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(json.dumps(settings(cfg), indent=2) + "\n")


def check_settings(cfg: Config, directory: Path = DATA) -> None:
    path = directory / "settings.json"
    if not path.exists():
        raise ValueError(f"no data in {directory}. Run: uv run python scripts/make_mystery_data.py")
    if json.loads(path.read_text()) != json.loads(json.dumps(settings(cfg))):
        raise ValueError(f"{directory} was made with other settings. Make it again.")


# ---- loading -------------------------------------------------------------------------------


@dataclass
class Touches:
    """What Percy knows. N boxes, K touches each, in the order they happened."""
    kind: torch.Tensor      # (N, K), index into KINDS
    strength: torch.Tensor  # (N, K), 0 to 1
    outcome: torch.Tensor   # (N, K, STEPS, CHANNELS), in Nm and metres

    def __len__(self) -> int:
        return len(self.kind)


def load_touches(name: str, directory: Path = DATA) -> Touches:
    with np.load(directory / f"{name}.npz") as f:
        return Touches(**{k: torch.from_numpy(f[k]) for k in ("kind", "strength", "outcome")})


def encode_touch(kind: torch.Tensor, strength: torch.Tensor) -> torch.Tensor:
    """(...) and (...) to (..., TOUCH_SIZE). Also for touches that Percy only imagines."""
    one_hot = torch.nn.functional.one_hot(kind, len(KINDS)).float()
    return torch.cat([one_hot, strength[..., None].float()], dim=-1)


@dataclass
class Scaler:
    """Brings every channel to mean 0 and standard deviation 1. Fit it on the training set."""
    mean: torch.Tensor  # (CHANNELS,)
    std: torch.Tensor

    @classmethod
    def fit(cls, train: Touches) -> "Scaler":
        flat = train.outcome.reshape(-1, CHANNELS).double()
        return cls(flat.mean(0).float(), flat.std(0).float())

    def scale(self, outcome: torch.Tensor) -> torch.Tensor:
        return (outcome - self.mean) / self.std


@dataclass
class Batch:
    """B questions of the form: after these touches, what will the next one be like?

    E is the most earlier touches there can be. Unused places are filled with zeros."""
    earlier_touch: torch.Tensor    # (B, E, TOUCH_SIZE)
    earlier_outcome: torch.Tensor  # (B, E, STEPS, CHANNELS), scaled
    earlier_mask: torch.Tensor     # (B, E), True where there was a touch
    next_touch: torch.Tensor       # (B, TOUCH_SIZE)
    next_outcome: torch.Tensor     # (B, STEPS, CHANNELS), scaled. The answer.

    @property
    def question(self) -> tuple[torch.Tensor, ...]:
        """Everything except the answer, in the order a predictor takes it."""
        return self.earlier_touch, self.earlier_outcome, self.earlier_mask, self.next_touch


class Questions:
    """All questions in a set: each of the K touches of each box, given the ones before it.
    Question i is about touch i % K of box i // K, so it has i % K earlier touches."""

    def __init__(self, touches: Touches, scaler: Scaler):
        self.touch = encode_touch(touches.kind, touches.strength)
        self.outcome = scaler.scale(touches.outcome)
        self.boxes, self.per_box = touches.kind.shape

    def __len__(self) -> int:
        return self.boxes * self.per_box

    def batch(self, index: torch.Tensor) -> Batch:
        box, now = index // self.per_box, index % self.per_box
        mask = torch.arange(self.per_box - 1) < now[:, None]
        return Batch(
            earlier_touch=self.touch[box, :-1] * mask[..., None],
            earlier_outcome=self.outcome[box, :-1] * mask[..., None, None],
            earlier_mask=mask,
            next_touch=self.touch[box, now],
            next_outcome=self.outcome[box, now],
        )

    def batches(self, size: int, generator: torch.Generator | None = None) -> Iterator[Batch]:
        """The whole set once. Shuffled if there is a generator."""
        order = (torch.arange(len(self)) if generator is None
                 else torch.randperm(len(self), generator=generator))
        for index in order.split(size):
            yield self.batch(index)
