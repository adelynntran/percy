"""The learned policy: a small network from one observation to a few actions, and its checkpoint."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from percy.config import Config
from percy.demos import recording_settings
from percy.env import OBSERVATION_DIM, OBSERVATION_LAYOUT

torch.set_num_threads(1)  # the network is so small that more threads only slow it down

CHECKPOINT_VERSION = 1
CONSTANT_STD = 1e-4  # an input that varies less than this carries no information


def mean_and_std(values: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Per column. Constant columns get std 1: dividing by almost zero would turn a tiny
    change at test time into an enormous input."""
    mean, std = values.mean(axis=0), values.std(axis=0)
    std = np.where(std < CONSTANT_STD, 1.0, std)
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


class BCPolicy(nn.Module):
    """MLP on normalized observations. For each of the next `chunk` steps it outputs three
    normalized deltas and one gripper logit.

    The normalization is stored as buffers, so it is saved and loaded with the weights."""

    def __init__(self, hidden: list[int], chunk: int):
        super().__init__()
        self.chunk = chunk
        sizes = [OBSERVATION_DIM, *hidden]
        layers: list[nn.Module] = []
        for a, b in zip(sizes, sizes[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.Linear(sizes[-1], 4 * chunk))
        for name, size in [("obs", OBSERVATION_DIM), ("delta", 3)]:
            self.register_buffer(f"{name}_mean", torch.zeros(size))
            self.register_buffer(f"{name}_std", torch.ones(size))

    def fit_normalization(self, observations: np.ndarray, actions: np.ndarray) -> None:
        """Call with the training split only."""
        self.obs_mean, self.obs_std = mean_and_std(observations)
        self.delta_mean, self.delta_std = mean_and_std(actions[:, :3])

    def forward(self, observations: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Deltas (..., chunk, 3) and gripper logits (..., chunk)."""
        out = self.net((observations - self.obs_mean) / self.obs_std)
        out = out.unflatten(-1, (self.chunk, 4))
        return out[..., :3], out[..., 3]

    @torch.no_grad()
    def plan(self, observation: np.ndarray) -> np.ndarray:
        """The next `chunk` actions for PickPlaceEnv.step(), as an array (chunk, 4)."""
        delta, grip = self(torch.as_tensor(observation, dtype=torch.float32))
        delta = delta * self.delta_std + self.delta_mean
        return torch.cat([delta, (grip > 0).float()[:, None]], dim=1).numpy().astype(float)


@dataclass
class Checkpoint:
    policy: BCPolicy
    source: str                  # "human" or "scripted", from the demonstrations
    seed: int                    # of the training run
    train_seeds: list[int]       # cube positions the weights were fitted to
    validation_seeds: list[int]  # cube positions used to watch the loss
    training: dict               # the training section of the config
    settings: dict               # recording_settings() of the demonstrations
    history: list[dict] = field(default_factory=list)  # losses during training

    @property
    def seen_seeds(self) -> set[int]:
        """Not allowed as test positions."""
        return {*self.train_seeds, *self.validation_seeds}

    def describe(self) -> str:
        return (f"trained on {len(self.train_seeds)} {self.source.upper()} demonstrations "
                f"(+{len(self.validation_seeds)} for validation), training seed {self.seed}")

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {k: v for k, v in vars(self).items() if k != "policy"}
        torch.save({**content, "version": CHECKPOINT_VERSION,
                    "observation_layout": list(OBSERVATION_LAYOUT.items()),
                    "weights": self.policy.state_dict()}, path)


def load_checkpoint(path: Path, cfg: Config) -> Checkpoint:
    """Refuses a checkpoint whose robot, scene or task differs from cfg."""
    content = torch.load(path, map_location="cpu", weights_only=True)
    version = content.pop("version", None)
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"{path}: checkpoint version {version}, expected {CHECKPOINT_VERSION}")
    layout = [tuple(item) for item in content.pop("observation_layout")]
    if layout != list(OBSERVATION_LAYOUT.items()):
        raise ValueError(f"{path}: observation layout differs from this code's layout")
    changed = differences(content["settings"], recording_settings(cfg))
    if changed:
        raise ValueError(f"{path} was trained with different settings: {', '.join(changed)}")
    policy = BCPolicy(content["training"]["hidden"], content["training"]["chunk"])
    policy.load_state_dict(content.pop("weights"))
    policy.eval()
    return Checkpoint(policy=policy, **content)


def differences(saved: dict, current: dict, prefix: str = "") -> list[str]:
    """Names of the settings that are not equal, such as "controller.max_delta"."""
    names = []
    for key in sorted({*saved, *current}):
        a, b = saved.get(key), current.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            names += differences(a, b, f"{prefix}{key}.")
        elif a != b:
            names.append(f"{prefix}{key}")
    return names


def training_dict(cfg: Config) -> dict:
    return asdict(cfg.training)
