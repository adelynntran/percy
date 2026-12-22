"""Behavior cloning: fit the policy to the steps where the person was steering."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from percy.config import Config
from percy.demos import Episode, episode_paths, load_episode, recording_settings
from percy.policy import BCPolicy, Checkpoint, differences, training_dict

LOG_EVERY = 250


def load_demonstrations(directory: Path, cfg: Config) -> list[Episode]:
    """All demonstrations in a folder. Refuses anything that must not be trained on together."""
    paths = episode_paths(directory)
    if not paths:
        raise ValueError(f"no demonstrations in {directory}")
    episodes = [load_episode(p) for p in paths]
    settings = recording_settings(cfg)
    for path, episode in zip(paths, episodes):
        changed = differences(episode.meta.settings, settings)
        if changed:
            raise ValueError(f"{path} was recorded with different settings: {', '.join(changed)}")
        if not episode.meta.success:
            raise ValueError(f"{path} is a failed attempt")
    sources = {e.meta.source for e in episodes}
    if len(sources) > 1:
        raise ValueError(f"{directory} mixes {' and '.join(sorted(sources))} demonstrations")
    seeds = [e.meta.seed for e in episodes]
    if len(set(seeds)) < len(seeds):
        raise ValueError(f"{directory} has two demonstrations of the same cube position")
    return episodes


def split_episodes(episodes: list[Episode], validation_fraction: float, seed: int,
                   count: int | None = None) -> tuple[list[Episode], list[Episode]]:
    """Choose `count` demonstrations at random and split them into training and validation.

    The split is by episode. Neighbouring steps are nearly identical, so a split by step would
    put copies of the training data into the validation set."""
    count = len(episodes) if count is None else count
    if not 2 <= count <= len(episodes):
        raise ValueError(f"cannot use {count} demonstrations: need at least 2, "
                         f"and there are {len(episodes)}")
    order = np.random.default_rng(seed).permutation(len(episodes))[:count]
    held_out = min(max(1, round(validation_fraction * count)), count - 1)
    chosen = [episodes[i] for i in order]
    return chosen[held_out:], chosen[:held_out]


def steering_steps(episodes: list[Episode], chunk: int) -> tuple[np.ndarray, np.ndarray]:
    """Every step where the person was steering: the observation (N, OBSERVATION_DIM) and the
    next `chunk` steering actions (N, chunk, 4). Pauses are skipped, because the arm stands
    still in them. After the last action the arm stays put."""
    observations, chunks = [], []
    for episode in episodes:
        actions = episode.actions[episode.engaged]
        stay = np.tile([0, 0, 0, actions[-1, 3]], (chunk - 1, 1))
        padded = np.concatenate([actions, stay])
        observations.append(episode.observations[episode.engaged])
        chunks.append(np.stack([padded[i:i + chunk] for i in range(len(actions))]))
    return np.concatenate(observations), np.concatenate(chunks)


def losses(policy: BCPolicy, observations: torch.Tensor,
           actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MSE of the normalized deltas, and cross-entropy of the gripper."""
    delta, grip = policy(observations)
    wanted = (actions[..., :3] - policy.delta_mean) / policy.delta_std
    return F.mse_loss(delta, wanted), F.binary_cross_entropy_with_logits(grip, actions[..., 3])


def train(episodes: list[Episode], cfg: Config, seed: int = 0, count: int | None = None,
          report: Callable[[dict], None] = lambda row: None) -> Checkpoint:
    """Same demonstrations, config and seed: same policy. The final weights are kept, not the
    ones with the lowest validation loss, because that loss is a poor guide to success."""
    tc = cfg.training
    training, validation = split_episodes(episodes, tc.validation_fraction, seed, count)
    observations, actions = steering_steps(training, tc.chunk)
    torch.manual_seed(seed)
    policy = BCPolicy(tc.hidden, tc.chunk)
    policy.fit_normalization(observations, actions[:, 0])  # each real action once

    def tensors(*arrays):
        return [torch.tensor(a, dtype=torch.float32) for a in arrays]

    x, y = tensors(observations, actions)
    x_val, y_val = tensors(*steering_steps(validation, tc.chunk))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=tc.learning_rate,
                                  weight_decay=tc.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, tc.steps)
    history = []
    for step in range(1, tc.steps + 1):
        batch = torch.randint(len(x), (tc.batch_size,))
        loss = sum(losses(policy, x[batch], y[batch]))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % LOG_EVERY == 0 or step == tc.steps:
            with torch.no_grad():
                (train_delta, train_grip), (val_delta, val_grip) = (
                    losses(policy, x, y), losses(policy, x_val, y_val))
            history.append(dict(step=step, train_delta=float(train_delta),
                                train_grip=float(train_grip), val_delta=float(val_delta),
                                val_grip=float(val_grip)))
            report(history[-1])

    policy.eval()
    return Checkpoint(
        policy=policy, source=episodes[0].meta.source, seed=seed,
        train_seeds=[e.meta.seed for e in training],
        validation_seeds=[e.meta.seed for e in validation],
        training=training_dict(cfg), settings=recording_settings(cfg), history=history,
    )
