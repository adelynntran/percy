"""The trivial predictor: what this kind of touch does on average, whatever the box.

It ignores the earlier touches. A predictor that is not clearly better has learned nothing about
the individual box."""
from __future__ import annotations

import torch

from percy.mystery.boxes import CHANNELS, KINDS, STEPS
from percy.mystery.data import Questions


class AverageOutcome:
    """For each kind of touch, a quadratic in its strength. Several of them, each fitted to its
    own random half of the boxes, stand in for predictors that can disagree."""

    def __init__(self, train: Questions, seed: int):
        half = torch.randperm(train.boxes, generator=torch.Generator().manual_seed(seed))
        half = half[:max(1, train.boxes // 2)]
        touch, outcome = train.touch[half].flatten(0, 1), train.outcome[half].flatten(0, 1)
        self.weights = torch.linalg.lstsq(self._features(touch), outcome.flatten(1).double(),
                                          driver="gelsd").solution

    @staticmethod
    def _features(touch: torch.Tensor) -> torch.Tensor:
        kind, s = touch[:, :len(KINDS)].double(), touch[:, -1:].double()
        return torch.cat([kind, kind * s, kind * s**2], dim=1)

    def __call__(self, earlier_touch, earlier_outcome, earlier_mask, next_touch) -> torch.Tensor:
        return (self._features(next_touch) @ self.weights).float().unflatten(1, (STEPS, CHANNELS))
