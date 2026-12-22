"""One of Percy's theories: a network that predicts what the next touch will feel and look like.

To be written by Adelynn. Everything around it is ready: the questions (data.py), a baseline to
beat (baseline.py) and the scoring (scoring.py).

Whatever is written here must work as a function

    predictor(earlier_touch, earlier_outcome, earlier_mask, next_touch) -> prediction

    earlier_touch    (B, 5, 4)       kind of touch as one-hot (nudge, lift, shake), then strength
    earlier_outcome  (B, 5, 32, 10)  32 steps of 0.05 s: 7 joint torques, then box x, y, z. Scaled.
    earlier_mask     (B, 5)          True where there was a touch. The rest is zeros.
    next_touch       (B, 4)          the touch to predict, coded like the earlier ones
    prediction       (B, 32, 10)     the outcome of that touch, scaled like earlier_outcome

B is the number of questions in a batch. A question can have no earlier touches at all.
"""
from __future__ import annotations

import torch
from torch import nn


class OutcomePredictor(nn.Module):
    def forward(self, earlier_touch: torch.Tensor, earlier_outcome: torch.Tensor,
                earlier_mask: torch.Tensor, next_touch: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Adelynn's network goes here")


def load_predictors() -> list[nn.Module]:
    """The five trained predictors. scripts/score_mystery.py calls this."""
    raise NotImplementedError("load the five trained networks here")
