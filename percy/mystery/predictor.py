"""One of Percy's theories: a network that predicts what the next touch will feel and look like.

It turns each earlier touch into a short note, averages the notes into a memory of the box, and
predicts the next touch from that memory. load_predictors() returns the five trained networks.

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
      def __init__(self):
          super().__init__()
          self.read = nn.Sequential(nn.Linear(324, 128), nn.ReLU(), nn.Linear(128, 64))
          self.predict = nn.Sequential(nn.Linear(68, 128), nn.ReLU(), nn.Linear(128, 320))

      def forward(self, earlier_touch, earlier_outcome, earlier_mask, next_touch):
          # 1. READ: write a small note about every touch
          felt = earlier_outcome.flatten(2)
          notes = self.read(torch.cat([earlier_touch, felt], dim=2))

          # 2. REMEMBER: average the notes, ignoring empty slots
          real = earlier_mask.unsqueeze(2).float()
          memory = (notes * real).sum(dim=1) / real.sum(dim=1).clamp(min=1)

          # 3. PREDICT: use the memory and the next touch to guess
          guess = self.predict(torch.cat([memory, next_touch], dim=1))
          return guess.reshape(-1, 32, 10)
      
def load_predictors():
      predictors = []
      for seed in range(5):
          net = OutcomePredictor()                                       # an empty brain
          net.load_state_dict(torch.load(f"runs/mystery/percy_{seed}.pt"))  # pour in what he learned
          net.eval()                                                     # exam mode, no more learning
          predictors.append(net)
      return predictors
