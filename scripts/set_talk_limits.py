"""Decide on the validation boxes what "sure" and "surprised" mean, and write configs/talk_limits.json.

    uv run python scripts/set_talk_limits.py

Each touch of each validation box is predicted from the box's five other touches. The order of the
notes does not matter to Percy, because he averages them.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from percy.mystery.boxes import KINDS
from percy.mystery.data import Scaler, Touches, load_touches
from percy.mystery.predictor import load_predictors
from percy.mystery.talk import LIMITS_FILE, Mind, headline, late_motion

BETTER = 2 / 3  # "sure" is only earned if close guesses miss at most this share of what wide ones do

# Share of misses that are smaller.
MISSES = {"spot_on": 0.05, "great": 0.2, "typical_miss": 0.5, "usual_miss": 0.8, "bad_bad": 0.9,
          "surprise": 0.95}


def main() -> None:
    mind = Mind(load_predictors(), Scaler.fit(load_touches("train")))
    boxes = load_touches("validation")
    rows: dict[str, list[tuple[float, float]]] = {kind: [] for kind in KINDS}
    for box in range(len(boxes)):
        for last in range(6):
            others = [i for i in range(6) if i != last]
            notes = Touches(boxes.kind[[box]][:, others], boxes.strength[[box]][:, others],
                            boxes.outcome[[box]][:, others])
            kind = KINDS[boxes.kind[box, last]]
            guesses = mind.guesses(notes, kind, float(boxes.strength[box, last]))
            sensed = float(headline(boxes.outcome[box, last], kind))
            rows[kind].append((abs(guesses.mean() - sensed), guesses.std(ddof=1)))
    limits = {}
    for i, kind in enumerate(KINDS):
        miss, spread = np.array(rows[kind]).T
        close, wide = np.quantile(spread, [1 / 3, 2 / 3])
        when_close = np.quantile(miss[spread <= close], 0.8)
        when_wide = np.quantile(miss[spread >= wide], 0.8)
        limits[kind] = dict(zip(MISSES, np.quantile(miss, list(MISSES.values()))),
                            close=close, wide=wide, usual_miss_when_close=when_close,
                            usual_miss_when_wide=when_wide,
                            close_means_better=bool(when_close <= BETTER * when_wide))
        sensed = boxes.outcome[boxes.kind == i]
        if kind == "nudge":
            limits[kind]["moving"] = float(torch.quantile(late_motion(sensed), 0.99))
        else:
            low, high = np.quantile(headline(sensed, kind).numpy(), [0.25, 0.75])
            limits[kind].update(effort_low=low, effort_high=high)
        print(f"{kind}: {len(miss)} predictions")
    limits = {k: {n: v if isinstance(v, bool) else round(float(v), 3) for n, v in d.items()}
              for k, d in limits.items()}
    LIMITS_FILE.write_text(json.dumps({
        "about": "Made by scripts/set_talk_limits.py from the validation boxes only. Nudge in cm, "
                 "lift and shake in Nm. spot_on, great, typical_miss, usual_miss, bad_bad, surprise: "
                 "5, 20, 50, 80, 90 and 95% of misses are smaller. close, wide: the lowest and highest third of spreads.",
        "limits": limits}, indent=2) + "\n")
    print(LIMITS_FILE.read_text())


if __name__ == "__main__":
    main()
