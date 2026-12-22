"""How much does one touch say about each hidden property? Opens the hidden truth.

    uv run python scripts/check_touches.py

A decoder is trained with the true answers, so this shows what is in the signal. It is not
something Percy can do. The score is the share of a property's variation that is recovered on boxes
the decoder has not seen: 1 is perfect, 0 is no better than guessing the average.
"""
from __future__ import annotations

import numpy as np

from percy.config import load_config
from percy.mystery.boxes import KINDS
from percy.mystery.data import DATA, check_settings, load_touches, sensor_noise

PROPERTIES = ("mass", "friction", "offset")
FOLDS, COMPONENTS = 5, 25
GRID = [(gamma, ridge) for gamma in (0.003, 0.01, 0.03) for ridge in (0.03, 0.3, 3.0)]


def kernel(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    return np.exp(-gamma * ((a[:, None] - b[None]) ** 2).sum(axis=2))


def decode(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, gamma: float, ridge: float) -> np.ndarray:
    """Kernel ridge regression on the main components of the recording."""
    mean = x.mean(axis=0)
    _, _, directions = np.linalg.svd(x - mean, full_matrices=False)
    x, x_new = (x - mean) @ directions[:COMPONENTS].T, (x_new - mean) @ directions[:COMPONENTS].T
    spread = x.std(axis=0) + 3.0  # directions that are mostly noise stay small
    x, x_new = x / spread, x_new / spread
    weights = np.linalg.solve(kernel(x, x, gamma) + ridge * np.eye(len(x)), y - y.mean(axis=0))
    return y.mean(axis=0) + kernel(x_new, x, gamma) @ weights


def held_out(x: np.ndarray, y: np.ndarray, box: np.ndarray, seed: int) -> np.ndarray:
    """Predictions for every row by decoders that never saw its box. Their settings are chosen
    inside the training boxes."""
    order = np.random.default_rng(seed).permutation(box.max() + 1)
    fold, result = order[box] % FOLDS, np.empty_like(y)
    for f in range(FOLDS):
        train, inner = fold != f, fold == (f + 1) % FOLDS
        fit = train & ~inner
        errors = np.array([((decode(x[fit], y[fit], x[inner], *g) - y[inner]) ** 2).mean(axis=0)
                           for g in GRID])
        for j, best in enumerate(errors.argmin(axis=0)):
            result[~train, j] = decode(x[train], y[train, j:j + 1], x[~train], *GRID[best])[:, 0]
    return result


def main() -> None:
    cfg = load_config()
    try:
        check_settings(cfg)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    print("share of the variation recovered from one touch, with 95% interval over boxes\n")
    print(f"{'':<14}{'touch':<8}" + "".join(f"{p:>24}" for p in PROPERTIES))
    for name in ("test", "heavy", "zero_gravity"):
        touches = load_touches(name)
        with np.load(DATA / "truth" / f"{name}.npz") as f:
            truth = np.stack([np.log(f["mass"]), f["friction"], f["offset"]], axis=1)
        truth = (truth - truth.mean(axis=0)) / truth.std(axis=0)
        outcome = touches.outcome.numpy() / sensor_noise(cfg)
        for k, kind in enumerate(KINDS):
            box, number = np.nonzero(touches.kind.numpy() == k)
            x = np.column_stack([outcome[box, number].reshape(len(box), -1),
                                 20 * touches.strength.numpy()[box, number]])
            y = truth[box]
            wrong = (held_out(x, y, box, 0) - y) ** 2
            total = (y - y.mean(axis=0)) ** 2
            rng, rows = np.random.default_rng(0), [np.flatnonzero(box == b) for b in np.unique(box)]
            drawn = []
            for _ in range(500):
                r = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
                drawn.append(1 - wrong[r].sum(axis=0) / total[r].sum(axis=0))
            low, high = np.percentile(drawn, [2.5, 97.5], axis=0)
            value = 1 - wrong.sum(axis=0) / total.sum(axis=0)
            print(f"{name:<14}{kind:<8}" + "".join(
                f"{f'{v:.2f} ({a:+.2f} to {b:+.2f})':>24}" for v, a, b in zip(value, low, high)))


if __name__ == "__main__":
    main()
