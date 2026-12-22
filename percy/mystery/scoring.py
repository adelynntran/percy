"""Step 1: do the predictors disagree more when they are about to be wrong?

Comparing all questions at once would be too easy. A hard shake is harder to predict than a gentle
nudge, and a first touch harder than a sixth, for any box. So questions are only compared with
questions about the same kind of touch after the same number of earlier touches, and the effect of
strength is removed. What remains is about the box.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from percy.config import Config
from percy.mystery.boxes import KINDS
from percy.mystery.data import DATA, Questions, Scaler, load_touches, sensor_noise

Predictor = Callable[..., torch.Tensor]
PASS = 0.3  # smallest matched correlation that counts. Chosen before any predictor was trained.


@dataclass
class Answers:
    """One entry per question. Error and disagreement are in noise sizes: 1 means as large as the
    sensor noise, averaged over the recording."""
    error: np.ndarray         # the average prediction against the outcome without noise
    disagreement: np.ndarray  # spread of the predictions
    kind: np.ndarray
    strength: np.ndarray
    earlier: np.ndarray       # number of earlier touches
    box: np.ndarray


def answer(predictors: Sequence[Predictor], name: str, scaler: Scaler, cfg: Config,
           directory: Path = DATA) -> Answers:
    """Let the predictors answer every question of a set. Opens the hidden truth."""
    if len(predictors) < 2:
        raise ValueError("disagreement needs at least two predictors")
    touches = load_touches(name, directory)
    questions = Questions(touches, scaler)
    with np.load(directory / "truth" / f"{name}.npz") as f:
        clean = scaler.scale(torch.from_numpy(f["clean"])).flatten(0, 1)
    to_noise_sizes = scaler.std / torch.from_numpy(sensor_noise(cfg)).float()

    def size(x: torch.Tensor) -> torch.Tensor:
        return (x * to_noise_sizes).square().mean(dim=(1, 2)).sqrt()

    errors, spreads = [], []
    with torch.no_grad():
        for index in torch.arange(len(questions)).split(512):
            question = questions.batch(index).question
            predictions = torch.stack([p(*question) for p in predictors])
            if predictions.shape[1:] != clean[index].shape:
                raise ValueError(f"a prediction has shape {tuple(predictions.shape[1:])}, "
                                 f"expected {tuple(clean[index].shape)}")
            if not torch.isfinite(predictions).all():
                raise ValueError("a prediction contains NaN or infinity")
            errors.append(size(predictions.mean(0) - clean[index]))
            spreads.append(size(predictions.std(0)))
    number = np.arange(len(questions))
    return Answers(torch.cat(errors).numpy(), torch.cat(spreads).numpy(),
                   touches.kind.flatten().numpy(), touches.strength.flatten().numpy(),
                   number % questions.per_box, number // questions.per_box)


def _ranks(v: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def _obvious(strength: np.ndarray, earlier: np.ndarray) -> np.ndarray:
    """What a question says without knowing the box: a flexible curve in the strength, and a level
    and slope for each number of earlier touches."""
    s = 2 * strength - 1
    groups = (earlier[:, None] == np.unique(earlier)).astype(float)
    return np.column_stack([groups, groups * s[:, None], *(s**k for k in range(2, 7))])


def matched_correlation(a: Answers, rows: np.ndarray | None = None) -> float:
    """Rank correlation between disagreement and error among comparable questions, averaged over
    the kinds of touch. 1: always more disagreement where the error is larger. 0: no link."""
    rows = np.arange(len(a.error)) if rows is None else rows
    links = []
    for kind in np.unique(a.kind[rows]):
        r = rows[a.kind[rows] == kind]
        obvious = _obvious(a.strength[r], a.earlier[r])
        if len(r) < 3 * obvious.shape[1]:
            raise ValueError(f"only {len(r)} questions about one kind of touch, too few to compare")
        values = np.column_stack([_ranks(a.disagreement[r]), _ranks(a.error[r])])
        rest = values - obvious @ np.linalg.lstsq(obvious, values, rcond=None)[0]
        spread = rest.std(axis=0)
        # Nothing left to compare counts as no link.
        links.append((rest[:, 0] * rest[:, 1]).mean() / spread.prod() if spread.min() > 1e-6 else 0)
    return float(np.mean(links))


def with_interval(a: Answers, measure: Callable[[np.ndarray], float], draws: int = 1000,
                  seed: int = 0) -> tuple[float, float, float]:
    """A value and its 95% interval. Boxes are redrawn, not questions, because the questions about
    one box are alike."""
    rng, per_box = np.random.default_rng(seed), len(a.box) // len(np.unique(a.box))
    boxes = np.arange(len(a.box)).reshape(-1, per_box)
    drawn = [measure(boxes[rng.integers(len(boxes), size=len(boxes))].ravel())
             for _ in range(draws)]
    return (measure(np.arange(len(a.box))), *(float(q) for q in np.percentile(drawn, [2.5, 97.5])))


def report(answers: dict[str, Answers], baseline: dict[str, Answers]) -> str:
    """The step 1 verdict and the numbers behind it."""
    lines = [f"{'set':<14}{'error':>8}{'baseline':>10}{'disagreement':>14}"
             "   disagreement and error go together (matched, 95% interval; baseline)"]
    link = {}
    for name, a in answers.items():
        link[name] = with_interval(a, lambda rows: matched_correlation(a, rows))
        lines.append(f"{name:<14}{a.error.mean():>8.2f}{baseline[name].error.mean():>10.2f}"
                     f"{a.disagreement.mean():>14.2f}   "
                     "{:+.2f} ({:+.2f} to {:+.2f}; {:+.2f})".format(
                         *link[name], matched_correlation(baseline[name])))
    lines.append("\nerror by number of earlier touches (falls if the predictors learn from touching)")
    for name, a in answers.items():
        lines.append(f"{name:<14}" + "".join(
            f"{a.error[a.earlier == n].mean():>8.2f}" for n in np.unique(a.earlier)))
    lines.append("\nerror by kind of touch")
    for name, a in answers.items():
        lines.append(f"{name:<14}" + "".join(
            f"  {kind} {a.error[a.kind == i].mean():.2f}" for i, kind in enumerate(KINDS)))

    skill = with_interval(answers["test"], lambda rows: float(
        (baseline["test"].error[rows] - answers["test"].error[rows]).mean()))
    value, low, _ = link["heavy"]
    checks = [("better than the baseline on ordinary boxes", skill[1] > 0),
              (f"disagreement warns of errors on heavy boxes (at least {PASS:.1f}, and the whole "
               "interval above 0)", value >= PASS and low > 0)]
    lines += ["", *(f"{'yes' if ok else 'NO '}  {text}" for text, ok in checks),
              f"\nStep 1: {'PASS' if all(ok for _, ok in checks) else 'not passed'}"]
    return "\n".join(lines)

