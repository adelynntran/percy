"""Step 1: do the predictors learn from touching, and do they disagree more when they are about to
be wrong?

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


@dataclass
class Evidence:
    """Error on the last touch of each box, one entry per box. The same questions three times, so
    only the evidence differs."""
    shown: np.ndarray    # with the earlier touches on this box
    hidden: np.ndarray   # without any earlier touch
    swapped: np.ndarray  # with the earlier touches on another box


def _truth(name: str, scaler: Scaler, directory: Path) -> torch.Tensor:
    """The outcome of every question without noise, scaled."""
    with np.load(directory / "truth" / f"{name}.npz") as f:
        return scaler.scale(torch.from_numpy(f["clean"])).flatten(0, 1)


def _judge(predictors: Sequence[Predictor], question: tuple[torch.Tensor, ...],
           clean: torch.Tensor, scaler: Scaler, cfg: Config) -> tuple[torch.Tensor, torch.Tensor]:
    """Error and disagreement for each question, in noise sizes."""
    if len(predictors) < 2:
        raise ValueError("disagreement needs at least two predictors")
    to_noise_sizes = scaler.std / torch.from_numpy(sensor_noise(cfg)).float()

    def size(x: torch.Tensor) -> torch.Tensor:
        return (x * to_noise_sizes).square().mean(dim=(1, 2)).sqrt()

    with torch.no_grad():
        predictions = torch.stack([p(*question) for p in predictors])
    if predictions.shape[1:] != clean.shape:
        raise ValueError(f"a prediction has shape {tuple(predictions.shape[1:])}, "
                         f"expected {tuple(clean.shape)}")
    if not torch.isfinite(predictions).all():
        raise ValueError("a prediction contains NaN or infinity")
    return size(predictions.mean(0) - clean), size(predictions.std(0))


def compare_evidence(predictors: Sequence[Predictor], name: str, scaler: Scaler, cfg: Config,
                     directory: Path = DATA) -> Evidence:
    """Ask about the last touch of each box with its earlier touches shown, hidden and swapped for
    those of the next box in the set. Opens the hidden truth."""
    questions = Questions(load_touches(name, directory), scaler)
    if questions.boxes < 2 or questions.per_box < 2:
        raise ValueError("comparing evidence needs two boxes with two touches")
    last = torch.arange(questions.boxes) * questions.per_box + questions.per_box - 1
    clean = _truth(name, scaler, directory)[last]
    touch, outcome, mask, next_touch = questions.batch(last).question
    asked = [(touch, outcome, mask, next_touch),
             (torch.zeros_like(touch), torch.zeros_like(outcome), torch.zeros_like(mask), next_touch),
             (touch.roll(-1, 0), outcome.roll(-1, 0), mask, next_touch)]
    return Evidence(*(_judge(predictors, q, clean, scaler, cfg)[0].numpy() for q in asked))


def answer(predictors: Sequence[Predictor], name: str, scaler: Scaler, cfg: Config,
           directory: Path = DATA) -> Answers:
    """Let the predictors answer every question of a set. Opens the hidden truth."""
    touches = load_touches(name, directory)
    questions = Questions(touches, scaler)
    clean = _truth(name, scaler, directory)
    errors, spreads = [], []
    for index in torch.arange(len(questions)).split(512):
        error, spread = _judge(predictors, questions.batch(index).question, clean[index], scaler, cfg)
        errors.append(error)
        spreads.append(spread)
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


def mean_with_interval(per_box: np.ndarray, draws: int = 1000,
                       seed: int = 0) -> tuple[float, float, float]:
    """The mean of one value per box, and its 95% interval over redrawn boxes."""
    rng = np.random.default_rng(seed)
    drawn = per_box[rng.integers(len(per_box), size=(draws, len(per_box)))].mean(axis=1)
    return (float(per_box.mean()), *(float(q) for q in np.percentile(drawn, [2.5, 97.5])))


def report(answers: dict[str, Answers], baseline: dict[str, Answers], evidence: Evidence) -> str:
    """The step 1 verdict and the numbers behind it. evidence comes from the test set."""
    lines = [f"{'set':<14}{'error':>8}{'baseline':>10}{'disagreement':>14}"
             "   disagreement and error go together (matched, 95% interval; baseline)"]
    link = {}
    for name, a in answers.items():
        link[name] = with_interval(a, lambda rows: matched_correlation(a, rows))
        lines.append(f"{name:<14}{a.error.mean():>8.2f}{baseline[name].error.mean():>10.2f}"
                     f"{a.disagreement.mean():>14.2f}   "
                     "{:+.2f} ({:+.2f} to {:+.2f}; {:+.2f})".format(
                         *link[name], matched_correlation(baseline[name])))
    lines.append("\nerror by number of earlier touches (each column has other questions, so not judged)")
    for name, a in answers.items():
        lines.append(f"{name:<14}" + "".join(
            f"{a.error[a.earlier == n].mean():>8.2f}" for n in np.unique(a.earlier)))
    lines.append("\nerror by kind of touch")
    for name, a in answers.items():
        lines.append(f"{name:<14}" + "".join(
            f"  {kind} {a.error[a.kind == i].mean():.2f}" for i, kind in enumerate(KINDS)))

    learned = mean_with_interval(evidence.hidden - evidence.shown)
    lines += ["\nerror on the last touch of each test box, the same questions with different evidence",
              f"  earlier touches shown {evidence.shown.mean():.2f}, "
              f"hidden {evidence.hidden.mean():.2f}, "
              f"from another box {evidence.swapped.mean():.2f} (not judged)",
              "  showing them lowers the error by {:.2f} ({:+.2f} to {:+.2f})".format(*learned)]

    skill = with_interval(answers["test"], lambda rows: float(
        (baseline["test"].error[rows] - answers["test"].error[rows]).mean()))
    value, low, _ = link["heavy"]
    checks = [("better than the baseline on ordinary boxes", skill[1] > 0),
              ("earlier touches on a box lower the error (whole interval above 0)", learned[1] > 0),
              (f"disagreement warns of errors on heavy boxes (at least {PASS:.1f}, and the whole "
               "interval above 0)", value >= PASS and low > 0)]
    lines += ["", *(f"{'yes' if ok else 'NO '}  {text}" for text, ok in checks),
              f"\nStep 1: {'PASS' if all(ok for _, ok in checks) else 'not passed'}"]
    return "\n".join(lines)

