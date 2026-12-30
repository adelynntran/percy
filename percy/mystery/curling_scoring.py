"""Points in the curling game, the opponents that follow a fixed rule, and the verdict.

A miss is in the unit of its job: m for the line, rad for straight, N for the egg. Points make the
jobs comparable: 100 is the average miss of the best action without any touch. Lower is better.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from percy.config import Config
from percy.mystery.curling import CHOICES, FORCES, LIFT, PUSH


def miss_table(truth: dict[str, np.ndarray], job: str, line: np.ndarray, dropped: float,
               per_repeat: bool = False) -> np.ndarray:
    """The miss of every possible action, (N, actions). The misses of the repeats are averaged, not
    their endings. With per_repeat (N, repeats, actions)."""
    if job == "line":
        miss = np.abs(truth["slide"] - np.asarray(line)[:, None, None])
    elif job == "straight":
        miss = np.abs(truth["turn"])
    elif job == "egg":
        extra = FORCES - truth["least_force"][..., None]
        miss = np.where(extra >= 0, extra, dropped)
    else:
        raise ValueError(f"no job called {job}")
    return miss if per_repeat else miss.mean(axis=1)


@dataclass(frozen=True)
class Scale:
    """What counts as 100 points, for each job. Fixed on validation boxes, the same for everyone."""
    hundred: dict[str, float]

    @classmethod
    def fit(cls, truth: dict[str, np.ndarray], lines: tuple[float, float], dropped: float) -> "Scale":
        """Without a touch every box looks the same, so one action has to do for all of them. For
        the line it may depend on where the line is, because every player is told."""
        n = len(truth["mass"])
        places = np.linspace(*lines, 21)
        line = np.mean([miss_table(truth, "line", np.full(n, x), dropped).mean(axis=0).min()
                        for x in places])
        return cls({"line": float(line),
                    **{job: float(miss_table(truth, job, np.zeros(n), dropped).mean(axis=0).min())
                       for job in ("straight", "egg")}})

    def points(self, miss: np.ndarray, job: str) -> np.ndarray:
        return 100 * miss / self.hundred[job]


def weights(main: np.ndarray, main_weight: float) -> np.ndarray:
    """(N, 2): how much the line and the egg count."""
    line = np.where(np.asarray(main) == 0, main_weight, 1 - main_weight)
    return np.column_stack([line, 1 - line])


def main_points(points: np.ndarray, main: np.ndarray, main_weight: float) -> np.ndarray:
    """One number for each box from its points (N, 2) for line and egg."""
    return (points * weights(main, main_weight)).sum(axis=1)


# ---- choosing the second touch -------------------------------------------------------------
# A choice is a row of shares over CHOICES. Nothing is drawn: tied touches are all played and
# their scores averaged.


def equal_shares(tied: np.ndarray) -> np.ndarray:
    return tied / tied.sum(axis=-1, keepdims=True)


def random_choice(n: int) -> np.ndarray:
    """A push or a lift with equal chance, then any touch of that kind with equal chance."""
    kinds = np.array([t.kind for t in CHOICES])
    share = np.where(kinds == PUSH, 0.5 / (kinds == PUSH).sum(), 0.5 / (kinds == LIFT).sum())
    return np.tile(share, (n, 1))


def lowest_miss(expected: np.ndarray, main: np.ndarray, main_weight: float) -> np.ndarray:
    """The touch after which the weighted expected miss is smallest. `expected` (N, touches, 2)
    holds what the player expects for line and egg after each touch, in points."""
    total = np.einsum("ntj,nj->nt", expected, weights(main, main_weight))
    return equal_shares(total == total.min(axis=1, keepdims=True))


def biggest_doubt(doubt: np.ndarray, expected: np.ndarray, tie: float) -> tuple[np.ndarray, np.ndarray]:
    """Take the job with the larger expected miss now, then the touch that should leave the smallest
    miss on it. `doubt` (N, 2) and `expected` (N, touches, 2) come from the player it is compared
    with, in points, without job weights. Doubts closer than `tie` count as equal.

    Returns the choice (N, touches), and how much of it goes to the line and the egg (N, 2)."""
    jobs = equal_shares(doubt > doubt.max(axis=1, keepdims=True) - tie)
    best = equal_shares((expected == expected.min(axis=1, keepdims=True)).transpose(0, 2, 1))
    return np.einsum("nj,njt->nt", jobs, best), jobs


def play(choice: np.ndarray, points_after: np.ndarray) -> np.ndarray:
    """(N,): the points of a choice, from the points after each possible touch (N, touches)."""
    if not np.allclose(choice.sum(axis=1), 1):
        raise ValueError("the shares of a choice must add up to 1")
    return (choice * points_after).sum(axis=1)


# ---- verdict -------------------------------------------------------------------------------


def lead(opponent: np.ndarray, player: np.ndarray, draws: int = 2000,
         seed: int = 0) -> tuple[float, float, float]:
    """How many points the player is better, with a 95% interval. Both (Percys, N), on the same
    boxes, or (N,) for a single player. Percys are redrawn first, then boxes."""
    gain = np.atleast_2d(opponent) - np.atleast_2d(player)
    rng, (percys, n) = np.random.default_rng(seed), gain.shape
    drawn = [gain[rng.integers(percys, size=percys)].mean(axis=0)[rng.integers(n, size=n)].mean()
             for _ in range(draws)]
    return (float(gain.mean()), *(float(q) for q in np.percentile(drawn, [2.5, 97.5])))


def verdict(leads: dict[str, tuple[float, float, float]], cfg: Config, which: str) -> bool:
    """Passed only if every opponent is beaten by the mark, with the whole interval above zero.
    `which` is "check" or "exam"."""
    mark = cfg.curling.pass_marks[which]
    if mark is None:
        raise PermissionError("Adelynn has not confirmed the pass marks yet")
    if not leads:
        raise ValueError("no opponent")
    return all(value >= mark and low > 0 for value, low, _ in leads.values())
