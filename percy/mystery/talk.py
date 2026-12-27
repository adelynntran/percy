"""Percy says what he thinks. Every line is chosen by a computed number, never by a language model.

1. Mind turns his notes into numbers: the five guesses, their spread, how far a note moved them.
2. LINES says which numbers must hold before a line may be said.
3. configs/percy_lines.txt holds the words. configs/talk_limits.json holds what "sure" and
   "surprised" mean, measured on the validation boxes by scripts/set_talk_limits.py.

Talking only reads. It changes no action, prediction or score. See docs/how_percy_thinks.md.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from percy.config import ROOT
from percy.mystery.boxes import KINDS
from percy.mystery.data import Scaler, Touches, encode_touch

LINES_FILE = ROOT / "configs" / "percy_lines.txt"
LIMITS_FILE = ROOT / "configs" / "talk_limits.json"

# Which box each replay shows, fixed before any replay was made: the FIRST box of the set whose
# last touch is of this kind. Only the planned touches decide, never what happened.
STORIES = {"lift": ("validation", "lift"), "zero_gravity": ("zero_gravity", "nudge")}

HOLD = 10  # steps, 0.5 s: one full swing of a shake, so that swinging averages out
UNIT = {"nudge": "cm", "lift": "Nm", "shake": "Nm"}


def pick_box(story: str, kinds: np.ndarray) -> int:
    """kinds: (boxes, touches), the planned touches of the story's set."""
    return int(np.flatnonzero(kinds[:, -1] == KINDS.index(STORIES[story][1]))[0])


def headline(outcome: torch.Tensor, kind: str) -> torch.Tensor:
    """The one number Percy talks about. outcome: (..., STEPS, CHANNELS) in Nm and metres.
    Nudge: how far the box is from the middle at the end, in cm. Lift and shake: the effort of
    joint 2, the shoulder, over the last half second, in Nm."""
    if kind == "nudge":
        return outcome[..., -1, 7] * 100
    return outcome[..., -HOLD:, 1].mean(-1).abs()


def late_motion(outcome: torch.Tensor) -> torch.Tensor:
    """How far the box moved in a quarter of a second at the end, in cm."""
    x = outcome[..., 7] * 100
    return (x[..., -3:].mean(-1) - x[..., -8:-5].mean(-1)).abs()


class Mind:
    """The five trained networks. It gets what Percy sensed and nothing about the real box."""

    def __init__(self, predictors: Sequence[Callable[..., torch.Tensor]], scaler: Scaler):
        self.predictors, self.scaler = predictors, scaler

    def guesses(self, notes: Touches, kind: str, strength: float) -> np.ndarray:
        """The five guesses of the headline number of the next touch. notes: one box, (1, N)."""
        n = notes.kind.shape[1]
        slots = max(n, 1)
        touch, outcome = torch.zeros(1, slots, 4), torch.zeros(1, slots, *notes.outcome.shape[2:])
        mask = torch.zeros(1, slots, dtype=torch.bool)
        if n:
            touch[:], mask[:] = encode_touch(notes.kind, notes.strength), True
            outcome[:] = self.scaler.scale(notes.outcome)
        ahead = encode_touch(torch.tensor([KINDS.index(kind)]), torch.tensor([strength]))
        with torch.no_grad():
            predicted = torch.stack([p(touch, outcome, mask, ahead) for p in self.predictors])
        return headline(predicted * self.scaler.std + self.scaler.mean, kind)[:, 0].numpy()


@dataclass(frozen=True)
class Thought:
    """Everything a line may depend on. None means that it is not known at this moment."""
    kind: str                         # the touch that the guesses are about
    notes: int                        # how many notes he has
    guesses: tuple[float, ...]        # the five guesses, with these notes
    no_notes: float                   # the average guess without any notes
    before: float | None = None       # the average guess before the newest note
    strength_effect: float = 0.0      # how much the guess differs between a gentle and a hard touch
    note_kind: str | None = None      # the newest note
    note_sensed: float | None = None
    sensed: float | None = None       # what the last touch turned out to be
    moving: float | None = None       # late_motion of the last touch, if it was a nudge

    @property
    def guess(self) -> float:
        return float(np.mean(self.guesses))

    @property
    def spread(self) -> float:
        return float(np.std(self.guesses, ddof=1))

    @property
    def notes_effect(self) -> float:
        return abs(self.guess - self.no_notes)

    @property
    def miss(self) -> float:
        return abs(self.guess - self.sensed)


# ---- when a line may be said ---------------------------------------------------------------

Limits = dict[str, dict[str, float]]  # by kind of touch, see scripts/set_talk_limits.py


def _close(t: Thought, m: Limits) -> bool:
    return t.notes > 0 and t.spread <= m[t.kind]["close"]


def _all_far(t: Thought, m: Limits) -> bool:
    """The average is surprisingly far off, and so is each of the five guesses alone."""
    return min(t.miss, *(abs(g - t.sensed) for g in t.guesses)) > m[t.kind]["surprise"]


def _effort(t: Thought) -> bool:
    return t.note_kind in ("lift", "shake")


# moment: name of the line: condition. At each moment every line whose condition holds is said, in
# this order.
LINES: dict[str, dict[str, Callable[[Thought, Limits], bool]]] = {
    "meet": {
        "average_box": lambda t, m: t.notes == 0,
    },
    "note": {
        "felt_nudge": lambda t, m: t.note_kind == "nudge",
        "felt_effort": lambda t, m: _effort(t),
        "effort_high": lambda t, m: _effort(t) and t.note_sensed > m[t.note_kind]["effort_high"],
        "effort_low": lambda t, m: _effort(t) and t.note_sensed < m[t.note_kind]["effort_low"],
        "note_moved_guess": lambda t, m: abs(t.guess - t.before) > m[t.kind]["typical_miss"],
        "note_kept_guess": lambda t, m: abs(t.guess - t.before) <= m[t.kind]["typical_miss"],
    },
    "predict": {
        "predict_nudge": lambda t, m: t.kind == "nudge",
        "predict_effort": lambda t, m: t.kind != "nudge",
        "why_notes": lambda t, m: t.notes > 0 and t.notes_effect > m[t.kind]["typical_miss"],
        "why_touch": lambda t, m: (t.notes_effect <= m[t.kind]["typical_miss"]
                                   and t.strength_effect > t.notes_effect),
        "sure": lambda t, m: _close(t, m) and bool(m[t.kind]["close_means_better"]),
        "agree_only": lambda t, m: _close(t, m) and not m[t.kind]["close_means_better"],
        "split": lambda t, m: t.spread >= m[t.kind]["wide"],
        "usual_miss": lambda t, m: t.notes > 0,
    },
    "result": {
        "result_nudge": lambda t, m: t.kind == "nudge",
        "result_effort": lambda t, m: t.kind != "nudge",
        "still_moving": lambda t, m: t.moving is not None and t.moving > m["nudge"]["moving"],
        # Exactly one of these six is the verdict.
        "spot_on": lambda t, m: t.miss <= m[t.kind]["spot_on"],
        "as_expected": lambda t, m: m[t.kind]["spot_on"] < t.miss <= m[t.kind]["usual_miss"],
        "bit_off": lambda t, m: m[t.kind]["usual_miss"] < t.miss <= m[t.kind]["surprise"],
        "surprised": lambda t, m: t.miss > m[t.kind]["surprise"] and not _all_far(t, m),
        "agreed_and_wrong": lambda t, m: _all_far(t, m) and _close(t, m),
        "all_five_wrong": lambda t, m: _all_far(t, m) and not _close(t, m),
        # Not when he is surprised: "the notes helped" would hide that he is still far off.
        "notes_helped": lambda t, m: (t.miss <= m[t.kind]["surprise"]
                                      and abs(t.no_notes - t.sensed) - t.miss
                                      > m[t.kind]["typical_miss"]),
        "notes_hurt": lambda t, m: (t.miss - abs(t.no_notes - t.sensed)
                                    > m[t.kind]["typical_miss"]),
        "new_note": lambda t, m: t.sensed is not None,
    },
}
CONDITIONS = {name: rule for moment in LINES.values() for name, rule in moment.items()}


# ---- the words -----------------------------------------------------------------------------

# Words that would claim something Percy does not know or do, whatever line they are in.
NEVER = {
    r"\b(weigh\w*|heav\w*|light(er|est)?|mass|grams?|kg)\b": "he never predicts a weight",
    r"\b(friction|slipper\w*|sticky|grippy)\b": "he never predicts slipperiness",
    r"\b(camera|eyes?|(i|percy) (can )?see|(i|percy) saw|looks? like)\b": "he has no camera",
    r"\b(i|percy) (choose|chose|pick|picked|want( to)? try|decided?)\b": "he does not choose his touches yet",
    r"\b(gravity|space)\b": "nobody tells him that gravity is off",
    r"\b(good|bad)\b": "how often he says it is measured, so write {good} or {bad}",
}
# Words that only fit where their condition is true.
WRONG = {"surprised", "agreed_and_wrong", "all_five_wrong"}
AMAZED = {"spot_on", "agreed_and_wrong", "all_five_wrong"}
ONLY_IN = {r"(?<!not )\b(sure|certain|confident)\b": {"sure"}, r"\bsurpris\w*": WRONG,
           r"\bamaz\w*": AMAZED,
           r"{good}": {"spot_on", "as_expected"}, r"{bad}": {"bit_off"} | WRONG}
FIELDS = {"kind", "notes", "guess", "low", "high", "no_notes", "before", "usual_miss", "note_kind",
          "note_sensed", "sensed", "miss", "good", "bad"}


def load_lines(path: Path = LINES_FILE) -> dict[str, str]:
    """Reads the words and refuses a file with a missing, unknown or untrue line."""
    lines: dict[str, str] = {}
    name = None
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        header = re.fullmatch(r"\[(\w+)\]", text)
        if header:
            name = header[1]
            if name not in CONDITIONS or name in lines:
                raise ValueError(f"{path.name}, line {number}: [{name}] is unknown or used twice")
            lines[name] = ""
        elif name is None:
            raise ValueError(f"{path.name}, line {number}: words before the first [name]")
        else:
            lines[name] = f"{lines[name]} {text}".strip()
    missing = [n for n in CONDITIONS if not lines.get(n)]
    if missing:
        raise ValueError(f"{path.name}: no words for {', '.join(missing)}")
    for name, text in lines.items():
        unknown = set(re.findall(r"{(.*?)}", text)) - FIELDS
        if unknown:
            raise ValueError(f"[{name}] uses {unknown}. Possible: {', '.join(sorted(FIELDS))}")
        plain = re.sub(r"{.*?}", "", text).lower()
        for pattern, reason in NEVER.items():
            if found := re.search(pattern, plain):
                raise ValueError(f'[{name}] may not say "{found[0]}": {reason}')
        for pattern, allowed in ONLY_IN.items():
            if name not in allowed and (found := re.search(pattern, text.lower())):
                raise ValueError(f'"{found[0]}" is only allowed in {", ".join(sorted(allowed))}, '
                                 f"not in [{name}]")
        if re.search(r"\bamaz", plain) and not re.search(r"{(good|bad)}", text):
            raise ValueError(f"[{name}]: amaze needs {{good}} or {{bad}} beside it, so that people "
                             "can tell which kind it is")
    return lines


def load_limits(path: Path = LIMITS_FILE) -> Limits:
    return json.loads(path.read_text())["limits"]


def score(t: Thought, limits: Limits, word: str) -> str:
    """More "good": closer. More "bad": further off. Empty if the word does not fit."""
    if t.sensed is None:
        return ""
    m = limits[t.kind]
    if word == "good":
        times = sum(t.miss <= m[limit] for limit in ("great", "typical_miss", "usual_miss"))
    else:
        times = sum(t.miss > m[limit] for limit in ("usual_miss", "bad_bad", "surprise"))
    return " ".join([word] * times).capitalize()


def _fields(t: Thought, limits: Limits) -> dict[str, str]:
    def show(value: float | None, kind: str | None) -> str:
        if value is None or kind is None:
            return "?"
        return f"{value:.1f} cm" if kind == "nudge" else f"{value:.2f} Nm"
    return {"good": score(t, limits, "good"), "bad": score(t, limits, "bad"), "kind": t.kind, "notes": str(t.notes), "note_kind": str(t.note_kind),
            "guess": show(t.guess, t.kind), "low": show(min(t.guesses), t.kind),
            "high": show(max(t.guesses), t.kind), "no_notes": show(t.no_notes, t.kind),
            "before": show(t.before, t.kind), "sensed": show(t.sensed, t.kind),
            "usual_miss": show(limits[t.kind]["usual_miss"], t.kind),
            "miss": show(None if t.sensed is None else t.miss, t.kind),
            "note_sensed": show(t.note_sensed, t.note_kind)}


def say(name: str, thought: Thought, words: dict[str, str], limits: Limits) -> str:
    """The only way to get a line. Refuses if its condition does not hold."""
    if not CONDITIONS[name](thought, limits):
        raise ValueError(f"[{name}] is not true now")
    return words[name].format(**_fields(thought, limits))


def speak(moment: str, thought: Thought, words: dict[str, str],
          limits: Limits) -> list[tuple[str, str]]:
    """All lines that are true at this moment, as (name, text)."""
    return [(name, say(name, thought, words, limits)) for name, rule in LINES[moment].items()
            if rule(thought, limits)]
