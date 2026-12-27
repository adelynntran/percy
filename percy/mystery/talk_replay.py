"""Plays one box again in the simulator and lets Percy talk about it.

Two sides that must not mix. The world knows the real box and moves it. The mind gets only what the
sensors recorded, with their noise, exactly as in the data sets.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from percy.config import Config
from percy.mystery.boxes import EARTH, KINDS, Box, MysteryEnv, Touch
from percy.mystery.data import Touches, draw_box, sensor_noise
from percy.mystery.talk import (
    STORIES, Limits, Mind, Thought, headline, late_motion, pick_box, speak,
)


@dataclass
class Scene:
    """One stop in a replay: an optional touch to show, then what Percy says."""
    title: str                               # from the narrator, not from Percy
    said: list[tuple[str, str]]              # (name of the line, text)
    touch: Touch | None = None               # play this first
    shift: np.ndarray | None = None
    guesses: list[tuple[float, ...]] = field(default_factory=list)  # about the last touch, so far
    sensed: float | None = None


@dataclass
class Story:
    name: str
    index: int
    box: Box          # for the simulator only
    gravity: float
    kind: str         # of the last touch
    scenes: list[Scene]


def _strength(value: float) -> str:
    return "gentle" if value < 1 / 3 else "medium" if value < 2 / 3 else "hard"


def tell(name: str, cfg: Config, mind: Mind, words: dict[str, str], limits: Limits,
         make_env: Callable[[Config, float], MysteryEnv] = MysteryEnv) -> Story:
    set_name = STORIES[name][0]
    gravity = 0.0 if set_name == "zero_gravity" else EARTH
    planned = np.array([[t.kind for t in draw_box(cfg, set_name, i)[1]]
                        for i in range(cfg.mystery.boxes[set_name])])
    index = pick_box(name, planned)

    # The world: what happens, and what the sensors make of it.
    box, touches, shifts, noise = draw_box(cfg, set_name, index)
    env = make_env(cfg, gravity)
    env.set_box(box)
    clean = np.stack([env.touch(t, s) for t, s in zip(touches, shifts)])
    recorded = clean + sensor_noise(cfg) * noise.standard_normal(clean.shape)
    known = Touches(torch.tensor([[t.kind for t in touches]]),
                    torch.tensor([[t.strength for t in touches]], dtype=torch.float32),
                    torch.from_numpy(recorded.astype(np.float32))[None])

    # The mind: from here on, only `known`.
    last = len(touches) - 1
    kind, strength = KINDS[touches[last].kind], touches[last].strength

    def notes(n: int) -> Touches:
        return Touches(known.kind[:, :n], known.strength[:, :n], known.outcome[:, :n])

    def sensed(i: int) -> float:
        return float(headline(known.outcome[0, i], KINDS[touches[i].kind]))

    guesses = [tuple(float(g) for g in mind.guesses(notes(n), kind, strength))
               for n in range(last + 1)]
    no_notes = float(np.mean(guesses[0]))
    scenes = [Scene(f"A new box. Last touch will be a {_strength(strength)} {kind}.",
                    speak("meet", Thought(kind, 0, guesses[0], no_notes), words, limits),
                    guesses=guesses[:1])]
    if gravity == 0:
        scenes[0].title = "A new box. Gravity is off, and nobody tells Percy. " + (
            f"Last touch will be a {_strength(strength)} {kind}.")
    for i in range(last):
        this = KINDS[touches[i].kind]
        thought = Thought(kind, i + 1, guesses[i + 1], no_notes, before=float(np.mean(guesses[i])),
                          note_kind=this, note_sensed=sensed(i))
        scenes.append(Scene(f"Touch {i + 1}: {_strength(touches[i].strength)} {this}",
                            speak("note", thought, words, limits), touches[i], shifts[i],
                            guesses[:i + 2]))
    ends = [float(np.mean(mind.guesses(notes(last), kind, s))) for s in (0.0, 1.0)]
    thought = Thought(kind, last, guesses[last], no_notes, strength_effect=abs(ends[1] - ends[0]))
    scenes.append(Scene(f"Before the last touch: {_strength(strength)} {kind}",
                        speak("predict", thought, words, limits), guesses=guesses))
    thought = Thought(kind, last, guesses[last], no_notes, sensed=sensed(last),
                      moving=float(late_motion(known.outcome[0, last])) if kind == "nudge" else None)
    scenes.append(Scene(f"The last touch: {_strength(strength)} {kind}",
                        speak("result", thought, words, limits), touches[last], shifts[last],
                        guesses, sensed(last)))
    return Story(name, index, box, gravity, kind, scenes)
