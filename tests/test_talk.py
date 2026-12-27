"""Percy may only say what is true. No trained networks or data needed."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from percy.mystery.boxes import KINDS
from percy.mystery.data import Questions, Scaler, Touches
from percy.mystery.talk import (
    CONDITIONS, LINES, LINES_FILE, STORIES, Mind, Thought, headline, late_motion, load_limits,
    load_lines, pick_box, say, speak,
)

NUDGE = dict(spot_on=0.03, great=0.1, typical_miss=0.3, usual_miss=0.7, bad_bad=1.0, surprise=1.4, close=0.1, wide=0.2, moving=0.4,
             close_means_better=False)
EFFORT = dict(spot_on=0.005, great=0.015, typical_miss=0.05, usual_miss=0.1, bad_bad=0.15, surprise=0.2, close=0.04, wide=0.06,
              effort_low=0.4, effort_high=0.9, close_means_better=True)
LIMITS = {"nudge": NUDGE, "lift": EFFORT, "shake": EFFORT | {"close_means_better": False}}


def guesses(middle, spread):
    pattern = np.array([-1, -1, 0, 1, 1]) / np.std([-1, -1, 0, 1, 1], ddof=1)
    return tuple(middle + spread * pattern)


NUDGE_NOW = Thought("nudge", 5, guesses(8.0, 0.05), no_notes=8.1, before=8.0, strength_effect=4.0,
                    note_kind="nudge", note_sensed=7.0, sensed=8.2, moving=0.1)
LIFT_NOW = Thought("lift", 5, guesses(0.50, 0.02), no_notes=0.70, before=0.60, strength_effect=0.01,
                   note_kind="lift", note_sensed=0.60, sensed=0.52)

# For every line: a moment when it is true, and one when it is not. Worked out by hand.
EXAMPLES = {
    "average_box": (replace(LIFT_NOW, notes=0), LIFT_NOW),
    "felt_nudge": (NUDGE_NOW, LIFT_NOW),
    "felt_effort": (LIFT_NOW, NUDGE_NOW),
    "effort_high": (replace(LIFT_NOW, note_sensed=0.95), LIFT_NOW),
    "effort_low": (replace(LIFT_NOW, note_sensed=0.35), LIFT_NOW),
    "note_moved_guess": (LIFT_NOW, replace(LIFT_NOW, before=0.51)),
    "note_kept_guess": (replace(LIFT_NOW, before=0.51), LIFT_NOW),
    "predict_nudge": (NUDGE_NOW, LIFT_NOW),
    "predict_effort": (LIFT_NOW, NUDGE_NOW),
    "why_notes": (LIFT_NOW, NUDGE_NOW),
    "why_touch": (NUDGE_NOW, LIFT_NOW),
    "sure": (LIFT_NOW, replace(LIFT_NOW, guesses=guesses(0.5, 0.05))),
    "agree_only": (NUDGE_NOW, LIFT_NOW),
    "split": (replace(LIFT_NOW, guesses=guesses(0.5, 0.07)), LIFT_NOW),
    "usual_miss": (LIFT_NOW, replace(LIFT_NOW, notes=0)),
    "result_nudge": (NUDGE_NOW, LIFT_NOW),
    "result_effort": (LIFT_NOW, NUDGE_NOW),
    "still_moving": (replace(NUDGE_NOW, moving=5.0), NUDGE_NOW),
    "as_expected": (LIFT_NOW, replace(LIFT_NOW, sensed=0.65)),
    "bit_off": (replace(LIFT_NOW, sensed=0.65), LIFT_NOW),
    "spot_on": (replace(LIFT_NOW, sensed=0.503), LIFT_NOW),
    # surprised: the average is 1.5 cm off, but one of the five guesses is nearer
    "surprised": (replace(NUDGE_NOW, sensed=9.5, guesses=guesses(8.0, 0.5)), NUDGE_NOW),
    "agreed_and_wrong": (replace(NUDGE_NOW, sensed=40.0),
                         replace(NUDGE_NOW, sensed=40.0, guesses=guesses(8.0, 0.15))),
    "all_five_wrong": (replace(NUDGE_NOW, sensed=40.0, guesses=guesses(8.0, 0.5)),
                       replace(NUDGE_NOW, sensed=10.0, guesses=guesses(8.0, 1.0))),
    "notes_helped": (LIFT_NOW, replace(LIFT_NOW, sensed=0.70)),
    "notes_hurt": (replace(LIFT_NOW, sensed=0.70), LIFT_NOW),
    "new_note": (LIFT_NOW, replace(LIFT_NOW, sensed=None)),
}
WORDS = {name: name for name in CONDITIONS}


def test_every_line_has_an_example():
    assert set(EXAMPLES) == set(CONDITIONS)


@pytest.mark.parametrize("name", CONDITIONS)
def test_a_line_appears_only_when_it_is_true(name):
    true, false = EXAMPLES[name]
    moment = next(m for m, rules in LINES.items() if name in rules)
    assert say(name, true, WORDS, LIMITS) == name
    assert name in dict(speak(moment, true, WORDS, LIMITS))
    with pytest.raises(ValueError, match="not true now"):
        say(name, false, WORDS, LIMITS)
    if false.sensed is not None:
        assert name not in dict(speak(moment, false, WORDS, LIMITS))


def test_without_notes_he_is_never_sure_however_close_the_guesses_are():
    new = replace(LIFT_NOW, notes=0, guesses=(0.5,) * 5, no_notes=0.5)
    said = dict(speak("meet", new, WORDS, LIMITS)) | dict(speak("predict", new, WORDS, LIMITS))
    assert "average_box" in said and not {"sure", "agree_only", "usual_miss"} & set(said)


def test_notes_do_not_help_while_he_is_still_far_off():
    lost = replace(NUDGE_NOW, no_notes=5.0, sensed=40.0)  # 3 cm closer, still 32 cm off
    assert "notes_helped" not in dict(speak("result", lost, WORDS, LIMITS))


@pytest.mark.parametrize("name, miss, words", [
    ("spot_on", 0.003, "Good good good"), ("as_expected", 0.01, "Good good good"),
    ("as_expected", 0.04, "Good good"), ("as_expected", 0.09, "Good"),
    ("bit_off", 0.12, "Bad"), ("bit_off", 0.18, "Bad bad"), ("all_five_wrong", 0.4, "Bad bad bad")])
def test_repeats_measure_how_close_he_was(name, miss, words):
    result = replace(LIFT_NOW, guesses=guesses(0.5, 0.05), sensed=0.5 + miss)
    texts = WORDS | {name: "{good}{bad}"}
    assert say(name, result, texts, LIMITS) == words


VERDICTS = {"spot_on", "as_expected", "bit_off", "surprised", "agreed_and_wrong", "all_five_wrong"}


@pytest.mark.parametrize("spread", [0.02, 0.05, 0.15])
def test_exactly_one_verdict_after_every_result(spread):
    for sensed in np.linspace(0.0, 1.5, 301):
        result = replace(LIFT_NOW, guesses=guesses(0.5, spread), sensed=float(sensed))
        said = dict(speak("result", result, WORDS, LIMITS))
        assert len(VERDICTS & set(said)) == 1


def test_the_shipped_words_and_limits_fit_together():
    words, limits = load_lines(), load_limits()
    for name, (true, _) in EXAMPLES.items():
        text = words[name].format(**dict.fromkeys(
            "kind notes guess low high no_notes before usual_miss note_kind note_sensed sensed miss good bad"
            .split(), "x"))
        assert "{" not in text
    assert set(limits) == set(KINDS)
    assert all(m["typical_miss"] < m["usual_miss"] < m["surprise"] for m in limits.values())


@pytest.mark.parametrize("name, text, reason", [
    ("felt_effort", "This one is heavy!", "weight"),
    ("felt_nudge", "Slippery box.", "slipperiness"),
    ("result_nudge", "I see it far away.", "camera"),
    ("average_box", "I want to try a lift.", "choose"),
    ("surprised", "Is gravity off?", "gravity"),
    ("agree_only", "I am sure.", "only allowed in sure"),
    ("as_expected", "What a surprise.", "only allowed in"),
    ("felt_nudge", "Percy see box.", "camera"),
    ("average_box", "Percy want try lift.", "choose"),
    ("surprised", "Amaze!", "only allowed in"),
    ("bit_off", "{good}.", "only allowed in"),
    ("bit_off", "Good good good.", "measured"),
    ("as_expected", "{bad}.", "only allowed in"),
    ("spot_on", "Amaze!", "beside it"),
    ("as_expected", "Amaze. {good}.", "only allowed in"),
    ("new_note", "I learned {everything}.", "Possible"),
])
def test_untrue_words_are_refused(tmp_path, name, text, reason):
    path = tmp_path / "lines.txt"
    path.write_text("\n".join(f"[{n}]\n{text if n == name else 'Hm.'}" for n in CONDITIONS))
    with pytest.raises(ValueError, match=reason):
        load_lines(path)


def test_a_missing_line_is_refused(tmp_path):
    path = tmp_path / "lines.txt"
    path.write_text(LINES_FILE.read_text().replace("[new_note]", "# [new_note]"))
    with pytest.raises(ValueError, match="new_note"):
        load_lines(path)


def test_the_box_is_the_first_whose_last_planned_touch_fits():
    lift, nudge = KINDS.index("lift"), KINDS.index("nudge")
    kinds = np.array([[lift, nudge], [nudge, lift], [nudge, lift], [lift, nudge]])
    assert pick_box("lift", kinds) == 1 and STORIES["lift"][1] == "lift"
    assert pick_box("zero_gravity", kinds) == 0


def test_the_numbers_he_talks_about():
    outcome = torch.zeros(32, 10)
    outcome[:, 7] = torch.linspace(0, 0.31, 32)     # 1 cm per step
    outcome[-10:, 1] = -0.5
    assert headline(outcome, "nudge") == pytest.approx(31.0)
    assert headline(outcome, "lift") == pytest.approx(0.5)
    assert late_motion(outcome) == pytest.approx(5.0, abs=1e-3)


def test_the_mind_asks_the_networks_the_same_question_as_the_scoring():
    rng = torch.Generator().manual_seed(0)
    touches = Touches(torch.randint(3, (4, 6), generator=rng), torch.rand(4, 6, generator=rng),
                      torch.randn(4, 6, 32, 10, generator=rng))
    scaler, asked = Scaler.fit(touches), []

    def network(*question):
        asked.append(question)
        return torch.zeros(len(question[0]), 32, 10)

    box = 2
    notes = Touches(*(v[[box]][:, :5] for v in (touches.kind, touches.strength, touches.outcome)))
    Mind([network], scaler).guesses(notes, KINDS[touches.kind[box, 5]], float(touches.strength[box, 5]))
    expected = Questions(touches, scaler).batch(torch.tensor([box * 6 + 5])).question
    for mine, theirs in zip(asked[0], expected):
        torch.testing.assert_close(mine, theirs)
