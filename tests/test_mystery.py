"""Mystery boxes: the physics, the data, and scoring that cannot be fooled."""
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from percy.config import DEFAULT_CONFIG, load_config
from percy.demos import recording_settings
from percy.env import PickPlaceEnv
from percy.mystery import data
from percy.mystery.baseline import AverageOutcome
from percy.mystery.boxes import CHANNELS, KINDS, STEPS, Box, MysteryEnv, Touch, hand_motion
from percy.mystery.data import Questions, Scaler, Touches, draw_box, load_touches, make_set
from percy.mystery.scoring import (
    Answers, Evidence, answer, compare_evidence, matched_correlation, report, with_interval,
)

NUDGE, LIFT, SHAKE = range(3)
STILL = np.zeros(2)


@pytest.fixture(scope="module")
def env():
    return MysteryEnv(load_config())


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """A config with few boxes, and the data made from it."""
    folder = tmp_path_factory.mktemp("mystery")
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["mystery"]["boxes"] = {name: 6 for name in data.SETS}
    raw["mystery"]["touches_per_box"] = 3
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    for name in data.SETS:
        make_set(path, name, 3, folder / "data")
    data.save_settings(load_config(path), folder / "data")
    return path, folder / "data"


def touched(env, box, kind, strength=0.5):
    env.set_box(box)
    return env.touch(Touch(kind, strength), STILL)


# ---- physics -------------------------------------------------------------------------------


def test_each_property_changes_what_percy_feels(env):
    plain = Box(0.15, 0.5, 0.0)
    noise = data.sensor_noise(env.cfg)

    def signal(kind, **changes):  # over the whole recording, in noise sizes
        difference = touched(env, replace(plain, **changes), kind) - touched(env, plain, kind)
        return np.linalg.norm(difference / noise)

    assert signal(LIFT, mass=0.30) > 10
    assert signal(NUDGE, friction=0.9) > 10
    assert 1 < signal(LIFT, offset=0.012) < 3  # weak: one lift only hints at it
    # The table's grip on the box is felt until it leaves the table. A held box hides it.
    late = np.s_[12:]
    held = [touched(env, replace(plain, friction=f), LIFT)[late] / noise for f in (0.15, 0.9)]
    assert np.abs(held[0] - held[1]).max() < 1


def test_a_slippery_box_slides_further(env):
    slid = [touched(env, Box(0.15, f, 0.0), NUDGE, 1.0)[-1, 7] for f in (0.15, 0.4, 0.9)]
    assert slid[0] > slid[1] > slid[2] > 0.05


@pytest.mark.parametrize("kind", [LIFT, SHAKE])
@pytest.mark.parametrize("offset", [-0.012, 0.012])
def test_the_heaviest_box_does_not_slip_out_of_the_fingers(env, kind, offset):
    """It did with a coarser physics step."""
    touch = Touch(kind, 1.0)
    env.set_box(Box(0.70, 0.5, offset))
    wanted = hand_motion(touch, env.dt)[:, 2].sum()
    assert env.touch(touch, STILL)[-1, 9] == pytest.approx(wanted, abs=0.004)


def test_a_touch_does_not_depend_on_what_came_before(env):
    first = touched(env, Box(0.2, 0.3, 0.01), SHAKE)
    touched(env, Box(0.7, 0.9, -0.01), NUDGE, 1.0)
    np.testing.assert_array_equal(touched(env, Box(0.2, 0.3, 0.01), SHAKE), first)


def test_without_gravity_a_nudged_box_leaves():
    box = Box(0.15, 0.5, 0.0)
    env = MysteryEnv(load_config(), gravity=0.0)
    assert touched(env, box, NUDGE)[-1, 7] > 0.25


def test_version_1_is_untouched():
    cfg = load_config()
    MysteryEnv(cfg)
    assert cfg.sim.timestep == 0.002
    assert "mystery" not in recording_settings(cfg)
    model = PickPlaceEnv(cfg).model
    assert model.opt.timestep == 0.002 and model.geom("table").friction[0] == 1.0
    assert model.body("cube").mass[0] == pytest.approx(cfg.scene.cube_mass)


# ---- data ----------------------------------------------------------------------------------


def test_same_seed_same_data_however_the_work_is_divided(small, tmp_path):
    path, made = small
    make_set(path, "heavy", 1, tmp_path)
    for part in ("heavy.npz", "truth/heavy.npz"):
        with np.load(made / part) as a, np.load(tmp_path / part) as b:
            assert a.files == b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])


def test_percys_files_hold_only_what_it_could_feel_and_see(small):
    path, made = small
    noise = data.sensor_noise(load_config(path))
    for name in data.SETS:
        with np.load(made / f"{name}.npz") as seen, np.load(made / "truth" / f"{name}.npz") as truth:
            assert set(seen.files) == {"kind", "strength", "outcome"}
            assert seen["outcome"].shape == (6, 3, STEPS, CHANNELS)
            # and what it feels is noisy, by the amount the config says
            np.testing.assert_allclose((seen["outcome"] - truth["clean"]).std(axis=(0, 1, 2)),
                                       noise, rtol=0.15)


def test_loading_never_opens_the_truth(small, tmp_path):
    _, made = small
    (tmp_path / "test.npz").write_bytes((made / "test.npz").read_bytes())  # no truth folder
    touches = load_touches("test", tmp_path)
    assert len(touches) == 6 and set(vars(touches)) == {"kind", "strength", "outcome"}


def test_the_choice_of_touches_says_nothing_about_the_box():
    cfg = load_config()
    boxes = [draw_box(cfg, "train", i)[:2] for i in range(1500)]
    hidden = np.array([[b.mass, b.friction, b.offset] for b, _ in boxes])
    plan = np.array([[*(t.kind == LIFT for t in ts), *(t.strength for t in ts)] for _, ts in boxes])
    links = np.corrcoef(hidden.T, plan.T)[:3, 3:]
    assert np.abs(links).max() < 0.12  # chance alone gives about 0.026 each


def test_sets_share_no_box_and_heavy_is_heavier():
    cfg = load_config()
    boxes = {name: [draw_box(cfg, name, i)[0] for i in range(cfg.mystery.boxes[name])]
             for name in data.SETS}
    everything = [b for group in boxes.values() for b in group]
    assert len(set(everything)) == len(everything) == sum(cfg.mystery.boxes.values())
    heaviest = max(b.mass for name in data.SETS if name != "heavy" for b in boxes[name])
    assert min(b.mass for b in boxes["heavy"]) > heaviest


def test_data_from_other_settings_is_refused(small, tmp_path):
    path, made = small
    cfg = load_config(path)
    data.check_settings(cfg, made)
    cfg.mystery.torque_noise = 0.5
    with pytest.raises(ValueError, match="other settings"):
        data.check_settings(cfg, made)
    with pytest.raises(ValueError, match="no data"):
        data.check_settings(cfg, tmp_path)


# ---- questions -----------------------------------------------------------------------------


def fake_touches(boxes=40, per_box=4, seed=0):
    """Outcome of touch k of box b is the constant 100 b + k."""
    g = torch.Generator().manual_seed(seed)
    number = 100.0 * torch.arange(boxes)[:, None] + torch.arange(per_box)
    return Touches(torch.randint(3, (boxes, per_box), generator=g),
                   torch.rand(boxes, per_box, generator=g),
                   number[..., None, None].expand(-1, -1, STEPS, CHANNELS).clone())


def test_a_question_holds_the_touches_before_it_and_not_the_answer():
    questions = Questions(fake_touches(), Scaler(torch.zeros(CHANNELS), torch.ones(CHANNELS)))
    batch = questions.batch(torch.tensor([4 * 7 + 2, 4 * 9]))  # box 7 touch 2, box 9 touch 0
    assert batch.earlier_mask.tolist() == [[True, True, False], [False] * 3]
    assert batch.earlier_outcome[0, :, 0, 0].tolist() == [700, 701, 0]
    assert not batch.earlier_outcome[1].any() and not batch.earlier_touch[1].any()
    assert batch.next_outcome[:, 0, 0].tolist() == [702, 900]
    assert len(batch.question) == 4 and not any(q is batch.next_outcome for q in batch.question)
    assert not (batch.earlier_outcome == batch.next_outcome[:, None]).flatten(2).any()


def test_batches_visit_every_question_once():
    questions = Questions(fake_touches(), Scaler(torch.zeros(CHANNELS), torch.ones(CHANNELS)))
    seen = torch.cat([b.next_outcome[:, 0, 0]
                      for b in questions.batches(32, torch.Generator().manual_seed(1))])
    assert len(seen) == len(questions) == 160 and len(seen.unique()) == 160
    assert not torch.equal(seen, seen.sort().values)


# ---- scoring -------------------------------------------------------------------------------


def made_up_answers(link, boxes=300, seed=0):
    """Error and disagreement both grow with strength, kind and missing evidence. Whether they
    also share something about the box depends on link."""
    rng, per_box = np.random.default_rng(seed), 6
    n = boxes * per_box
    kind, strength, earlier = rng.integers(3, size=n), rng.uniform(size=n), np.arange(n) % per_box
    # with a jump, like a box that tips over once it is pushed hard enough
    obvious = 3 * kind + 4 * strength**2 + 5 / (1 + earlier) + 3 * np.tanh(8 * (strength - 0.6))
    shared, own = rng.normal(size=n), rng.normal(size=n)
    return Answers(10 + obvious + shared, 10 + obvious + link * shared + (1 - abs(link)) * own,
                   kind, strength, earlier, np.arange(n) // per_box)


def test_obvious_reasons_alone_do_not_pass():
    a = made_up_answers(link=0)
    assert np.corrcoef(a.error, a.disagreement)[0, 1] > 0.8  # looks great at first sight
    value, low, high = with_interval(a, lambda rows: matched_correlation(a, rows), draws=200)
    assert abs(value) < 0.1 and low < 0 < high


def test_real_warnings_pass_and_wrong_ones_are_negative():
    assert matched_correlation(made_up_answers(1)) > 0.95
    assert matched_correlation(made_up_answers(-1)) < -0.9
    constant = made_up_answers(1)
    constant.disagreement[:] = 1.0
    assert matched_correlation(constant) == 0


def evidence(gain, boxes=300):
    """Seeing the earlier touches lowers the error by gain on average, not for every box."""
    rng = np.random.default_rng(0)
    hidden = rng.uniform(4, 6, boxes)
    return Evidence(hidden - gain + rng.normal(0, 0.5, boxes) * (gain != 0), hidden, hidden)


def test_verdict_needs_skill_learning_and_warnings():
    good, blind = made_up_answers(1), made_up_answers(0)

    def verdict(a, gain, ahead=5):
        ahead_of = replace(a, error=a.error + ahead)
        return report(dict(test=a, heavy=a), dict(test=ahead_of, heavy=ahead_of), evidence(gain))

    assert "Step 1: PASS" in verdict(good, gain=1)
    assert "not passed" in verdict(good, gain=1, ahead=-5)  # worse than the baseline
    assert "not passed" in verdict(blind, gain=1)           # disagreement warns of nothing
    for gain in (0, -1):                                    # touches do not help, or do harm
        text = verdict(good, gain)
        assert "not passed" in text and "NO   earlier touches" in text and text.count("NO ") == 1


def test_evidence_is_compared_on_the_same_questions(small):
    path, made = small
    cfg = load_config(path)
    scaler = Scaler.fit(load_touches("train", made))
    questions = Questions(load_touches("test", made), scaler)
    with np.load(made / "truth" / "test.npz") as f:
        clean = scaler.scale(torch.from_numpy(f["clean"]))
    asked = []

    def knows_the_box(earlier_touch, earlier_outcome, earlier_mask, next_touch):
        """Recognises a box by its earlier touches. Without any, it guesses the average."""
        asked.append((earlier_touch, earlier_outcome, earlier_mask, next_touch))
        if not earlier_mask.any():
            assert not earlier_touch.any() and not earlier_outcome.any()
            return torch.zeros_like(clean[:, -1])
        same = (earlier_outcome[:, None] == questions.outcome[None, :, :-1]).flatten(2).all(2)
        assert (same.sum(1) == 1).all()
        return clean[same.int().argmax(1), -1]

    e = compare_evidence([knows_the_box] * 2, "test", scaler, cfg, made)
    assert e.shown.shape == (6,) and e.shown.max() < 1e-4
    assert e.hidden.min() > 0.1 and e.swapped.min() > 0.1
    for question in asked:  # the touch to predict never changes
        assert torch.equal(question[3], questions.touch[:, -1])


def test_a_network_that_ignores_earlier_touches_fails(small):
    """Even one that beats the baseline and whose disagreement warns of errors."""
    path, made = small
    cfg = load_config(path)
    train = load_touches("train", made)
    scaler = Scaler.fit(train)
    ignorant = [AverageOutcome(Questions(train, scaler), seed) for seed in range(2)]
    e = compare_evidence(ignorant, "test", scaler, cfg, made)
    np.testing.assert_array_equal(e.shown, e.hidden)
    np.testing.assert_array_equal(e.shown, e.swapped)
    good = made_up_answers(1)
    worse = replace(good, error=good.error + 5)
    text = report(dict(test=good, heavy=good), dict(test=worse, heavy=worse), e)
    assert "NO   earlier touches" in text and "not passed" in text


def test_the_pipeline_runs_with_the_baseline_and_checks_shapes(small):
    path, made = small
    cfg = load_config(path)
    train = load_touches("train", made)
    scaler = Scaler.fit(train)
    trivial = [AverageOutcome(Questions(train, scaler), seed) for seed in range(2)]
    a = answer(trivial, "heavy", scaler, cfg, made)
    assert a.error.shape == (18,) and np.isfinite(a.error).all() and (a.disagreement > 0).all()

    with np.load(made / "truth" / "heavy.npz") as f:  # someone who knows the answers has no error
        clean = scaler.scale(torch.from_numpy(f["clean"])).flatten(0, 1)
    perfect = answer([lambda *question: clean] * 2, "heavy", scaler, cfg, made)
    assert perfect.error.max() < 1e-4 and perfect.disagreement.max() < 1e-4
    with pytest.raises(ValueError, match="shape"):
        answer([lambda *question: clean[:, :5]] * 2, "heavy", scaler, cfg, made)
    with pytest.raises(ValueError, match="NaN"):
        answer([lambda *question: clean * float("nan")] * 2, "heavy", scaler, cfg, made)

