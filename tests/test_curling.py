"""The curling game: the physics, box sets without leaks, and the points."""
from dataclasses import fields, replace

import numpy as np
import pytest
import yaml

from percy.config import DEFAULT_CONFIG, load_config
from percy.mystery import curling_data as data
from percy.mystery.boxes import STEPS, Box
from percy.mystery.curling import (
    APPROACH, CHANNELS, CHOICES, CLEARANCE, LIFT, PUSH, SIDE, SIDES, SPEEDS, CurlingEnv, Touch,
    planned_path, stop_early,
)
from percy.mystery.curling_scoring import (
    Scale, biggest_doubt, lead, lowest_miss, main_points, miss_table, play, random_choice, verdict,
)

STILL = np.zeros(2)
PLAIN = Box(0.15, 0.3, 0.0)


@pytest.fixture(scope="module")
def env():
    return CurlingEnv(load_config())


def confirmed(cfg, check=6.0, exam=3.0):
    """A config in which the marks are filled in. The numbers mean nothing here."""
    marks = {"check": check, "exam": exam}
    return replace(cfg, curling=replace(cfg.curling, pass_marks=marks))


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    folder = tmp_path_factory.mktemp("curling")
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text())
    raw["curling"].update(seed=99999, repeats=1, touches_per_box=3)  # never a real box
    path = folder / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    for name in ("validation", "practice", "train_3"):
        data.make_set(path, name, 2, folder, count=4)
    return load_config(path), path, folder


# ---- physics -------------------------------------------------------------------------------


def test_the_hand_follows_its_plan(env):
    env.set_box(PLAIN)
    for touch in CHOICES:
        plan = planned_path(touch, env.dt)
        hand = env.touch(touch, STILL)[:, 7:10]
        assert np.abs(hand - plan[1:, :3]).max() < 0.002


def test_a_push_goes_to_the_left_of_percy_and_a_lift_goes_up(env):
    env.set_box(PLAIN)
    moved = [env.touch(t, STILL)[-1, 10:13] for t in (Touch(PUSH, 0, 0.5), Touch(LIFT, 0, 0.5))]
    assert moved[0][1] > 0.045 and abs(moved[0][0]) < 0.005 and abs(moved[0][2]) < 0.001
    assert moved[1][2] == pytest.approx(0.05, abs=0.002) and np.abs(moved[1][:2]).max() < 0.002


@pytest.mark.parametrize("kind", [PUSH, LIFT])
def test_a_failed_touch_never_moves_the_box(env, kind):
    rng = np.random.default_rng(0)
    for stop in (0.0, 0.004, APPROACH - CLEARANCE):
        env.set_box(Box(0.05, 0.15, 0.012))
        shift = rng.choice([-0.002, 0.002], 2)
        record = env.touch(Touch(kind, 0.0, 1.0), shift, stop)
        assert np.abs(record[:, 10:13] - [*shift, 0]).max() < 0.0003
        assert np.abs(record[:, 13:]).max() < 0.004  # a lopsided box leans by itself, 0.2 degrees
        start = planned_path(Touch(kind, 0.0, 1.0), env.dt)[0, :3]
        assert np.linalg.norm(record[-1, 7:10] - start) == pytest.approx(stop, abs=0.0015)


@pytest.mark.parametrize("kind", [PUSH, LIFT])
def test_a_failed_touch_teaches_nothing_about_line_or_egg(env, kind):
    def signal(stop, **changes):  # over the whole recording, in noise sizes
        records = []
        for box in (PLAIN, replace(PLAIN, **changes)):
            env.set_box(box)
            records.append(env.touch(Touch(kind, 0.0, 0.5), STILL, stop))
        return np.linalg.norm((records[1] - records[0]) / data.sensor_noise(env.cfg))

    late = APPROACH - CLEARANCE
    assert signal(late, mass=0.3) < 0.01 and signal(late, friction=0.5) < 0.01
    assert signal(late, offset=0.012) < 1  # it leans a little, less than the noise
    assert signal(None, mass=0.3) > 10     # one that works does teach


def test_stopping_early_keeps_the_plan_until_the_stop():
    plan = planned_path(Touch(LIFT, 0.0, 0.5), 0.05)
    cut = stop_early(plan, 0.005)
    assert cut.shape == plan.shape
    assert np.allclose(cut[:2], plan[:2])  # 3.75 mm in the first step
    assert np.allclose(cut[2:, 2], APPROACH - 0.005) and not cut[:, 3].any()  # never closes
    with pytest.raises(ValueError):
        stop_early(plan, 1.0)


def test_each_job_needs_the_property_it_is_meant_to_need(env):
    def slide(box, speed=0.6):
        env.set_box(box)
        return env.final_push(speed, 0.0, STILL)[0]

    def turn(offset, side):
        env.set_box(replace(PLAIN, offset=offset))
        return np.degrees(env.final_push(0.6, side, STILL)[1])

    def least(box):
        env.set_box(box)
        return env.least_force(box, STILL)

    assert slide(replace(PLAIN, friction=0.15)) > 1.5 * slide(replace(PLAIN, friction=0.45))
    assert slide(PLAIN, 0.8) > 1.3 * slide(PLAIN, 0.4)
    # Pushing where the weight is keeps the box straight, pushing beside it turns it.
    assert abs(turn(0.012, 0.012)) < 5 and abs(turn(-0.012, -0.012)) < 5
    assert abs(turn(0.012, -0.012)) > 20 and abs(turn(-0.012, 0.012)) > 20
    assert least(replace(PLAIN, mass=0.3)) == pytest.approx(2 * least(PLAIN), rel=0.05)
    assert least(replace(PLAIN, friction=0.5)) == pytest.approx(least(PLAIN), rel=0.05)


def test_least_force_holds_and_a_little_less_does_not(env):
    box = Box(0.2, 0.3, 0.006)
    env.set_box(box)
    force = env.least_force(box, STILL)
    assert env.holds(force, STILL) and not env.holds(0.96 * force, STILL)


def test_a_weak_grip_leaves_no_trace(env):
    env.set_box(PLAIN)
    before = env.touch(CHOICES[-1], STILL)
    env.holds(0.5, STILL)
    assert np.array_equal(env.touch(CHOICES[-1], STILL), before)


def test_finer_physics_gives_nearly_the_same_ending():
    cfg = load_config()
    ends = []
    for step in (0.0005, 0.00025):
        env = CurlingEnv(replace(cfg, mystery=replace(cfg.mystery, physics_step=step)))
        env.set_box(PLAIN)
        ends.append([env.final_push(0.5, 0.0, STILL)[0], env.touch(CHOICES[2], STILL)[-1, 11]])
    assert np.abs(np.subtract(*ends)).max() < 0.008


# ---- the box sets --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["validation", "practice"])
def test_the_same_box_comes_out_whatever_else_is_made(small, tmp_path, name):
    _, path, folder = small
    data.make_set(path, name, 1, tmp_path, count=2)
    for part in ("", "truth"):
        with (np.load(folder / part / f"{name}.npz") as a,
              np.load(tmp_path / part / f"{name}.npz") as b):
            for key in set(a.files) - {"settings"}:
                assert np.array_equal(a[key][:2], b[key], equal_nan=True), key


def test_no_two_sets_share_a_box():
    cfg = load_config()
    assert len(set(data.SETS.values())) == len(data.SETS)
    masses = [data.make_plan(cfg, name, i)[0].box.mass for name in data.SETS for i in range(50)]
    assert len(set(masses)) == len(masses)


def test_jobs_and_failures_are_balanced_and_say_nothing_about_the_box():
    cfg = load_config()
    plans = [data.make_plan(cfg, "validation", i)[0] for i in range(2000)]
    main = np.array([p.main for p in plans])
    failed = np.array([p.stops[0] is not None for p in plans])
    for m in (0, 1):
        for f in (False, True):
            assert ((main == m) & (failed == f)).sum() == 500
    assert all(p.touches[0].kind == (PUSH, LIFT)[p.main] for p in plans)
    assert all(s is None for p in plans for s in p.stops[1:])
    known = np.array([[p.main, p.line, p.touches[0].side, p.touches[0].strength] for p in plans])
    hidden = np.array([[p.box.mass, p.box.friction, p.box.offset] for p in plans])
    order = np.arange(2000) % 4
    links = np.corrcoef(np.column_stack([known, order, hidden, failed]).T)
    assert np.abs(links[:5, 5:]).max() < 0.08


def test_the_control_set_starts_with_the_other_job():
    cfg = load_config()
    plans = [data.make_plan(cfg, "control", i)[0] for i in range(20)]
    assert all(p.touches[0].kind == (LIFT, PUSH)[p.main] for p in plans)


def test_players_cannot_see_a_failure_except_by_feeling_it(small):
    cfg, _, folder = small
    with np.load(folder / "validation.npz") as f:
        assert set(f.files) == {"main", "line", "kind", "side", "strength", "path", "felt", "settings"}
    s, truth = (load(cfg, "validation", folder) for load in (data.load_situations, data.load_truth))
    assert truth["failed"].sum() == 2
    for i in range(len(s)):  # the plan never shows the stop
        plan = planned_path(Touch(int(s.kind[i]), s.side[i], s.strength[i]), 0.05)
        assert np.allclose(s.path[i], plan, atol=1e-6)
    list_view = s.without_feeling()
    assert list_view.felt is None
    with pytest.raises(PermissionError):
        list_view.feel(np.zeros(4, int))
    assert {f.name for f in fields(list_view)} == {
        "main", "line", "kind", "side", "strength", "path", "felt", "_second"}


def test_feeling_opens_only_the_chosen_touch(small):
    cfg, _, folder = small
    s = data.load_situations(cfg, "validation", folder)
    felt = s.feel(np.array([0, 7, 0, 7]))
    assert felt.shape == (4, STEPS, CHANNELS)
    assert felt[1, -1, 12] > 0.05 and abs(felt[0, -1, 12]) < 0.02  # firm lift, gentle push


def test_every_practice_box_gets_all_four_first_touches(small):
    cfg, _, folder = small
    cases = {case: data.load_practice(cfg, *case, folder) for case in data.FIRSTS}
    truth = data.load_truth(cfg, "practice", folder)
    assert truth["failed"].tolist() == [[False, True, False, True]] * 4
    second = np.arange(4)
    for (main, failed), s in cases.items():
        assert (s.main == main).all() and (s.kind == (PUSH, LIFT)[main]).all()
        # Only the feeling tells a failed touch from one that worked.
        worked = cases[main, False]
        for known in ("line", "side", "strength", "path"):
            assert np.array_equal(getattr(s, known), getattr(worked, known))
        moved = np.abs(s.felt[:, -8:, 10:13].mean(axis=1)).max(axis=1)
        assert (moved < 0.01).all() if failed else (moved > 0.02).all()
        assert np.array_equal(s.feel(second), cases[0, False].feel(second))
    with pytest.raises(ValueError):
        data.load_situations(cfg, "practice", folder)


def test_training_shows_no_property_and_no_failure_flag(small):
    cfg, _, folder = small
    d = data.load_training(cfg, 3, folder)
    assert set(d) == {"line", "kind", "side", "strength", "path", "felt",
                      "slide", "turn", "least_force"}
    assert d["felt"].shape == (4, 3, STEPS, CHANNELS)
    assert d["slide"].shape == (4, 1, len(SPEEDS)) and d["turn"].shape == (4, 1, len(SIDES))
    with pytest.raises(ValueError):
        data.load_situations(cfg, "train_3", folder)


def test_checks_and_exams_stay_closed_until_the_marks_are_confirmed(small, tmp_path):
    cfg, path, _ = small
    assert set(load_config().curling.pass_marks.values()) == {None}  # Adelynn fills these in
    for name in data.LOCKED:
        for attempt in (lambda: data.make_set(path, name, 1, tmp_path, count=1),
                        lambda: data.load_situations(cfg, name, tmp_path),
                        lambda: data.load_truth(cfg, name, tmp_path)):
            with pytest.raises(PermissionError):
                attempt()
    with pytest.raises(PermissionError):
        verdict({"list": (9, 8, 10)}, cfg, "exam")
    data.check_unlocked(confirmed(cfg), "main_exam")


def test_data_is_never_overwritten_or_mixed(small):
    cfg, path, folder = small
    with pytest.raises(FileExistsError):
        data.make_set(path, "validation", 1, folder, count=1)
    other = replace(cfg, curling=replace(cfg.curling, torque_noise=0.2))
    with pytest.raises(ValueError):
        data.load_situations(other, "validation", folder)
    data.load_situations(confirmed(cfg), "validation", folder)  # the marks change no data


# ---- points --------------------------------------------------------------------------------


def test_misses():
    truth = dict(slide=np.array([[[0.04, 0.07], [0.08, 0.07]]]),
                 turn=np.array([[[-0.2, 0.1], [0.4, 0.1]]]), least_force=np.array([[1.0, 5.0]]))
    line = np.array([0.06])
    assert np.allclose(miss_table(truth, "line", line, 2.6), [[0.02, 0.01]])  # not |mean - line|
    assert np.allclose(miss_table(truth, "straight", line, 2.6), [[0.3, 0.1]])
    egg = miss_table(truth, "egg", line, 2.6, per_repeat=True)[0]
    assert egg[0, 0] == 2.6 and egg[0].min() < 0.051 and (egg[1] == 2.6).all()


def test_the_best_action_without_a_touch_is_100_points(small):
    cfg, _, folder = small
    truth = data.load_truth(cfg, "practice", folder)
    scale = Scale.fit(truth, cfg.curling.line, cfg.curling.dropped)
    for job in ("straight", "egg"):
        miss = miss_table(truth, job, np.zeros(4), cfg.curling.dropped)
        assert scale.points(miss, job).mean(axis=0).min() == pytest.approx(100)
    # For the line it is 100 on average over the places where the line can be.
    best = [scale.points(miss_table(truth, "line", np.full(4, x), 0), "line").mean(axis=0).min()
            for x in np.linspace(*cfg.curling.line, 21)]
    assert np.mean(best) == pytest.approx(100)


def perfect_touches():
    """The arithmetic in docs/curling.md: a touch that works removes the whole miss of its job."""
    main, failed = np.repeat([0, 1], 2), np.tile([True, False], 2)
    now = np.full((4, 2), 100.0)
    now[~failed, main[~failed]] = 0
    after = np.repeat(now[:, None], len(CHOICES), axis=1)
    for t, touch in enumerate(CHOICES):
        after[:, t, 0 if touch.kind == PUSH else 1] = 0
    return main, now, after


def test_opponents_lose_what_the_plan_says():
    main, now, after = perfect_touches()
    points = np.stack([main_points(after[:, t], main, 0.75) for t in range(len(CHOICES))], axis=1)
    percy = play(lowest_miss(after, main, 0.75), points)
    assert np.allclose(percy, [25, 0, 25, 0])
    repeat = np.array([[t.kind == (PUSH, LIFT)[m] for t in CHOICES] for m in main], float)
    the_list = play(repeat / repeat.sum(axis=1, keepdims=True), points)
    doubt, jobs = biggest_doubt(now, after, tie=5.0)
    assert (the_list - percy).mean() == pytest.approx(12.5)
    assert (play(doubt, points) - percy).mean() == pytest.approx(12.5)
    assert (play(random_choice(4), points) - percy).mean() == pytest.approx(18.75)
    assert np.allclose(jobs, [[0.5, 0.5], [0, 1], [0.5, 0.5], [1, 0]])


def test_biggest_doubt_ignores_the_weights_and_treats_close_doubts_as_equal():
    after = np.zeros((3, len(CHOICES), 2)) + 50
    after[:, 1, 0], after[:, 6, 1], after[:, 7, 1] = 10, 20, 20
    choice, jobs = biggest_doubt(np.array([[90, 86], [90, 85], [60, 95]]), after, tie=5.0)
    assert np.allclose(jobs, [[0.5, 0.5], [1, 0], [0, 1]])
    assert np.allclose(choice[0, [1, 6, 7]], [0.5, 0.25, 0.25])
    assert choice[1, 1] == 1 and np.allclose(choice[2, [6, 7]], 0.5)


def test_random_picks_each_kind_half_the_time():
    share = random_choice(1)[0]
    assert share[[t.kind == PUSH for t in CHOICES]].sum() == pytest.approx(0.5)
    assert share.sum() == pytest.approx(1)


def test_a_lead_counts_percys_and_not_only_boxes():
    rng = np.random.default_rng(0)
    each = rng.normal(3, 4, (10, 1))
    boxes = rng.normal(0, 1, (10, 2000))
    value, low, high = lead(each + boxes, np.zeros((10, 2000)))
    assert value == pytest.approx(each.mean(), abs=0.1)
    assert high - low > 3  # over boxes alone it would be about 0.03


def test_every_opponent_has_to_be_beaten():
    cfg = confirmed(load_config())
    good, small_gain, shaky = (4.0, 1.0, 7.0), (2.9, 1.0, 5.0), (4.0, -0.1, 8.0)
    assert verdict({"list": good, "random": good}, cfg, "exam")
    assert not verdict({"list": good, "random": small_gain}, cfg, "exam")
    assert not verdict({"list": good, "random": shaky}, cfg, "exam")
    assert not verdict({"list": good}, cfg, "check")
