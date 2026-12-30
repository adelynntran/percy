"""The box sets of the curling game.

Every set is two files. NAME.npz holds what a player may know: the jobs, the plans and the noisy
recordings. truth/NAME.npz holds the boxes, which touches failed, and how every possible final
action ends. Only the scoring may open the second one.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from percy.config import ROOT, Config, load_config
from percy.mystery.boxes import Box
from percy.mystery.curling import (
    APPROACH, CHOICES, CLEARANCE, LIFT, PUSH, SIDE, SIDES, SPEEDS, STRAIGHT_SPEED, CurlingEnv,
    Touch, planned_path,
)

DATA = ROOT / "data" / "curling"
PERCYS = 10

# The number of a set feeds its seeds, so no two sets share a box. Never reuse or change a number.
# Step 1 used other seeds as well. 900 is only for measuring how to set the pass marks.
SETS = {"practice": 900, "validation": 10, "table": 11,
        "check_a": 20, "check_b": 21, "warmup_exam": 30, "main_exam": 31, "control": 32,
        **{f"train_{i}": 100 + i for i in range(PERCYS)}}
# In the practice set every box gets all four first touches: (job it belongs to, failed).
FIRSTS = ((0, False), (0, True), (1, False), (1, True))
LOCKED = ("check_a", "check_b", "warmup_exam", "main_exam", "control")


def check_unlocked(cfg: Config, name: str) -> None:
    if name in LOCKED and None in cfg.curling.pass_marks.values():
        raise PermissionError(f"{name} stays closed until Adelynn has confirmed the pass marks "
                              "(curling.pass_marks in the config)")


def set_size(cfg: Config, name: str) -> int:
    return cfg.curling.boxes["train" if name.startswith("train_") else name]


@dataclass(frozen=True)
class Plan:
    """Everything about one box that is decided by chance, except the sensor noise."""
    box: Box
    main: int                 # the job that counts more: 0 line, 1 egg
    line: float               # m, where the line is
    touches: list[Touch]      # the first touch, then either all CHOICES or random touches. In the
                              # practice set all four FIRSTS, then all CHOICES.
    stops: list[float | None]  # m after which the hand stops, None for a touch that works
    touch_shifts: np.ndarray  # (touches, 2) m
    final_shifts: np.ndarray  # (repeats, 2) m, the same for every action, so luck is shared


def make_plan(cfg: Config, name: str, index: int) -> tuple[Plan, np.random.Generator]:
    """The plan for a box, and the source of its sensor noise. Both depend only on the seed, the
    set and the index."""
    c, code = cfg.curling, SETS[name]
    hidden, chance, noise = (np.random.default_rng([c.seed, code, index, stream])
                             for stream in range(3))
    # Every four boxes hold each case once (which job is main, failed or not), in random order.
    order = np.random.default_rng([c.seed, code, index // 4, 3]).permutation(4)
    main, failed = divmod(int(order[index % 4]), 2)
    box = Box(mass=float(np.exp(hidden.uniform(*np.log(c.mass)))),
              friction=float(hidden.uniform(*c.friction)), offset=float(hidden.uniform(*c.offset)))

    def random_touch(kind: int) -> Touch:
        side = float(chance.uniform(-SIDE, SIDE)) if kind == PUSH else 0.0
        return Touch(kind, side, float(chance.uniform()))

    # The first touch belongs to the main job. Only in the control set to the other one.
    first = (PUSH, LIFT)[main if name != "control" else 1 - main]
    stop = float(chance.uniform(0, APPROACH - CLEARANCE))
    line = float(chance.uniform(*c.line))
    touches, stops = [random_touch(first)], [stop if failed else None]
    if name == "practice":  # a failed touch has the same plan as the one that works
        planned = [random_touch(PUSH), random_touch(LIFT)]
        touches = [planned[job] for job, _ in FIRSTS]
        stops = [stop if fails else None for _, fails in FIRSTS]
    if name.startswith("train_"):
        touches += [random_touch(int(chance.integers(2))) for _ in range(c.touches_per_box - 1)]
    else:
        touches += CHOICES
    stops += [None] * (len(touches) - len(stops))

    def shifts(count: int) -> np.ndarray:
        return chance.uniform(-c.placement, c.placement, (count, 2))

    return Plan(box, main, line, touches, stops, shifts(len(touches)), shifts(c.repeats)), noise


def sensor_noise(cfg: Config) -> np.ndarray:
    """Standard deviation for each channel, (CHANNELS,)."""
    c = cfg.curling
    return np.array([c.torque_noise] * 7 + [c.hand_noise] * 3 + [c.position_noise] * 3
                    + [c.rotation_noise] * 3)


def final_outcomes(env: CurlingEnv, plan: Plan) -> dict[str, np.ndarray]:
    """How every possible final action would end, for each of the repeats."""
    shifts = plan.final_shifts
    return dict(
        slide=np.array([[env.final_push(v, 0.0, s)[0] for v in SPEEDS] for s in shifts]),
        turn=np.array([[env.final_push(STRAIGHT_SPEED, x, s)[1] for x in SIDES] for s in shifts]),
        least_force=np.array([env.least_force(plan.box, s) for s in shifts]),
    )


@lru_cache(maxsize=1)
def _worker_env(config_path: str) -> CurlingEnv:
    return CurlingEnv(load_config(config_path))


def _run_box(job) -> tuple[dict, dict]:
    config_path, name, index = job
    env = _worker_env(config_path)
    plan, noise = make_plan(env.cfg, name, index)
    env.set_box(plan.box)
    clean = np.stack([env.touch(t, s, stop)
                      for t, s, stop in zip(plan.touches, plan.touch_shifts, plan.stops)])
    felt = clean + sensor_noise(env.cfg) * noise.standard_normal(clean.shape)
    player = dict(main=plan.main, line=plan.line,
                  kind=np.array([t.kind for t in plan.touches]),
                  side=np.array([t.side for t in plan.touches]),
                  strength=np.array([t.strength for t in plan.touches]),
                  path=np.stack([planned_path(t, env.dt) for t in plan.touches]).astype(np.float32),
                  felt=felt.astype(np.float32))
    if name == "practice":
        del player["main"]  # both weightings are tried on every box, see load_practice
    stops = plan.stops[:len(FIRSTS) if name == "practice" else 1]
    truth = dict(**asdict(plan.box), failed=np.array([s is not None for s in stops]),
                 stop=np.array([np.nan if s is None else s for s in stops]),
                 **final_outcomes(env, plan))
    return player, truth


def settings(cfg: Config) -> dict:
    """What the data depends on. The pass marks and the number of boxes change no box."""
    curling = {k: v for k, v in asdict(cfg.curling).items() if k not in ("pass_marks", "boxes")}
    return {"curling": curling, "physics_step": cfg.mystery.physics_step,
            "scene": asdict(cfg.scene), "controller": asdict(cfg.controller),
            "control_hz": cfg.sim.control_hz}


def make_set(config_path: Path, name: str, workers: int = 4, directory: Path = DATA,
             count: int | None = None,
             report: Callable[[int, int], None] = lambda done, total: None) -> None:
    """Make a set, or only its first `count` boxes. Box i is the same either way."""
    cfg = load_config(config_path)
    check_unlocked(cfg, name)
    count = count or set_size(cfg, name)
    path = directory / f"{name}.npz"
    if path.exists():
        raise FileExistsError(f"{path} exists. Move it away first.")
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for row in pool.imap(_run_box, [(str(config_path), name, i) for i in range(count)]):
            rows.append(row)
            report(len(rows), count)
    (directory / "truth").mkdir(parents=True, exist_ok=True)
    for target, part in ((directory / "truth" / f"{name}.npz", 1), (path, 0)):
        np.savez_compressed(target, settings=json.dumps(settings(cfg), sort_keys=True),
                            **{k: np.stack([r[part][k] for r in rows]) for k in rows[0][part]})


def _load(cfg: Config, name: str, path: Path) -> dict[str, np.ndarray]:
    check_unlocked(cfg, name)
    with np.load(path) as f:
        if str(f["settings"]) != json.dumps(settings(cfg), sort_keys=True):
            raise ValueError(f"{path} was made with other settings. Make it again.")
        return {k: f[k] for k in f.files if k != "settings"}


@dataclass
class Situations:
    """N boxes as a player meets them. The recordings of the possible second touches stay closed
    until one is chosen."""
    main: np.ndarray        # (N,), 0 if the line counts most, 1 if the egg does
    line: np.ndarray        # (N,), m
    kind: np.ndarray        # (N,), of the first touch
    side: np.ndarray        # (N,)
    strength: np.ndarray    # (N,)
    path: np.ndarray        # (N, STEPS + 1, 4), the planned first touch
    felt: np.ndarray | None  # (N, STEPS, CHANNELS), the recording of the first touch
    _second: np.ndarray | None

    def __len__(self) -> int:
        return len(self.main)

    def without_feeling(self) -> "Situations":
        """What the list may know: everything except what the first touch showed."""
        return Situations(self.main, self.line, self.kind, self.side, self.strength, self.path,
                          None, None)

    def feel(self, choice: np.ndarray) -> np.ndarray:
        """The recordings (N, STEPS, CHANNELS) of the second touches, given as indices into
        CHOICES, (N,)."""
        if self._second is None:
            raise PermissionError("this player does not feel")
        return self._second[np.arange(len(self)), choice]


def load_situations(cfg: Config, name: str, directory: Path = DATA) -> Situations:
    if name.startswith("train_") or name == "practice":
        raise ValueError("use load_training or load_practice for this set")
    d = _load(cfg, name, directory / f"{name}.npz")
    return Situations(d["main"], d["line"], d["kind"][:, 0], d["side"][:, 0], d["strength"][:, 0],
                      d["path"][:, 0], d["felt"][:, 0], d["felt"][:, 1:])


def load_practice(cfg: Config, main: int, failed: bool, directory: Path = DATA) -> Situations:
    """All practice boxes in one of the four cases: which job is main (0 line, 1 egg), and whether
    the first touch failed. The boxes, the second touches and their recordings are the same in all
    four, so the cases can be compared box by box. The caller knows the case. A player does not."""
    d = _load(cfg, "practice", directory / "practice.npz")
    i, n = FIRSTS.index((main, failed)), len(FIRSTS)
    return Situations(np.full(len(d["line"]), main), d["line"], d["kind"][:, i], d["side"][:, i],
                      d["strength"][:, i], d["path"][:, i], d["felt"][:, i], d["felt"][:, n:])


def load_training(cfg: Config, percy: int, directory: Path = DATA) -> dict[str, np.ndarray]:
    """One Percy's own training boxes: line (N,), path (N, K, STEPS + 1, 4), felt
    (N, K, STEPS, CHANNELS) for K random touches, of which the first may have failed. Then what he
    sees when he tries final actions: slide (N, repeats, 25) in m, turn (N, repeats, 13) in rad and
    least_force (N, repeats) in N. No box property and no failure flag."""
    name = f"train_{percy}"
    d = _load(cfg, name, directory / f"{name}.npz")
    t = _load(cfg, name, directory / "truth" / f"{name}.npz")
    return {**{k: d[k] for k in ("line", "kind", "side", "strength", "path", "felt")},
            **{k: t[k] for k in ("slide", "turn", "least_force")}}


def load_truth(cfg: Config, name: str, directory: Path = DATA) -> dict[str, np.ndarray]:
    """Only for scoring, and for measuring on the practice set. `failed` and `stop` are (N, 1) for
    the first touch, or (N, 4) in the order of FIRSTS in the practice set."""
    return _load(cfg, name, directory / "truth" / f"{name}.npz")
