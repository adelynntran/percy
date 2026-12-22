"""Where on the table trained policies succeed, how they fail, and whether position matters."""
from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from percy.config import Config, load_config
from percy.env import PickPlaceEnv
from percy.policy import load_checkpoint
from percy.rollout import Attempt

LAST_SECONDS = 10.0   # the hand's motion at the end of a failed try is judged over this long
FROZEN = 0.005        # m. Less motion than this counts as frozen.
LIFTED = 0.03         # m above resting height
NEAR_TARGET = 0.08    # m from the target centre. Success needs task.success_radius.
SAME_POSITION = 0.001  # m. A test this close to a demonstration is not a new position.

MOTIONS = ("froze", "kept moving")
PLACES = ("never lifted the cube", "held it over the target", "ended near the target",
          "ended elsewhere")


@dataclass
class Try:
    policy: str          # checkpoint name
    cube_x: float
    cube_y: float
    success: bool
    seconds: float
    height: float        # m, the highest the cube got above its resting height
    distance: float      # m from the cube's final place to the target centre, along the table
    held: bool           # the cube was off the table, between the fingers, at the end
    hand_motion: float   # m, how much the hand moved around in the last seconds


def position_grid(cfg: Config, spacing: float) -> np.ndarray:
    """Centres (N, 2) of square cells that fill the spawn region."""
    axes = []
    for low, high in (cfg.scene.spawn_x, cfg.scene.spawn_y):
        count = round((high - low) / spacing)
        if count < 1 or not np.isclose(count * spacing, high - low):
            raise ValueError(f"cells of {100 * spacing:g} cm do not fit {100 * (high - low):g} cm")
        axes.append(low + spacing * (np.arange(count) + 0.5))
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)


def seed_positions(env: PickPlaceEnv, seeds: Iterable[int]) -> np.ndarray:
    """Where these seeds put the cube, (N, 2)."""
    positions = []
    for seed in seeds:
        env.reset(seed)
        positions.append(env.cube_pos[:2])
    return np.array(positions)


def check_new_positions(positions: np.ndarray, seen: np.ndarray) -> None:
    closest = nearest_distance(positions, seen).min()
    if closest < SAME_POSITION:
        raise ValueError(f"a test position is {1000 * closest:.1f} mm from a demonstration. "
                         "Use another spacing.")


def nearest_distance(positions: np.ndarray, others: np.ndarray) -> np.ndarray:
    """From each position to the closest of the others."""
    return np.linalg.norm(positions[:, None] - others[None], axis=2).min(axis=1)


def sort_failure(t: Try, success_radius: float) -> tuple[str, str]:
    """(one of MOTIONS, one of PLACES) for a failed try. "Held it over the target" means that only
    putting it down and letting go was missing."""
    if t.success:
        raise ValueError("this try succeeded")
    motion = "froze" if t.hand_motion < FROZEN else "kept moving"
    if t.height < LIFTED:
        place = "never lifted the cube"
    elif t.held and t.distance < success_radius:
        place = "held it over the target"
    elif t.distance < NEAR_TARGET:
        place = "ended near the target"
    else:
        place = "ended elsewhere"
    return motion, place


# ---- trying --------------------------------------------------------------------------------


def run_try(env: PickPlaceEnv, policy, name: str, cube_xy, max_seconds: float) -> Try:
    attempt = Attempt(env, policy, None, max_seconds, cube_xy)
    resting, height, hand = env.cfg.scene.cube_half_size, 0.0, []
    while attempt.result is None:
        attempt.step()
        height = max(height, env.cube_pos[2] - resting)
        hand.append(env.ee_pos)
    last = np.array(hand[-round(LAST_SECONDS / env.dt):])
    return Try(
        policy=name, cube_x=float(cube_xy[0]), cube_y=float(cube_xy[1]),
        success=attempt.result == "success", seconds=attempt.seconds, height=float(height),
        distance=float(np.linalg.norm(env.cube_pos[:2] - env.target_pos[:2])),
        held=bool(env.cube_touched_by_gripper() and env.cube_pos[2] > resting + 0.005),
        hand_motion=float(np.linalg.norm(np.ptp(last, axis=0))),
    )


@lru_cache(maxsize=1)
def _worker_env(config_path):
    return PickPlaceEnv(load_config(config_path))


@lru_cache(maxsize=None)
def _worker_policy(path, config_path):
    return load_checkpoint(path, load_config(config_path)).policy


def _run_job(job) -> Try:
    path, config_path, cube_xy, max_seconds = job
    return run_try(_worker_env(config_path), _worker_policy(path, config_path), Path(path).stem,
                   cube_xy, max_seconds)


def run_map(paths: Sequence[Path], config_path: Path, positions: np.ndarray, max_seconds: float,
            workers: int, report: Callable[[int, int], None] = lambda done, total: None
            ) -> list[Try]:
    """Every policy from every position. Checks the positions against each policy's own
    demonstrations first."""
    cfg = load_config(config_path)
    env = PickPlaceEnv(cfg)
    for path in paths:
        check_new_positions(positions, seed_positions(env, load_checkpoint(path, cfg).seen_seeds))
    # Positions in the outer loop, so that the slow policies are spread over the workers.
    jobs = [(str(p), str(config_path), tuple(xy), max_seconds) for xy in positions for p in paths]
    tries = []
    with get_context("spawn").Pool(workers) as pool:
        for t in pool.imap(_run_job, jobs):
            tries.append(t)
            report(len(tries), len(jobs))
    return tries


def save_tries(path: Path, tries: list[Try]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, [field.name for field in fields(Try)])
        writer.writeheader()
        writer.writerows(asdict(t) for t in tries)


def load_tries(path: Path) -> list[Try]:
    read = {"str": str, "float": float, "bool": lambda text: text == "True"}
    with open(path, newline="") as f:
        return [Try(**{field.name: read[field.type](row[field.name]) for field in fields(Try)})
                for row in csv.DictReader(f)]


# ---- does position matter? -----------------------------------------------------------------


def success_table(tries: list[Try]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Positions (N, 2), successes (policies, N) and the policy names."""
    names = sorted({t.policy for t in tries})
    positions = sorted({(t.cube_x, t.cube_y) for t in tries})
    table = np.full((len(names), len(positions)), np.nan)
    row = {n: i for i, n in enumerate(names)}
    column = {p: i for i, p in enumerate(positions)}
    for t in tries:
        table[row[t.policy], column[t.cube_x, t.cube_y]] = t.success
    if np.isnan(table).any():
        raise ValueError("every policy must be tried at every position")
    return np.array(positions), table, names


def position_effect(table: np.ndarray, shuffles: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Do the policies agree on which positions are hard?

    Returns the spread (standard deviation) of the success share over positions, the spread
    expected if position did not matter, and the p-value. Chance is simulated by shuffling each
    policy's successes over the positions, which keeps every policy as good as it is."""
    rng = np.random.default_rng(seed)
    spread = table.mean(axis=0).std()
    chance = np.array([rng.permuted(table, axis=1).mean(axis=0).std() for _ in range(shuffles)])
    return float(spread), float(chance.mean()), float((1 + (chance >= spread).sum()) / (1 + shuffles))


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman: 1 if both always rise together, -1 if one falls as the other rises."""
    def ranks(v):
        _, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def demonstration_effect(positions: np.ndarray, share: np.ndarray, demos: np.ndarray, cfg: Config,
                         remove_trend: bool = False, draws: int = 5000,
                         seed: int = 0) -> tuple[float, float]:
    """Is success lower far from the demonstrations?

    Returns the rank correlation between success share and distance to the nearest demonstration,
    and how often demonstrations placed at random give one at least as negative. Neighbouring
    positions behave alike, so an ordinary p-value would be far too confident.

    remove_trend first takes out smooth left-right and near-far trends. A link that only exists
    without it may just mean that one side of the table is harder."""
    rng, s = np.random.default_rng(seed), cfg.scene
    centred = positions - positions.mean(axis=0)
    trend = np.column_stack([np.ones(len(positions)), centred, centred**2])

    def rest(v):
        return v - trend @ np.linalg.lstsq(trend, v, rcond=None)[0] if remove_trend else v

    wanted = rest(share)

    def link(places):
        return rank_correlation(rest(nearest_distance(positions, places)), wanted)

    actual = link(demos)
    random = [link(np.column_stack([rng.uniform(*s.spawn_x, len(demos)),
                                    rng.uniform(*s.spawn_y, len(demos))])) for _ in range(draws)]
    return actual, float((1 + (np.array(random) <= actual).sum()) / (1 + draws))
