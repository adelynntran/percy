"""Draw where on the table trained policies succeed and how they fail. No window.

    uv run python scripts/map_policy.py runs/bc_human_21_s*.pt

Give it several training runs on the same demonstrations: one run's map is partly luck. Writes a
PNG, and a CSV with every try.
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from percy.config import DEFAULT_CONFIG, ROOT, load_config
from percy.env import PickPlaceEnv
from percy.map_figure import draw_map
from percy.policy import load_checkpoint
from percy.policy_map import (
    MOTIONS, PLACES, demonstration_effect, position_effect, position_grid, run_map, save_tries,
    seed_positions, sort_failure, success_table,
)
from percy.rollout import MAX_SECONDS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--spacing-cm", type=float, default=2.5)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    parser.add_argument("--workers", type=int, default=4, help="use 1 while recording")
    parser.add_argument("--out", type=Path, help="default: runs/map_SOURCE_COUNT.png")
    args = parser.parse_args()
    cfg, spacing = load_config(args.config), args.spacing_cm / 100
    start = time.perf_counter()

    def report(done: int, total: int) -> None:
        if done % 50 == 0 or done == total:
            print(f"\r{done} of {total} tries, {time.perf_counter() - start:.0f} s", end="",
                  flush=True)

    try:
        checkpoints = [load_checkpoint(p, cfg) for p in args.checkpoints]
        first = checkpoints[0]
        if any((c.source, c.seen_seeds) != (first.source, first.seen_seeds) for c in checkpoints):
            raise ValueError("the checkpoints were trained on different demonstrations")
        positions = position_grid(cfg, spacing)
        tries = run_map(args.checkpoints, args.config, positions, args.max_seconds, args.workers,
                        report)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    print()
    out = args.out or ROOT / "runs" / f"map_{first.source}_{len(first.seen_seeds)}.png"
    save_tries(out.with_suffix(".csv"), tries)
    demos = seed_positions(PickPlaceEnv(cfg), sorted(first.seen_seeds))
    caption = summarize(tries, demos, cfg, first.source, args.max_seconds)
    draw_map(out, tries, demos, spacing, cfg, caption)
    print(f"\n{out}")


def summarize(tries, demos, cfg, source: str, max_seconds: float) -> str:
    """Prints the numbers and returns the caption."""
    positions, table, names = success_table(tries)
    share = table.mean(axis=0)
    print(f"{table.sum():.0f} of {table.size} tries succeeded")
    for name, row in zip(names, table):
        print(f"  {name:<24}{row.sum():>4.0f} of {len(row)}")
    failures = Counter(sort_failure(t, cfg.task.success_radius) for t in tries if not t.success)
    print(f"\n{'failures':<28}" + "".join(f"{m:>13}" for m in MOTIONS))
    for place in PLACES:
        print(f"{place:<28}" + "".join(f"{failures[m, place]:>13}" for m in MOTIONS))

    caption = (f"{len(demos)} {source} demonstrations, {len(names)} training runs, {len(tries)} "
               f"tries: one per network at each of {len(positions)} positions, "
               f"{max_seconds:.0f} s each. {100 * share.mean():.0f}% succeeded.\n")
    if len(names) < 2:
        return caption + "One training run: this map is partly luck. Use several."
    spread, chance, p = position_effect(table)
    r, p_demo = demonstration_effect(positions, share, demos, cfg)
    r_rest, p_rest = demonstration_effect(positions, share, demos, cfg, remove_trend=True)
    print(f"\nDo the networks agree on hard positions? Spread {spread:.3f}, by chance {chance:.3f}, "
          f"p = {p:.4f}")
    print(f"Success against distance to the nearest demonstration: rank correlation {r:+.2f}, "
          f"p = {p_demo:.3f} against randomly placed demonstrations\n"
          f"  without the smooth trend across the table: {r_rest:+.2f}, p = {p_rest:.3f}")
    caption += (f"Position matters more than chance explains (p = {p:.4f}), but a single square is "
                "uncertain: compare areas, not neighbours.\n" if p < 0.05 else
                f"No clear pattern: chance alone gives maps this uneven (p = {p:.2f}).\n")
    if p_demo >= 0.05:
        return caption + ("No clear link between success and distance to the nearest demonstration "
                          f"(rank correlation {r:+.2f}, p = {p_demo:.2f}).")
    caption += ("Success is lower far from the demonstrations "
                f"(rank correlation {r:+.2f}, p = {p_demo:.3f})")
    if p_rest < 0.05:
        return caption + ", also within one side of the table."
    return caption + (",\nbut that could also be because one side of the table is harder "
                      f"(p = {p_rest:.2f} without the overall trend).")


if __name__ == "__main__":
    main()
