"""Count how often a trained policy succeeds from cube positions it has not seen. No window.

    uv run python scripts/check_policy.py runs/bc_human_20_s0.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from percy.config import DEFAULT_CONFIG, load_config
from percy.env import PickPlaceEnv
from percy.policy import load_checkpoint
from percy.rollout import FIRST_TEST_SEED, MAX_SECONDS, run_attempts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--tries", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=FIRST_TEST_SEED)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    if args.tries < 1:
        raise SystemExit("error: --tries must be at least 1")
    cfg = load_config(args.config)
    seeds = range(args.first_seed, args.first_seed + args.tries)
    try:
        checkpoint = load_checkpoint(args.checkpoint, cfg)
        attempts = run_attempts(PickPlaceEnv(cfg), checkpoint, seeds, args.max_seconds)
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    good = [a for a in attempts if a.result == "success"]
    print(f"{args.checkpoint}: {checkpoint.describe()}")
    print(f"{len(good)} of {len(attempts)} succeeded within {args.max_seconds:.0f} s, "
          f"cube seeds {seeds[0]} to {seeds[-1]}")
    if good:
        print(f"Median time when successful: {np.median([a.seconds for a in good]):.1f} s")
    failed = [a.seed for a in attempts if a.result != "success"]
    if failed:
        print(f"Failed seeds: {', '.join(map(str, failed))}")


if __name__ == "__main__":
    main()
