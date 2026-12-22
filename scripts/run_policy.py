"""Watch a trained policy do the task from cube positions it has not seen.

    uv run python scripts/run_policy.py runs/bc_human_20_s0.pt

Press P to let the policy drive, and P again to pause it. Plain python is right here.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from percy.config import DEFAULT_CONFIG, load_config
from percy.env import PickPlaceEnv
from percy.policy import load_checkpoint
from percy.policy_app import PolicyApp
from percy.rollout import FIRST_TEST_SEED, MAX_SECONDS, check_unseen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=FIRST_TEST_SEED)
    parser.add_argument("--max-seconds", type=float, default=MAX_SECONDS)
    args = parser.parse_args()
    cfg = load_config(args.config)
    try:
        checkpoint = load_checkpoint(args.checkpoint, cfg)
        check_unseen(checkpoint, [args.seed])
    except (OSError, ValueError) as error:
        raise SystemExit(f"error: {error}")
    print(checkpoint.describe())
    from percy.window import SimWindow
    env = PickPlaceEnv(cfg)
    with SimWindow(env, "Percy: policy") as window:
        PolicyApp(env, window, checkpoint, args.seed, args.max_seconds).run()


if __name__ == "__main__":
    main()
