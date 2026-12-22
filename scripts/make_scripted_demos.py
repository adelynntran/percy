"""Write scripted demonstrations, to test training without a person.

    uv run python scripts/make_scripted_demos.py --count 50

They are marked as scripted, and so is every policy trained on them. Not a result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from percy.config import DEFAULT_CONFIG, ROOT, load_config
from percy.demos import episode_paths, save_episode
from percy.env import PickPlaceEnv
from percy.scripted import record_scripted_episode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "scripted")
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    if args.out.resolve() == (ROOT / "data" / "demos").resolve():
        raise SystemExit("data/demos is for human demonstrations. Use another folder.")
    if episode_paths(args.out):
        raise SystemExit(f"{args.out} already has demonstrations. Delete them or use another --out.")
    env = PickPlaceEnv(load_config(args.config))
    for seed in range(args.count):
        save_episode(args.out, record_scripted_episode(env, seed))
    print(f"{args.count} SCRIPTED demonstrations in {args.out}")


if __name__ == "__main__":
    main()
