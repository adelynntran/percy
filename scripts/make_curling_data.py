"""Make box sets for the curling game (step 2, docs/curling.md).

    uv run python scripts/make_curling_data.py practice --boxes 200
    uv run python scripts/make_curling_data.py validation

The check and exam sets stay closed until the pass marks are confirmed.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from percy.config import DEFAULT_CONFIG
from percy.mystery.curling_data import DATA, SETS, make_set


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs="+", choices=SETS, metavar="SET", help=", ".join(SETS))
    parser.add_argument("--boxes", type=int, help="only the first so many boxes")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for name in args.sets:
        start = time.perf_counter()

        def report(done: int, total: int) -> None:
            print(f"\r{name}: {done} of {total} boxes, {time.perf_counter() - start:.0f} s",
                  end="", flush=True)
        try:
            make_set(args.config, name, args.workers, args.out, args.boxes, report)
        except (FileExistsError, PermissionError) as error:
            raise SystemExit(f"error: {error}")
        print()


if __name__ == "__main__":
    main()
