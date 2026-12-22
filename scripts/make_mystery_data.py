"""Touch many boxes that look identical, and record what Percy feels and sees.

    uv run python scripts/make_mystery_data.py                # about 7 minutes
    nice -n 19 uv run python scripts/make_mystery_data.py --workers 1   # while recording demos
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from percy.config import DEFAULT_CONFIG, load_config
from percy.mystery.data import DATA, SETS, make_set, save_settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if (args.out / "settings.json").exists():
        raise SystemExit(f"error: {args.out} already holds data. Move it away first, or use --out.")
    start = time.perf_counter()
    for name in SETS:
        def report(done: int, total: int) -> None:
            if done % 20 == 0 or done == total:
                print(f"\r{name}: {done} of {total} boxes, {time.perf_counter() - start:.0f} s",
                      end="", flush=True)
        make_set(args.config, name, args.workers, args.out, report)
        print()
    save_settings(load_config(args.config), args.out)  # last, so that it marks complete data


if __name__ == "__main__":
    main()
