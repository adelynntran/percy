"""Train the policy on recorded demonstrations.

    uv run python scripts/train_bc.py                       # all of data/demos
    uv run python scripts/train_bc.py --demos 10 --seed 1   # a random 10 of them

The loss only shows that training ran. Measure success with scripts/check_policy.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from percy.config import DEFAULT_CONFIG, ROOT, load_config
from percy.train import load_demonstrations, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "demos")
    parser.add_argument("--demos", type=int, help="how many to use, validation included")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="default: runs/bc_SOURCE_COUNT_sSEED.pt")
    args = parser.parse_args()
    cfg = load_config(args.config)

    def report(row: dict) -> None:
        print(f"{row['step']:>6}{row['train_delta']:>13.4f}{row['val_delta']:>11.4f}"
              f"{row['train_grip']:>14.4f}{row['val_grip']:>11.4f}")

    try:
        episodes = load_demonstrations(args.dir, cfg)
        print(f"{'step':>6}{'move: train':>13}{'val':>11}{'grip: train':>14}{'val':>11}")
        checkpoint = train(episodes, cfg, args.seed, args.demos, report)
    except ValueError as error:
        raise SystemExit(f"error: {error}")
    count = len(checkpoint.seen_seeds)
    out = args.out or ROOT / "runs" / f"bc_{checkpoint.source}_{count}_s{args.seed}.pt"
    checkpoint.save(out)
    print(f"\n{out}: {checkpoint.describe()}")
    print(f"Measure it with: uv run python scripts/check_policy.py {out}")


if __name__ == "__main__":
    main()
