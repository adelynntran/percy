"""Check saved demonstrations by repeating them in the simulator.

    uv run python scripts/replay_demos.py            # check all, no window
    uv run python scripts/replay_demos.py --view 3   # watch episode 3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from percy.config import DEFAULT_CONFIG, ROOT, load_config
from percy.demos import episode_paths, load_episode, replay_error
from percy.env import PickPlaceEnv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--dir", type=Path, default=ROOT / "data" / "demos")
    parser.add_argument("--view", type=int, metavar="N", help="watch one episode")
    args = parser.parse_args()
    env = PickPlaceEnv(load_config(args.config))
    paths = episode_paths(args.dir)
    if not paths:
        print(f"no demonstrations in {args.dir}")
        return 1

    if args.view is not None:
        path = args.dir / f"episode_{args.view:04d}.npz"
        if path not in paths:
            print(f"{path} does not exist")
            return 1
        from percy.window import SimWindow
        with SimWindow(env, f"Percy: {path.stem}") as window:
            print(replay_error(env, load_episode(path), window.on_substep) or "exact replay")
        return 0

    print(f"{'episode':<14}{'cube x, y (cm)':<17}{'seconds':<9}{'steering':<10}{'slow camera':<13}replay")
    failures, seconds = 0, []
    for path in paths:
        episode = load_episode(path)
        error = replay_error(env, episode)
        failures += error is not None
        x, y = 100 * np.array(episode.meta.cube_start_pose[:2])
        steering = episode.engaged.sum() * env.dt
        seconds.append(steering)
        slow = episode.meta.slow_camera
        print(f"{path.stem:<14}{f'{x:.1f}, {y:.1f}':<17}{len(episode) * env.dt:<9.1f}"
              f"{f'{steering:.1f} s':<10}"
              f"{'unknown' if slow is None else f'{slow:.0%}':<13}{error or 'exact'}")
    print(f"\n{len(paths)} demonstrations, {failures} with problems. "
          f"Median steering time {np.median(seconds):.1f} s, "
          f"{sum(seconds) / env.dt:.0f} training steps in total.")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
