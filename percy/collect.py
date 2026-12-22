"""Recording demonstrations on top of the hand-control loop."""
from __future__ import annotations

import time
from pathlib import Path

import glfw
import numpy as np

from percy.demos import (
    Episode, EpisodeMeta, EpisodeRecorder, episode_paths, load_episode, recording_settings,
    save_episode,
)
from percy.hand_app import HELP, HandControlApp


class CollectApp(HandControlApp):
    """Cube positions come from seeds 0, 1, 2, ... in order. A failed or discarded attempt repeats
    the same position: skipping the hard ones would leave holes in the training data."""

    REVIEW_SECONDS = 3.0
    HOLD_STEPS = 10  # success must last this long (0.5 s)
    CHOPPY = 0.2  # suggest a retry if the camera was slow for more than this share of the steering

    help = [row for row in HELP if row[0] != "R"][:-1] + [
        ("R or D", "discard, same cube again"),
        ("S", "save now (after success)"),
        ("Q", "quit"),
    ]

    def __init__(self, env, window, camera, directory: Path, goal: int, **kwargs):
        self.directory, self.goal = Path(directory), goal
        self._used_seeds = used_seeds(self.directory, recording_settings(env.cfg))
        self.recorder = EpisodeRecorder()
        self._success_steps = self._steering_steps = self._slow_steps = 0
        self._last_grip = 0.0
        self._finished: Episode | None = None  # a success waiting to be saved or discarded
        self._save_at = 0.0
        super().__init__(env, window, camera, seed=self._next_seed(), **kwargs)

    @property
    def saved(self) -> int:
        return len(self._used_seeds)

    def _next_seed(self) -> int:
        return next(i for i in range(self.saved + 1) if i not in self._used_seeds)

    def start_episode(self, seed: int) -> None:
        super().start_episode(seed)
        self.recorder = EpisodeRecorder()
        self._finished, self._last_grip = None, 0.0
        self._success_steps = self._steering_steps = self._slow_steps = 0

    def advance(self, action: np.ndarray, engaged: bool) -> None:
        if self._finished is not None:
            super().advance(np.array([0, 0, 0, action[3]]), False)
            if time.perf_counter() >= self._save_at:
                self.save()
            return
        # The G key works while stopped. That is still the person acting, so keep the step.
        steering = engaged or action[3] != self._last_grip
        self._last_grip = action[3]
        self._steering_steps += steering
        self._slow_steps += steering and self.camera_slow(time.perf_counter())
        self.recorder.add(self.env.observation(), action, self.env.data.time, steering)
        super().advance(action, engaged)
        self._success_steps = self._success_steps + 1 if self.env.is_success() else 0
        if self._success_steps >= self.HOLD_STEPS:
            self._finish()

    def _finish(self) -> None:
        first = self.recorder.first_observation("cube_pos", "cube_quat")
        self._finished = self.recorder.finish(EpisodeMeta(
            seed=self.seed, cube_start_pose=first.tolist(), success=True,
            control_hz=self.env.cfg.sim.control_hz, source="human",
            settings=recording_settings(self.env.cfg),
            slow_camera=round(self._slow_steps / self._steering_steps, 3),
        ))
        self._save_at = time.perf_counter() + self.REVIEW_SECONDS
        self.following = False
        self.teleop.release()

    def save(self) -> None:
        path = save_episode(self.directory, self._finished)
        self._used_seeds.add(self.seed)
        self.start_episode(self._next_seed())
        done = " All done, press Q." if self.saved == self.goal else ""
        self.note(f"Saved {path.stem}.{done}")

    def on_key(self, key: int) -> None:
        if self._calibration is not None:
            super().on_key(key)
        elif key in (glfw.KEY_R, glfw.KEY_D):
            self.start_episode(self.seed)
            self.note("Discarded. Same cube again.")
        elif key == glfw.KEY_S:
            if self._finished is not None:
                self.save()
            else:
                self.note("Not finished: cube on target and released")
        elif self._finished is None or key == glfw.KEY_C:
            super().on_key(key)

    def toggle_following(self) -> None:
        if self._finished is None:
            super().toggle_following()

    def task_message(self) -> list[str]:
        if self._finished is None:
            return []
        left = max(self._save_at - time.perf_counter(), 0)
        slow = self._finished.meta.slow_camera
        choppy = [f"CHOPPY: camera slow {slow:.0%} of the time"] if slow > self.CHOPPY else []
        return [f"SUCCESS! Saving in {left:.0f} s", *choppy, "D: discard instead"]

    def status_rows(self) -> list[tuple[str, str]]:
        return [
            ("Demos saved", f"{self.saved} of {self.goal}"),
            ("This attempt", f"{len(self.recorder) * self.env.dt:.0f} s"),
            ("Cube position", f"#{self.seed}"),
        ]


def used_seeds(directory: Path, settings: dict) -> set[int]:
    """Seeds that already have a demonstration. Refuses to add to incompatible ones."""
    seeds: set[int] = set()
    for path in episode_paths(directory):
        meta = load_episode(path).meta
        if meta.settings != settings:
            raise SystemExit(
                f"{path} was recorded with different settings. Restore configs/default.yaml, or "
                "use --out with a new folder. Mixed demonstrations would confuse training."
            )
        if meta.source != "human":
            raise SystemExit(f"{path} is not a human demonstration. Use --out with a new folder.")
        if meta.seed in seeds:
            raise SystemExit(f"{path} repeats cube position #{meta.seed}. Delete one of the two.")
        seeds.add(meta.seed)
    return seeds
