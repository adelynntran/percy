"""Letting a policy do the task alone. The window and the headless check share these rules."""
from __future__ import annotations

from collections.abc import Iterable

from percy.collect import CollectApp
from percy.env import PickPlaceEnv
from percy.policy import BCPolicy, Checkpoint

FIRST_TEST_SEED = 10_000  # recording counts up from 0, so it never gets here
MAX_SECONDS = 120.0       # simulated. A person needs 20 to 100 s of steering.
HOLD_STEPS = CollectApp.HOLD_STEPS  # success must last as long as it had to when recording


class Attempt:
    """One try at the task from one cube position, given by a seed or by cube_xy."""

    def __init__(self, env: PickPlaceEnv, policy: BCPolicy, seed: int | None,
                 max_seconds: float = MAX_SECONDS, cube_xy=None):
        self.env, self.policy, self.seed = env, policy, seed
        self.max_steps = round(max_seconds / env.dt)
        self.steps = self._success_steps = 0
        self._plan: list = []  # actions left from the policy's last look at the scene
        self.last_action = None
        self.result: str | None = None  # "success" or "timeout" once it is over
        env.reset(seed, cube_xy)

    @property
    def seconds(self) -> float:
        return self.steps * self.env.dt

    def look_again(self) -> None:
        """Drop the rest of the plan, for example after a pause."""
        self._plan = []

    def step(self, on_substep=None) -> None:
        if not self._plan:
            self._plan = list(self.policy.plan(self.env.observation()))
        self.last_action = self._plan.pop(0)
        self.env.step(self.last_action, on_substep)
        self.steps += 1
        self._success_steps = self._success_steps + 1 if self.env.is_success() else 0
        if self._success_steps >= HOLD_STEPS:
            self.result = "success"
        elif self.steps >= self.max_steps:
            self.result = "timeout"


def check_unseen(checkpoint: Checkpoint, seeds: Iterable[int]) -> None:
    overlap = sorted(checkpoint.seen_seeds & set(seeds))
    if overlap:
        raise ValueError(f"the policy was trained on cube positions {overlap}")


def run_attempts(env: PickPlaceEnv, checkpoint: Checkpoint, seeds: Iterable[int],
                 max_seconds: float = MAX_SECONDS) -> list[Attempt]:
    seeds = list(seeds)
    check_unseen(checkpoint, seeds)
    attempts = []
    for seed in seeds:
        attempt = Attempt(env, checkpoint.policy, seed, max_seconds)
        while attempt.result is None:
            attempt.step()
        attempts.append(attempt)
    return attempts
