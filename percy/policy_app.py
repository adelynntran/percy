"""Watching the trained policy do the task in the simulator window."""
from __future__ import annotations

import glfw
import numpy as np

from percy.policy import Checkpoint
from percy.rollout import FIRST_TEST_SEED, MAX_SECONDS, Attempt, check_unseen


class PolicyApp:
    """P switches between the policy driving and paused. It starts paused."""

    help = [
        ("P", "policy drives / paused"),
        ("R", "same cube again"),
        ("N", "next cube"),
        ("C", "change camera"),
        ("Q", "quit"),
    ]

    def __init__(self, env, window, checkpoint: Checkpoint, seed: int = FIRST_TEST_SEED,
                 max_seconds: float = MAX_SECONDS):
        self.env, self.window, self.checkpoint = env, window, checkpoint
        self.max_seconds = max_seconds
        self.driving = False
        self.start_attempt(seed)

    def start_attempt(self, seed: int) -> None:
        check_unseen(self.checkpoint, [seed])
        self.attempt = Attempt(self.env, self.checkpoint.policy, seed, self.max_seconds)
        self._grip = 0.0

    def run(self) -> None:
        while self.window.is_open() and self.tick():
            pass

    def tick(self) -> bool:
        """One control step. Returns False when the user quits."""
        for key in self.window.pop_presses():
            if key == glfw.KEY_Q:
                return False
            self.on_key(key)
        if self.driving and self.attempt.result is None:
            self.attempt.step(self.window.on_substep)
            self._grip = self.attempt.last_action[3]
        else:  # stand still, and keep holding whatever the gripper holds
            self.env.step(np.array([0, 0, 0, self._grip]), self.window.on_substep)
        self.update_hud()
        return True

    def on_key(self, key: int) -> None:
        if key == glfw.KEY_P:
            self.driving = not self.driving
            self.attempt.look_again()
        elif key == glfw.KEY_R:
            self.start_attempt(self.attempt.seed)
        elif key == glfw.KEY_N:
            self.start_attempt(self.attempt.seed + 1)
        elif key == glfw.KEY_C:
            self.window.next_camera()

    def update_hud(self) -> None:
        w, attempt, source = self.window, self.attempt, self.checkpoint.source.upper()
        if attempt.result == "success":
            w.message = f"SUCCESS in {attempt.seconds:.1f} s\nN: next cube"
        elif attempt.result == "timeout":
            w.message = f"TIMEOUT after {attempt.seconds:.0f} s\nN: next cube"
        else:
            w.message = "POLICY DRIVING" if self.driving else "PAUSED\nP: let the policy drive"
        driver = "finished" if attempt.result else "POLICY" if self.driving else "nobody (paused)"
        rows = self.help + [
            ("", ""),
            ("Driving", driver),
            ("Cube seed", f"{attempt.seed} (not in training)"),
            ("Time", f"{attempt.seconds:.1f} of {self.max_seconds:.0f} s"),
            ("Learned from", f"{len(self.checkpoint.train_seeds)} {source} demonstrations"),
        ]
        w.hud_left = "\n".join(r[0] for r in rows)
        w.hud_right = "\n".join(r[1] for r in rows)
