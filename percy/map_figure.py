"""The picture for scripts/map_policy.py: the table from above, as the person sees it."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from percy.config import Config
from percy.policy_map import PLACES, Try, sort_failure, success_table

INK, MUTED, SURFACE = "#191919", "#666666", "#ffffff"
# One hue each, light to dark, so that they also read without colour vision and in grey.
SUCCESS = LinearSegmentedColormap.from_list("success", ["#f1f5ee", "#7cc47f", "#0b5a1e"])
FAILURE = LinearSegmentedColormap.from_list("failure", ["#f7f2ee", "#f0935f", "#8a3208"])
DEMO = "#257de0"


def draw_map(path: Path, tries: list[Try], demos: np.ndarray, spacing: float, cfg: Config,
             caption: str) -> None:
    positions, table, names = success_table(tries)
    fig = plt.figure(figsize=(12, 10.6), facecolor=SURFACE)
    fig.text(0.05, 0.965, "Where Percy succeeds on the table", size=19, weight="bold", color=INK)
    fig.text(0.05, 0.938, f"Number in each square: how many of {len(names)} networks, all trained "
             "on the same demonstrations, finished the task from there", size=11.5, color=MUTED)

    ax = fig.add_axes([0.07, 0.44, 0.88, 0.455])
    _cells(ax, positions, table.sum(axis=0), len(names), spacing, SUCCESS, size=11, avoid=demos)
    ax.scatter(100 * demos[:, 1], 100 * demos[:, 0], s=62, color=DEMO, edgecolor=SURFACE,
               linewidth=1.5, zorder=5)
    (tx, ty), half = 100 * np.array(cfg.scene.target_pos), 100 * cfg.scene.target_half_size
    ax.add_patch(Rectangle((ty - half, tx - half), 2 * half, 2 * half, fill=False,
                           edgecolor=INK, linewidth=2))
    ax.text(ty, tx, "target", ha="center", va="center", size=11, color=INK)
    low, high = 100 * np.array(cfg.scene.spawn_x)
    ax.set(xlim=(100 * cfg.scene.spawn_y[0] - 1, ty + half + 2), ylim=(high + 1, low - 1),
           aspect="equal")
    ax.set_xlabel("YOU SIT HERE   (left and right as you see them, cm)", size=11, color=INK,
                  labelpad=8)
    ax.set_ylabel("distance from the robot (cm)", size=11, color=INK)
    ax.set_title("ROBOT STANDS ON THIS SIDE", size=11, color=INK, pad=10)
    ax.tick_params(colors=MUTED, length=0)
    ax.scatter([], [], s=62, color=DEMO, label="cube in a demonstration")
    ax.scatter([], [], s=110, marker="s", color=SUCCESS(1.0), label="all networks succeed")
    ax.scatter([], [], s=110, marker="s", color=SUCCESS(0.0), edgecolor=MUTED, linewidth=0.6,
               label="none succeed")
    ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=INK)

    fig.text(0.05, 0.352, "What went wrong, and where", size=14, weight="bold", color=INK)
    fig.text(0.05, 0.33, "Same view as above. Darker: more networks failed this way from there.",
             size=10.5, color=MUTED)
    failures = [(t, *sort_failure(t, cfg.task.success_radius)) for t in tries if not t.success]
    for i, place in enumerate(PLACES):
        ax = fig.add_axes([0.05 + 0.232 * i, 0.13, 0.205, 0.145])
        here = [(t.cube_x, t.cube_y) for t, _, p in failures if p == place]
        motions = Counter(m for _, m, p in failures if p == place)
        counts = Counter(here)
        _cells(ax, positions, np.array([counts[tuple(p)] for p in positions]), len(names),
               spacing, FAILURE, size=6.5)
        ax.set(aspect="equal", ylim=(high + 0.2, low - 0.2), xticks=[], yticks=[])
        ax.set_title(f"{place}: {len(here)}\n", size=11, color=INK, loc="left", weight="bold")
        ax.text(0, 1.03, f"{motions['froze']} froze, {motions['kept moving']} kept moving",
                transform=ax.transAxes, size=9.5, color=MUTED)
    fig.text(0.05, 0.105, caption, size=10.5, color=MUTED, va="top", linespacing=1.5)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def _cells(ax, positions, counts, highest, spacing, colors, size, avoid=None) -> None:
    """Squares seen from the person's side: robot at the top, +y to the right. Each number goes in
    the corner farthest from the points to avoid."""
    side = 100 * spacing
    corners = [(-1, -1), (-1, 1), (1, 1), (1, -1)]  # (x, y), top left first
    for (x, y), count in zip(100 * positions, counts):
        color = colors(count / highest)
        ax.add_patch(Rectangle((y - side / 2, x - side / 2), side, side, facecolor=color,
                               edgecolor=SURFACE, linewidth=1.2))
        dark = np.dot(color[:3], (0.299, 0.587, 0.114)) < 0.55
        dx, dy = corners[0]
        if avoid is not None:
            gaps = [np.linalg.norm(100 * avoid - (x + 0.3 * side * a, y + 0.3 * side * b),
                                   axis=1).min() for a, b in corners]
            if gaps[0] < 0.4 * side:
                dx, dy = corners[int(np.argmax(gaps))]
        ax.text(y + 0.42 * side * dy, x + 0.42 * side * dx, f"{count:.0f}", size=size,
                ha="left" if dy < 0 else "right", va="top" if dx < 0 else "bottom",
                color=SURFACE if dark else MUTED, zorder=6)
    ax.set_xlim(100 * positions[:, 1].min() - side / 2, 100 * positions[:, 1].max() + side / 2)
    for spine in ax.spines.values():
        spine.set_visible(False)
