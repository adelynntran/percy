"""Percy says what he thinks while he touches a box. Text only, no sound.

    uv run python scripts/percy_talks.py lift            # makes runs/talks/lift.mp4 and opens it
    uv run python scripts/percy_talks.py zero_gravity
    uv run python scripts/percy_talks.py lift --text     # only the words, in a few seconds

His words are in configs/percy_lines.txt. Needs the data and the trained networks, see
docs/mystery_boxes.md.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import textwrap

import imageio.v2 as iio
import matplotlib
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from percy.config import ROOT, load_config
from percy.mystery.boxes import MysteryEnv
from percy.mystery.data import Scaler, check_settings, load_touches
from percy.mystery.predictor import load_predictors
from percy.mystery.talk import STORIES, UNIT, Mind, load_limits, load_lines
from percy.mystery.talk_replay import Scene, Story, tell

FPS, SIZE, BAND = 20, (1280, 720), 200  # BAND: height of the caption area at the bottom
FONTS = f"{matplotlib.get_data_path()}/fonts/ttf/"
INK, DIM, PAPER, ACCENT = (240, 240, 235), (165, 170, 175), (24, 27, 32), (255, 190, 70)


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONTS + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


class Film:
    def __init__(self, story: Story, cfg, path):
        self.story = story
        self.env = MysteryEnv(cfg, story.gravity)
        self.env.set_box(story.box)
        for name in ("target", "spawn_region"):  # belong to the other project
            self.env.model.geom(name).rgba[3] = 0
        self.renderer = mujoco.Renderer(self.env.model, SIZE[1] - BAND, SIZE[0])
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = 90, -14, 1.15
        self.camera.lookat[:] = [0.62, 0, 0.16]
        self.video = iio.get_writer(path, fps=FPS, macro_block_size=1, quality=8)
        self.fonts = {"title": font(22, True), "say": font(26), "small": font(15), "mark": font(17)}

    def frame(self, scene: Scene, lines: list[str], guesses, sensed=None) -> None:
        self.renderer.update_scene(self.env.data, self.camera)
        page = Image.new("RGB", SIZE, PAPER)
        page.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(page)
        width = draw.textlength(scene.title, self.fonts["title"])
        draw.rectangle((0, 0, width + 40, 44), fill=PAPER)
        draw.text((20, 9), scene.title, INK, self.fonts["title"])
        top = SIZE[1] - BAND + 18
        for i, line in enumerate(lines):
            draw.text((30, top + 34 * i), line, INK if i else ACCENT, self.fonts["say"])
        self.chart(draw, guesses, sensed)
        self.video.append_data(np.asarray(page))

    def chart(self, draw: ImageDraw.ImageDraw, guesses, sensed) -> None:
        """The five guesses about the last touch, one row for each number of notes."""
        left, top, width, row = SIZE[0] - 400, 12, 388, 24
        draw.rectangle((left, top, left + width, top + 86 + 6 * row), fill=PAPER)
        kind, unit = self.story.kind, UNIT[self.story.kind]
        what = "box ends at" if kind == "nudge" else "effort"
        draw.text((left + 12, top + 8), f"Five guesses, last {kind}: {what}, {unit}", INK,
                  self.fonts["small"])
        values = [g for row_ in self.all_guesses for g in row_] + ([] if sensed is None else [sensed])
        step = 5 if kind == "nudge" else 0.2
        if max(values) > 8 * step:
            step *= 2
        high = step * np.ceil(max(values) * 1.1 / step)
        x0, x1 = left + 92, left + width - 22

        def x(value: float) -> float:
            return x0 + (x1 - x0) * value / high

        bottom = top + 40 + 6 * row
        for tick in np.arange(0, high + step / 2, step):
            draw.line((x(tick), top + 36, x(tick), bottom), (60, 65, 72))
            label = f"{tick:.0f}" if kind == "nudge" else f"{tick:.1f}"
            draw.text((x(tick), bottom + 4), label, DIM, self.fonts["small"], anchor="ma")
        for n, five in enumerate(guesses):
            y = top + 48 + n * row
            draw.text((left + 12, y - 9), "no notes" if n == 0 else f"{n} note" + "s" * (n > 1), DIM,
                      self.fonts["small"])
            for g in five:
                draw.ellipse((x(g) - 4, y - 4, x(g) + 4, y + 4), outline=ACCENT, width=2)
        if sensed is not None:
            draw.line((x(sensed), top + 36, x(sensed), bottom), (110, 220, 130), 3)
            draw.text((left + 12, bottom + 24), "green: what happened", (110, 220, 130),
                      self.fonts["small"])

    def shoot(self) -> None:
        self.all_guesses = self.story.scenes[-1].guesses
        rest = self.story.scenes[1]
        self.env._place(np.array([0.5, 0.0]) + rest.shift, [0.43, 0, 0.12], closed=False)
        for scene in self.story.scenes:
            last = scene.sensed is not None
            shown = scene.guesses if last or scene.touch is None else scene.guesses[:-1]
            if scene.touch is not None:
                self.play(scene, shown)
            lines: list[str] = []
            for _, text in scene.said:  # one thought after the other
                new = textwrap.wrap(text, 78)
                if len(lines) + len(new) > 5:
                    lines = []
                lines += new
                for _ in range(round(FPS * max(1.6, 0.33 * len(text.split())))):
                    self.frame(scene, lines, scene.guesses, scene.sensed)
        self.video.close()

    def play(self, scene: Scene, shown) -> None:
        """Repeat the touch. Drawing between the steps does not change it."""
        step = self.env.step

        def filmed(action, on_substep=None):
            step(action, on_substep)
            self.frame(scene, [], shown)

        self.env.step = filmed
        try:
            self.env.touch(scene.touch, scene.shift)
        finally:
            del self.env.step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("story", choices=STORIES)
    parser.add_argument("--text", action="store_true", help="only print the words")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    cfg = load_config()
    try:
        words, limits = load_lines(), load_limits()
        check_settings(cfg)
        mind = Mind(load_predictors(), Scaler.fit(load_touches("train")))
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"error: {error}")
    story = tell(args.story, cfg, mind, words, limits)
    print(f"Box {story.index} of the {STORIES[args.story][0]} set: the first whose last touch is a "
          f"{story.kind}.")
    for scene in story.scenes:
        print(f"\n({scene.title})")
        for name, text in scene.said:
            print(f"  {text:<78} [{name}]")
    if args.text:
        return
    path = ROOT / "runs" / "talks" / f"{args.story}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    print("\nMaking the video ...")
    Film(story, cfg, path).shoot()
    print(path)
    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(path)])


if __name__ == "__main__":
    main()
