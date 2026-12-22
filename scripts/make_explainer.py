"""Render the simulator run shown in docs/behind_the_scenes/index.html.

    uv run python scripts/make_explainer.py

The run is steered by the scripted test routine, not by a person or a trained policy.
"""
from __future__ import annotations

import json
import shutil

import imageio.v3 as iio
import mujoco
import numpy as np

from percy.config import ROOT, load_config
from percy.demos import observation_block
from percy.env import OBSERVATION_LAYOUT, PickPlaceEnv
from percy.scripted import ScriptedPickPlace

OUT = ROOT / "docs" / "behind_the_scenes"
SEED, EVERY = 3, 2  # keep every second control step


def main() -> None:
    env = PickPlaceEnv(load_config())
    env.reset(SEED)
    expert = ScriptedPickPlace(env)
    shutil.rmtree(OUT / "frames", ignore_errors=True)
    (OUT / "frames").mkdir(parents=True)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 150.0, -24.0, 1.25
    camera.lookat[:] = (0.40, 0.03, 0.14)

    rows, settled, step = [], 0, 0
    with mujoco.Renderer(env.model, height=600, width=960) as renderer:
        while settled < 6 and step < 400:
            observation, action = env.observation(), expert.act()
            if step % EVERY == 0:
                renderer.update_scene(env.data, camera)
                name = f"{len(rows):03d}.jpg"
                iio.imwrite(OUT / "frames" / name, renderer.render(), quality=82)
                rows.append({
                    "t": round(env.data.time, 2),
                    "see": {k: np.round(observation_block(observation, k), 3).tolist()
                            for k in OBSERVATION_LAYOUT},
                    "do": np.round(action, 4).tolist(),
                })
            env.step(action)
            step += 1
            settled = settled + 1 if env.is_success() else 0
    # A script, not .json, so that the page also works when opened straight from disk.
    (OUT / "run.js").write_text("const RUN = [\n" + ",\n".join(map(json.dumps, rows)) + "\n];\n")
    print(f"{len(rows)} frames, {step} steps, success: {env.is_success()}")


if __name__ == "__main__":
    main()
