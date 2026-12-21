# Third-party work

Nothing below is copied into this repository. Models are downloaded by `scripts/fetch_assets.py` and packages by `uv`. Licences are as stated by each package's own metadata.

## Models

| Model | Source | Licence |
|---|---|---|
| Franka Emika Panda | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda), Google DeepMind, commit `c78175e` | Apache 2.0 |
| Hand landmarker | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), Google | see the model card on that page |

## Packages

| Package | Licence |
|---|---|
| MuJoCo, MediaPipe, OpenCV (contrib) | Apache 2.0 |
| PyTorch | BSD 3-Clause, with bundled parts under other permissive licences |
| NumPy | BSD 3-Clause, with bundled parts under other permissive licences |
| Matplotlib | Matplotlib licence (PSF based) |
| imageio, imageio-ffmpeg | BSD 2-Clause (the bundled ffmpeg program has its own licence) |
| glfw (Python), PyYAML, pytest | MIT |

## Methods

- One Euro filter: G. Casiez, N. Roussel, D. Vogel. "1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems." CHI 2012.
