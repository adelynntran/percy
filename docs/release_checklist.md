# Before making this repository public

- [x] Adelynn approves publication
- [x] Adelynn chooses a licence (below) and a `LICENSE` file is added
- [x] Depth noise is measured, or the README still says that it is not
- [x] The README status table matches the code
- [x] A fresh clone passes: `uv sync --locked`, `uv run python scripts/fetch_assets.py`, `uv run pytest`
- [x] Files and git history are checked again for secrets and personal data
- [x] No demonstrations, recordings or downloaded models are tracked: `git ls-files data runs assets` prints nothing

## Licence

Recommendation: **MIT**. It is short, widely understood, and lets other students and researchers reuse the code as long as they keep the copyright notice.

Apache 2.0 is the main alternative. It is also permissive, adds an explicit patent grant, and matches MuJoCo and Menagerie, at the cost of more text and rules for marking changed files.

Without a licence, people can read the code on GitHub but have no general permission to reuse it. Both options are compatible with everything in `THIRD_PARTY.md`, because none of it is redistributed here.
