# Before making this repository public

- [x] Adelynn approves publication
- [x] Adelynn decides on a licence (below): none for now, and the README says so
- [x] Depth noise is measured, or the README still says that it is not
- [x] The README status table matches the code
- [x] A fresh clone passes: `uv sync --locked`, `uv run python scripts/fetch_assets.py`, `uv run pytest`
- [x] Files and git history are checked again for secrets and personal data
- [x] No demonstrations, recordings or downloaded models are tracked: `git ls-files data runs assets` prints nothing

## Licence

Decision on 26 December 2026: **no licence for now**. All rights reserved, please ask before using this code.

People can read the code on GitHub but have no general permission to reuse it. Earlier versions of this repository were published with an MIT licence. This decision covers versions from here on and does not claim to change the terms of those earlier copies.

The downloaded models and packages keep their own licences, listed in `THIRD_PARTY.md`. None of them is redistributed here.
