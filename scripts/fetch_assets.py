"""Download the Franka Panda model from MuJoCo Menagerie, pinned to one commit.

    uv run python scripts/fetch_assets.py
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
MODEL = "franka_emika_panda"
DEST = Path(__file__).resolve().parent.parent / "assets" / MODEL


def main() -> None:
    if (DEST / "panda.xml").exists():
        print(f"already present: {DEST}")
        return
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args: str) -> None:
            subprocess.run(["git", "-C", tmp, *args], check=True)

        git("init", "-q")
        git("remote", "add", "origin", REPO)
        git("sparse-checkout", "set", MODEL)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
        DEST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(tmp) / MODEL, DEST)
    print(f"installed {MODEL} @ {COMMIT[:8]} -> {DEST}")


if __name__ == "__main__":
    main()
