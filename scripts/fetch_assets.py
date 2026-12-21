"""Download the Panda model (MuJoCo Menagerie) and the MediaPipe hand model, both pinned.

    uv run python scripts/fetch_assets.py
"""
import hashlib
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
MODEL = "franka_emika_panda"
ASSETS = Path(__file__).resolve().parent.parent / "assets"
DEST = ASSETS / MODEL

HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
    "float16/1/hand_landmarker.task"
)
HAND_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
HAND_DEST = ASSETS / "hand_landmarker.task"


def fetch_hand_model() -> None:
    if HAND_DEST.exists():
        print(f"already present: {HAND_DEST}")
        return
    with urllib.request.urlopen(HAND_URL, timeout=60) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != HAND_SHA256:
        raise RuntimeError(f"hand model checksum mismatch: got {digest}")
    HAND_DEST.parent.mkdir(parents=True, exist_ok=True)
    HAND_DEST.write_bytes(content)
    print(f"installed hand model -> {HAND_DEST}")


def fetch_panda() -> None:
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


def main() -> None:
    fetch_panda()
    fetch_hand_model()


if __name__ == "__main__":
    main()
