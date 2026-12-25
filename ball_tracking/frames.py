"""Decode a recording exactly as SquashKit does, so labels and predictions share pixels."""

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SQUASHKIT = PROJECT / "squashkit"
# SquashKit is a downloaded folder, not an installed package.
sys.path.insert(0, str(SQUASHKIT))

from pipeline.extract import decode


def evaluation_folder(video: str | Path) -> Path:
    """Where one recording's labels are kept. Caches live in `out/ball_eval/`."""
    return PROJECT / "ball_tracking" / "data" / Path(video).stem


def load_frames(video: str | Path, start: float, seconds: float) -> list[Path]:
    """30 fps frames of the segment, decoded once and then reused."""
    if not Path(video).is_file():
        raise SystemExit(f"No such video: {video}")
    folder = PROJECT / "out" / "ball_eval" / f"{Path(video).stem}_{start:g}_{seconds:g}"
    done = folder / "complete"
    if not done.exists():
        for stale in folder.glob("*.jpg"):
            stale.unlink()
        decode(Path(video), start, seconds, folder, preserve_aspect=True)
        done.touch()
    files = sorted(folder.glob("*.jpg"))
    if not files:
        raise SystemExit("FFmpeg found no frames in that segment")
    return files
