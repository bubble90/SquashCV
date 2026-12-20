"""Decode a stretch of video to 30 fps JPEG frames with FFmpeg."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def decode(path, start, seconds, directory, *, preserve_aspect=False):
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-ss",
            str(start),
            "-i",
            str(path),
            "-t",
            str(seconds),
            "-an",
            "-vf",
            "fps=30,scale=1920:1920:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=area"
            if preserve_aspect
            else "fps=30,scale=1920:1080:flags=area",
            "-q:v",
            "1",
            "-start_number",
            "0",
            str(directory / "%06d.jpg"),
        ],
        check=True,
    )
    return sorted(directory.glob("*.jpg"))
