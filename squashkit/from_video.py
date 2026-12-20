"""Measure a short segment of a local landscape Recording with FFmpeg and ONNX Runtime."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from replay import measure, rgb


def extract(source, dest, start, duration, fps):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.6f}",
            "-i",
            str(source),
            "-t",
            f"{duration:.6f}",
            "-an",
            "-vf",
            f"fps={fps:.9g},scale=1920:-2:flags=area",
            "-q:v",
            "2",
            str(dest),
        ],
        check=True,
    )


def run(args):
    if not args.recording.is_file():
        raise ValueError("Choose an existing local video file")
    args.recording = args.recording.resolve()
    start = args.start
    if not math.isfinite(start) or start < 3:
        raise ValueError(
            "Leave at least three seconds before the segment for the background"
        )
    if not 0.2 <= args.seconds <= 60:
        raise ValueError("Choose 0.2 to 60 seconds per Replay")
    if args.out.resolve() == args.recording.resolve():
        raise ValueError("Choose a separate output file")
    with tempfile.TemporaryDirectory(prefix="rallyiq-") as folder:
        directory = Path(folder)
        length = min(start, 22.0)
        extract(
            args.recording,
            directory / "bg%03d.jpg",
            start - length,
            length,
            11 / length,
        )
        earlier = [rgb(f) for f in sorted(directory.glob("bg*.jpg"))]
        if len(earlier) < 3 or earlier[0].shape[0] > earlier[0].shape[1]:
            raise ValueError(
                "Use a landscape Recording with an earlier view of the court"
            )
        # Work in short strips to limit the size of the median calculation.
        background = np.concatenate(
            [
                np.median([p[i : i + 48] for p in earlier], axis=0).astype(np.uint8)
                for i in range(0, len(earlier[0]), 48)
            ]
        )
        del earlier
        extract(args.recording, directory / "f%05d.jpg", start, args.seconds, 30)
        files = sorted(directory.glob("f*.jpg"))
        result = measure(files, background, 30, ball_only=args.ball_only)
        result["start_s"] = start
        for frame in result["frames"]:
            frame["source_time_s"] = start + frame["time_s"]
        payload = json.dumps(result, allow_nan=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(payload)
    print(f"Saved {len(files)} frames to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ball-only", action="store_true")
    run(parser.parse_args())
