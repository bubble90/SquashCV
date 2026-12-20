"""Local Replay for one stationary camera and a folder of consecutive RGB images."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from ball_replay import BallReplay
from combined_replay import replay
from player_inference import PlayerDetectors
from predict import court_lock


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def measure(files, background, fps, *, ball_only=False):
    if len(files) < 5 or not (math.isfinite(fps) and fps > 0):
        raise ValueError("Use at least five frames and a positive, finite frame rate")
    first = rgb(files[0])
    if first.shape[0] > first.shape[1]:
        raise ValueError("Use landscape frames from a stationary camera")
    for path in files[1:]:
        with Image.open(path) as image:
            if image.size != first.shape[1::-1]:
                raise ValueError("All frames must have the same dimensions")
    if (
        abs(first.shape[1] / first.shape[0] - background.shape[1] / background.shape[0])
        > 0.005
    ):
        raise ValueError("Background must be aligned and have the same aspect ratio")
    matrix = None
    if not ball_only:
        matrix = court_lock(first)
        if matrix is None:
            raise ValueError(
                "Court Lock unavailable. Check court markings or run with --ball-only."
            )
        observations = replay(
            files,
            matrix,
            background,
            fps,
            detectors=PlayerDetectors(Path(__file__).resolve().parent),
        )
    else:
        observations = [dict(file=p.name, players=[]) for p in files]
    detector = BallReplay()
    history = deque(maxlen=5)
    previous = None
    for i, (file, row) in enumerate(zip(files, observations)):
        row.update(time_s=i / fps, ball=None)
        for player in row["players"]:
            player["distance_to_t_m"] = math.dist(player["floor"], (3.2, 5.465))
        history.append(rgb(file))
        if len(history) < 5:
            continue
        previous = detector.predict(list(history), background, previous)
        x, y, score = map(float, previous)
        if score >= 0.5:
            observations[i - 2]["ball"] = dict(pixel=[x, y], score=score)
    return dict(
        fps=fps,
        width=first.shape[1],
        height=first.shape[0],
        court_to_pixel=None if matrix is None else matrix.tolist(),
        frames=observations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ball-only", action="store_true")
    args = parser.parse_args()
    frames = sorted(
        p
        for p in args.frames.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
        and not p.name.startswith(".")
        and p.resolve() != args.background.resolve()
    )
    if args.out.resolve() in {p.resolve() for p in [args.background, *frames]}:
        parser.error("Choose an output file separate from the input images")
    prediction = measure(
        frames, rgb(args.background), args.fps, ball_only=args.ball_only
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prediction, allow_nan=False))
    print(f"Saved {len(frames)} frames to {args.out}")
