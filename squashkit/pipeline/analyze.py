"""Analyze a local squash clip: court, both players and the ball, club or broadcast."""

import argparse
import json
import subprocess
import tempfile
from collections import deque
from pathlib import Path

import cv2 as cv
import numpy as np

from .adaptive import Pan
from .camera import shots
from .extract import decode
from .fusion import Fusion
from .rtmo import Pose
from .tracking import Shot, candidates
from .trajectory import link


def _finish_run(frames, run):
    if run:
        indices, candidates = zip(*run)
        for index, ball in zip(indices, link(candidates), strict=True):
            frames[index]["ball"] = ball
        run.clear()


def analyze(files, start=0, *, ball_only=False):
    """One pipeline for every clip. `ball_only` skips the court and the players."""
    if not files:
        raise ValueError("No frames in segment")
    detector = Fusion()
    pose = None if ball_only else Pose()
    height, width = cv.imread(str(files[0]), 0).shape if ball_only else (1080, 1920)
    frames = []
    segments = []
    for shot, (first, end, h, method) in enumerate(
        shots(files, ball_only=ball_only, adaptive=not ball_only)
    ):
        segments.append(
            {
                "start": first,
                "end": end,
                "method": method,
                "court_to_pixel": None if h is None else h.tolist(),
            }
        )
        moving = method == "moving"
        if moving:
            pan = Pan()
            segments[-1]["calibrated_frames"] = 0
        # Identities are decided per shot once all its detections are in.
        tracker = Shot()
        window = deque(maxlen=5)
        run = []

        if h is not None:
            inverse = np.linalg.inv(h)
        for i in range(first, end):
            frame = {
                "time_s": i / 30,
                "source_time_s": start + i / 30,
                "shot": shot,
                "players": [],
                "ball": None,
            }
            frames.append(frame)
            if h is None and not ball_only and not moving:
                continue
            image = cv.imread(str(files[i]))
            if moving:
                matrix, fit_method = pan.step(cv.cvtColor(image, cv.COLOR_BGR2RGB))
                frame["calibration"] = fit_method
                frame["court_to_pixel"] = None if matrix is None else matrix.tolist()
                if matrix is None:
                    _finish_run(frames, run)
                    window.clear()
                    continue
                segments[-1]["calibrated_frames"] += 1
                inverse = np.linalg.inv(matrix)
            if not ball_only:
                found = candidates(image, pose(image), inverse)
                frame["players"] = tracker.step(i, found)
            window.append(image)
            if len(window) == 5:
                run.append((i - 2, detector.ranked(window)))
        if not ball_only:
            for i, players in tracker.finish().items():
                frames[i]["players"] = players
        _finish_run(frames, run)
    return {
        "ball_detector": "fusion",
        **(
            {}
            if ball_only
            else {"player_tracker": "shot-level", "pose_model": "rtmo-t"}
        ),
        "fps": 30,
        "width": width,
        "height": height,
        "start_s": start,
        "shots": segments,
        "court_to_pixel": segments[0]["court_to_pixel"] if len(segments) == 1 else None,
        "frames": frames,
    }


def calibrated(data):
    return sum(
        s.get(
            "calibrated_frames",
            s["end"] - s["start"] if s["court_to_pixel"] is not None else 0,
        )
        for s in data["shots"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (
        args.video.is_file()
        and np.isfinite(args.start)
        and args.start >= 0
        and 0.2 <= args.seconds <= 120
    ):
        parser.error("Choose an existing video, nonnegative start and 0.2–120 seconds")
    if args.out.suffix != ".json" or args.out.exists():
        parser.error("Choose a new .json output")
    cap = cv.VideoCapture(str(args.video))
    w, h = cap.get(cv.CAP_PROP_FRAME_WIDTH), cap.get(cv.CAP_PROP_FRAME_HEIGHT)
    count, rate = cap.get(cv.CAP_PROP_FRAME_COUNT), cap.get(cv.CAP_PROP_FPS)
    cap.release()
    if count > 0 and rate > 0 and args.start >= count / rate:
        parser.error("--start is past the end of the video")
    if h <= 0:
        parser.error("Could not read the video")
    # Court and player tracking need a landscape 16:9 view. Anything else,
    # including portrait phone footage, gets ball positions only.
    ball_only = abs(w / h - 16 / 9) > 0.01
    with tempfile.TemporaryDirectory() as folder:
        try:
            files = decode(
                args.video,
                args.start,
                args.seconds,
                Path(folder),
                preserve_aspect=ball_only,
            )
        except subprocess.CalledProcessError:
            files = []
        if not files:
            parser.error("FFmpeg found no frames there. Check --start and the video.")
        data = analyze(files, args.start, ball_only=ball_only)
        if not ball_only and not calibrated(data):
            # No court found anywhere in the clip. Still report the ball.
            data = analyze(files, args.start, ball_only=True)
            ball_only = True
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out:
        json.dump(data, out, allow_nan=False)
    print(
        len(data["frames"]),
        "frames,",
        len(data["shots"]),
        "shots,",
        calibrated(data),
        "calibrated frames,",
        sum(f["ball"] is not None for f in data["frames"]),
        "ball positions" + (" (ball only, no court)" if ball_only else ""),
    )


if __name__ == "__main__":
    main()
