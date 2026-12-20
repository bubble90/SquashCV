"""Overlay SquashKit ball positions on the source video.

Detected positions are green, interpolated ("filled") ones are orange.
JSON coordinates are in the 1920 px analysis frame, so they are scaled to the
source video's resolution. Only the analysed segment is written.
"""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2 as cv

DETECTED = (0, 255, 0)  # BGR green
FILLED = (0, 140, 255)  # BGR orange
FPS_JSON = 30


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("json", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trail", type=int, default=10, help="trail length in frames")
    p.add_argument("--radius", type=int, default=12, help="marker radius in px")
    args = p.parse_args()

    data = json.loads(args.json.read_text())
    frames = data["frames"]
    start = data["start_s"]

    cap = cv.VideoCapture(str(args.video))
    if not cap.isOpened():
        p.error("Could not open video")
    fps = cap.get(cv.CAP_PROP_FPS) or FPS_JSON
    vw = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    scale = vw / data["width"]
    cap.set(cv.CAP_PROP_POS_FRAMES, round(start * fps))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv.VideoWriter(
        str(args.out), cv.VideoWriter_fourcc(*"mp4v"), fps, (vw, vh)
    )
    duration = len(frames) / FPS_JSON
    trail = deque(maxlen=args.trail)
    last = -1
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        t = n / fps
        n += 1
        if t >= duration:
            break
        i = min(int(t * FPS_JSON), len(frames) - 1)
        if i != last:  # advance the trail once per analysis frame
            last = i
            ball = frames[i]["ball"]
            trail.append(
                None
                if ball is None
                else (
                    (round(ball["pixel"][0] * scale), round(ball["pixel"][1] * scale)),
                    bool(ball.get("filled")),
                )
            )
        # Trail first, so the current marker is drawn on top.
        pts = [q for q in trail]
        for a, b in zip(pts, pts[1:]):
            if a and b:
                cv.line(img, a[0], b[0], FILLED if b[1] else DETECTED, 2, cv.LINE_AA)
        if pts and pts[-1]:
            (x, y), filled = pts[-1]
            cv.circle(img, (x, y), args.radius, FILLED if filled else DETECTED, 2, cv.LINE_AA)
        label = f"t={start + t:6.2f}s"
        cv.putText(img, label, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv.LINE_AA)
        writer.write(img)
    writer.release()
    cap.release()
    print(f"wrote {n} frames to {args.out}")


if __name__ == "__main__":
    main()
