"""Click the ball in sampled frames of a recording.

uv run python -m ball_tracking.label_ball recordings/clip.mov --start 10 --seconds 52

Click the centre of the ball (the middle of the streak if it is blurred). The
next frame opens automatically. Model predictions are deliberately not shown.

    n  no ball visible        u  unsure, do not score
    a  previous frame         d  next frame
    q  quit (every label is saved as you make it)

Press u for a ball lying dead on the floor: the pipeline drops it on purpose.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2 as cv
import numpy as np

from ball_tracking.evaluation import UNSURE, clip_frames, save_json
from ball_tracking.frames import evaluation_folder, load_frames

MAX_WIDTH, MAX_HEIGHT = 1200, 800
ZOOM = 5
ZOOM_RADIUS = 30  # display pixels shown in the magnifier
PANEL_WIDTH = 2 * ZOOM_RADIUS * ZOOM
CAPTION_HEIGHT = 32


def display_scale(width: int, height: int) -> float:
    """Fit landscape and portrait frames on a laptop screen."""
    return min(MAX_WIDTH / width, MAX_HEIGHT / height)


def draw(
    image: np.ndarray,
    label: list[int] | str | None,
    cursor: tuple[int, int],
    caption: str,
) -> np.ndarray:
    """The frame with its saved label, plus a magnifier and caption beside it.

    Nothing covers the frame, so the ball can never be hidden. The frame stays at
    the top left, which keeps window and frame coordinates the same.
    """
    height, width = image.shape[:2]
    canvas = cv.copyMakeBorder(
        image, 0, CAPTION_HEIGHT, 0, PANEL_WIDTH, cv.BORDER_CONSTANT
    )
    if isinstance(label, list):
        cv.circle(canvas, label, 12, (0, 255, 0), 1)
    x, y = cursor
    padded = cv.copyMakeBorder(
        image, ZOOM_RADIUS, ZOOM_RADIUS, ZOOM_RADIUS, ZOOM_RADIUS, cv.BORDER_CONSTANT
    )
    crop = padded[y : y + 2 * ZOOM_RADIUS, x : x + 2 * ZOOM_RADIUS]
    loupe = cv.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv.INTER_NEAREST)
    size = loupe.shape[0]
    cv.drawMarker(loupe, (size // 2, size // 2), (0, 255, 0), cv.MARKER_CROSS, 20, 1)
    canvas[:size, width : width + size] = loupe
    origin = (12, height + CAPTION_HEIGHT - 10)
    cv.putText(canvas, caption, origin, cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255))
    return canvas


def label(
    files: list[Path], frames: list[int], data: dict[str, Any], path: Path
) -> None:
    """Run the labelling window until every frame is seen or the user quits."""
    labels = data["labels"]
    todo = [i for i, frame in enumerate(frames) if str(frame) not in labels]
    position = todo[0] if todo else 0
    state: dict[str, Any] = {"cursor": (0, 0), "shape": (0, 0)}

    def mouse(event: int, x: int, y: int, *_: Any) -> None:
        height, width = state["shape"]
        # Ignore the magnifier, the caption and drags outside the window.
        if not (0 <= x < width and 0 <= y < height):
            return
        state["cursor"] = (x, y)
        if event == cv.EVENT_LBUTTONDOWN:
            state["click"] = (x, y)

    window = "label ball"
    cv.namedWindow(window)
    cv.setMouseCallback(window, mouse)
    shown = None
    while 0 <= position < len(frames):
        frame = frames[position]
        if shown != frame:
            full = cv.imread(str(files[frame]))
            if full is None:
                raise SystemExit(f"Could not read {files[frame]}")
            scale = display_scale(full.shape[1], full.shape[0])
            image = cv.resize(
                full, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )
            state["shape"] = image.shape[:2]
            shown = frame
        saved = labels.get(str(frame))
        marker = [round(v * scale) for v in saved] if isinstance(saved, list) else saved
        status = "no label" if str(frame) not in labels else saved or "no ball"
        caption = (
            f"{position + 1}/{len(frames)}  {status if isinstance(status, str) else 'ball'}"
            "  |  click=ball  n=none  u=unsure  a/d=back/next  q=quit"
        )
        cv.imshow(window, draw(image, marker, state["cursor"], caption))
        key = cv.waitKey(20) & 0xFF
        click = state.pop("click", None)
        if click or key in (ord("n"), ord("u")):
            if click:
                labels[str(frame)] = [round(v / scale, 1) for v in click]
            else:
                labels[str(frame)] = None if key == ord("n") else UNSURE
            save_json(path, data)
            position += 1
        elif key == ord("d"):
            position = min(position + 1, len(frames) - 1)
        elif key == ord("a"):
            position = max(position - 1, 0)
        elif key == ord("q") or cv.getWindowProperty(window, cv.WND_PROP_VISIBLE) < 1:
            break
    cv.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--clips", type=int, default=8)
    parser.add_argument("--clip-length", type=int, default=40)
    args = parser.parse_args()
    files = load_frames(args.video, args.start, args.seconds)
    path = evaluation_folder(args.video) / "labels.json"
    segment = {"start_s": args.start, "seconds": args.seconds}
    if path.exists():
        data = json.loads(path.read_text())
        if data["segment"] != segment:
            parser.error(f"{path} was labelled for {data['segment']}, not {segment}")
    else:
        data = {"segment": segment, "labels": {}}
    frames = clip_frames(len(files), args.clips, args.clip_length)
    label(files, frames, data, path)
    done = sum(str(f) in data["labels"] for f in frames)
    print(f"{done} of {len(frames)} frames labelled in {path}")


if __name__ == "__main__":
    main()
