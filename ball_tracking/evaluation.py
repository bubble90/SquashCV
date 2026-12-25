"""Pure logic for the ball evaluation: which frames to label, label files and scoring.

All positions are pixels of the decoded frame, which has a 1920 px long side.
A label is `[x, y]` for a visible ball or `None` when there is no ball to see.
Frames the labeller was unsure about are stored as "unsure" and never scored.
"""

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

UNSURE: Literal["unsure"] = "unsure"

type Label = Sequence[float] | Literal["unsure"] | None


def clip_frames(
    frame_count: int, clips: int, clip_length: int, margin: int = 2
) -> list[int]:
    """Frame indices of `clips` short runs spread evenly over the segment.

    Runs of consecutive frames, rather than single frames, show how each method
    behaves through a stretch of flight. `margin` skips the first and last frames,
    which have no five-frame window and so no prediction from any method.
    """
    usable = frame_count - 2 * margin
    if clips < 1 or clip_length < 1 or clips * clip_length > usable:
        raise ValueError("The clips do not fit in the segment")
    slot = usable / clips
    frames = []
    for clip in range(clips):
        first = margin + int(clip * slot + (slot - clip_length) / 2)
        frames.extend(range(first, first + clip_length))
    return frames


def save_json(path: str | Path, data: Any) -> None:
    """Write through a temporary file so an interrupted save cannot lose labels."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False))
    temporary.replace(path)


def score(
    labels: Mapping[str, Label],
    predictions: Sequence[Sequence[float] | None],
    tolerance: float,
) -> dict[str, int]:
    """Count outcomes over the labelled frames.

    `labels` maps frame index to a label. `predictions` is indexed by frame and
    holds `[x, y]` or `None`. A position further than `tolerance` pixels from a
    visible ball is "wrong", and any position on a ball-free frame is "false".
    """
    counts = {"visible": 0, "hit": 0, "wrong": 0, "missed": 0, "empty": 0, "false": 0}
    for frame, label in labels.items():
        if label == UNSURE:
            continue
        predicted = predictions[int(frame)]
        if label is None:
            counts["empty"] += 1
            counts["false"] += predicted is not None
            continue
        counts["visible"] += 1
        if predicted is None:
            counts["missed"] += 1
        elif math.dist(predicted, label) <= tolerance:
            counts["hit"] += 1
        else:
            counts["wrong"] += 1
    return counts


def above(
    peaks: Iterable[Sequence[float] | None], threshold: float
) -> list[Sequence[float] | None]:
    """Turn per-frame `[x, y, score]` (or None) into positions at a score threshold."""
    return [None if p is None or p[2] < threshold else p[:2] for p in peaks]
