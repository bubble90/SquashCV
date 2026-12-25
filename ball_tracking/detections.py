"""
What the ball detector reports for one video frame.
"""

from collections.abc import Sequence
from dataclasses import dataclass

# From this score a detection is trusted without support from the other camera
CONFIDENT_SCORE = 0.5


@dataclass(frozen=True)
class Detection:
    """
    One place in a frame where the ball may be. score is from 0 to 1.
    """

    pixel: tuple[float, float]
    score: float


@dataclass(frozen=True)
class FrameDetections:
    """
    All detections of one frame of one video, strongest first.
    """

    time_seconds: float
    detections: tuple[Detection, ...] = ()


def confident_pixel(detections: Sequence[Detection]) -> tuple[float, float] | None:
    """
    Find where the detector is confident that the ball is.

    Arguments:
    detections: (Sequence[Detection]) detections of one frame

    Return:
    (tuple[float, float] | None) pixel of the only confident detection. None if there is none, or
    if there are several, because then it is not clear which is the ball.
    """

    confident = [
        detection for detection in detections if detection.score >= CONFIDENT_SCORE
    ]
    return confident[0].pixel if len(confident) == 1 else None
