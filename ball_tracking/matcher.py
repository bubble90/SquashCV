"""
Pair the detections of two videos by time.
The cameras do not film at the same instants, so for every frame of video A the detections of B are
interpolated between B's frames just before and after it. Two detections can only be the same ball
if B's lies on the epipolar line of A's. Every pair that does is kept, and tracker.py decides which
one is the ball.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from ball_tracking.detections import (
    CONFIDENT_SCORE,
    Detection,
    FrameDetections,
    confident_pixel,
)
from ball_tracking.geometry import (
    Camera,
    epipolar_line,
    fundamental_matrix,
    inside_court,
    triangulate,
)

# Farthest that B's detection may be from the epipolar line, in pixels at tracking size.
MAX_LINE_DISTANCE = 15

# What a pair's score loses per pixel of that distance
LINE_DISTANCE_COST = 0.05

# B is not interpolated between frames further apart than this. At 30 fps it allows one dropped frame.
MAX_FRAME_STEP_SECONDS = 0.07

# Farthest the ball moves between two frames of B, in pixels at tracking size
MAX_PIXELS_BETWEEN_FRAMES = 600


@dataclass(frozen=True)
class BallPair:
    """
    A detection in each video that could be the same ball, with its position on the court.
    """

    position_m: tuple[float, float, float]
    pixel_a: tuple[float, float]
    pixel_b: tuple[float, float]
    score: float


@dataclass(frozen=True)
class MatchedFrame:
    """
    One frame of video A with everything known about the ball at that moment, on A's clock.
    pixel_a and pixel_b are where each camera is confident of the ball on its own, or None.
    """

    time_seconds: float
    pairs: tuple[BallPair, ...] = ()
    pixel_a: tuple[float, float] | None = None
    pixel_b: tuple[float, float] | None = None


def match_frames(
    detections_a: Iterable[FrameDetections],
    detections_b: Iterable[FrameDetections],
    offset_seconds: float,
    camera_a: Camera,
    camera_b: Camera,
) -> Iterator[MatchedFrame]:
    """
    Match two streams of detections. B is only read until it has passed the current frame of A.

    Arguments:
    detections_a: (Iterable[FrameDetections]) video A in time order, on its own clock
    detections_b: (Iterable[FrameDetections]) video B in time order, on its own clock
    offset_seconds: (float) time of a sound in B minus its time in A
    camera_a: (Camera) calibration of camera A
    camera_b: (Camera) calibration of camera B

    Return:
    (Iterator[MatchedFrame]) one per frame of video A, in order
    """

    a_to_b = fundamental_matrix(camera_a, camera_b)
    frames_b = iter(detections_b)
    before, after = None, next(frames_b, None)

    for frame_a in detections_a:
        time_in_b = frame_a.time_seconds + offset_seconds
        while after is not None and after.time_seconds < time_in_b:
            before, after = after, next(frames_b, None)

        moving_b = interpolate_detections(before, after, time_in_b)
        pairs = []
        for detection_a in frame_a.detections:
            line = epipolar_line(a_to_b, detection_a.pixel)
            for detection_b in moving_b:
                pair = pair_up(detection_a, detection_b, line, camera_a, camera_b)
                if pair is not None:
                    pairs.append(pair)

        yield MatchedFrame(
            frame_a.time_seconds,
            tuple(pairs),
            confident_pixel(frame_a.detections),
            confident_pixel(moving_b),
        )


def interpolate_detections(
    before: FrameDetections | None, after: FrameDetections | None, time_seconds: float
) -> list[Detection]:
    """
    Estimate where the detections of one video were between two of its frames.

    Arguments:
    before, after: (FrameDetections | None) the frames around the moment, None if there is none
    time_seconds: (float) the moment, on the same clock

    Return:
    (list[Detection]) one for every way to join a detection before to one after
    """

    if after is not None and after.time_seconds == time_seconds:
        return list(after.detections)
    if before is None or after is None:
        return []
    duration = after.time_seconds - before.time_seconds
    if duration > MAX_FRAME_STEP_SECONDS:
        return []

    fraction = (time_seconds - before.time_seconds) / duration
    interpolated = []
    for start in before.detections:
        for end in after.detections:
            if math.dist(start.pixel, end.pixel) > MAX_PIXELS_BETWEEN_FRAMES:
                continue
            x, y = (
                start_value + fraction * (end_value - start_value)
                for start_value, end_value in zip(start.pixel, end.pixel)
            )
            # A path is only as certain as its weaker end
            interpolated.append(Detection((x, y), min(start.score, end.score)))
    return interpolated


def pair_up(
    detection_a: Detection,
    detection_b: Detection,
    line: np.ndarray,
    camera_a: Camera,
    camera_b: Camera,
) -> BallPair | None:
    """
    Combine a detection of each video, if they can be the same ball.

    Arguments:
    detection_a, detection_b: (Detection) detections at the same moment
    line: (np.ndarray) epipolar line of detection_a in video B
    camera_a, camera_b: (Camera) calibrations

    Return:
    (BallPair | None) the pair, or None if it cannot be the ball
    """

    # Weak detections are often a hand or a door bolt, so one camera has to be confident
    if max(detection_a.score, detection_b.score) < CONFIDENT_SCORE:
        return None
    x, y = detection_b.pixel
    line_distance = abs(line @ [x, y, 1.0])
    if line_distance > MAX_LINE_DISTANCE:
        return None
    position_m = triangulate(camera_a, camera_b, detection_a.pixel, detection_b.pixel)
    if not inside_court(position_m):
        return None
    score = detection_a.score + detection_b.score - LINE_DISTANCE_COST * line_distance
    return BallPair(
        tuple(position_m.tolist()), detection_a.pixel, detection_b.pixel, float(score)
    )
