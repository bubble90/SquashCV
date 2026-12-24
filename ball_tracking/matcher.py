"""
Match the ball detections of two videos by time and turn them into 3D positions.
The cameras are not synchronised, so a ball seen by one camera becomes a line in the other image,
and the match is where the ball's path in that image crosses the line.
"""

import math
from collections import deque
from dataclasses import dataclass

from ball_tracking.geometry import (
    cross_line,
    epipolar_line,
    fundamental_matrix,
    inside_court,
    triangulate,
)

# Starting values, not tested on real footage

# Longest time between two detections joined into a path. At 30 fps this always allows two missed
# frames (a 0.10 s gap, give or take a millisecond) and never three (0.13 s).
MAX_GAP_SECONDS = 0.11

# How far from the frame's time a crossing may be
MAX_CROSSING_DELAY_SECONDS = 0.05

# Shallower crossings are too sensitive to detection error
MIN_CROSSING_ANGLE_DEGREES = 20

# Video needed around a frame, so its row does not depend on which worker was faster
CONTEXT_SECONDS = MAX_GAP_SECONDS + MAX_CROSSING_DELAY_SECONDS

# Status of a row: the crossing path is between neighbouring frames, or spans missed ones
MEASURED = "measured"
INTERPOLATED = "interpolated"


@dataclass(frozen=True)
class FrameDetection:
    """
    The ball in one frame of one video. pixel is None if the ball was not found.
    """

    time_seconds: float
    pixel: tuple[float, float] | None


@dataclass(frozen=True)
class BallRow:
    """
    The result for one frame of video A, timed on A's clock.
    Without a position, only the pixel of the unmatched detection is set.
    """

    time_seconds: float
    position_m: tuple[float, float, float] | None = None
    pixel_a: tuple[float, float] | None = None
    pixel_b: tuple[float, float] | None = None
    status: str | None = None


@dataclass(frozen=True)
class Crossing:
    """
    Where a ball path crosses an epipolar line.
    """

    pixel: tuple[float, float]
    angle_degrees: float
    status: str


def match_streams(detections_a, detections_b, offset_seconds, camera_a, camera_b):
    """
    Match two streams of detections, reading only as far ahead as each row needs.

    Arguments:
    detections_a: (Iterable[FrameDetection]) video A in time order, on its own clock
    detections_b: (Iterable[FrameDetection]) video B in time order, on its own clock
    offset_seconds: (float) clap time in B minus clap time in A
    camera_a: (Camera) calibration of camera A
    camera_b: (Camera) calibration of camera B

    Return:
    (Iterator[BallRow]) one row per frame of video A, in order
    """

    a_to_b = fundamental_matrix(camera_a, camera_b)
    streams = {"a": iter(detections_a), "b": iter(detections_b)}

    # Added to each video's times to put them on A's clock
    clock_shift = {"a": 0.0, "b": -offset_seconds}

    # Frames that the current row or a later one may need
    recent = {"a": [], "b": []}

    # Frames of A that have no row yet
    unmatched_a = deque()

    # Latest time read from each video, infinite once it has ended
    read_until = {"a": -math.inf, "b": -math.inf}

    while unmatched_a or read_until["a"] < math.inf:
        # The video that has been read less far, A if they are level
        if read_until["a"] <= read_until["b"]:
            behind = "a"
        else:
            behind = "b"

        # Both videos have been read far enough past the oldest frame of A to match it
        if (
            unmatched_a
            and read_until[behind] >= unmatched_a[0].time_seconds + CONTEXT_SECONDS
        ):
            yield match_frame(
                unmatched_a.popleft(),
                recent["a"],
                recent["b"],
                a_to_b,
                camera_a,
                camera_b,
            )
            continue

        # Read from the video that is behind, so buffers stay short and neither queue blocks
        detection = next(streams[behind], None)
        if detection is None:
            read_until[behind] = math.inf
            continue

        frame = FrameDetection(
            detection.time_seconds + clock_shift[behind], detection.pixel
        )
        recent[behind].append(frame)
        read_until[behind] = frame.time_seconds
        if behind == "a":
            unmatched_a.append(frame)

        # Drop frames too old for any later row
        if unmatched_a:
            next_row_time = unmatched_a[0].time_seconds
        else:
            next_row_time = read_until["a"]

        for frames in recent.values():
            old_count = 0
            while (
                old_count < len(frames)
                and frames[old_count].time_seconds < next_row_time - CONTEXT_SECONDS
            ):
                old_count += 1
            del frames[:old_count]


def match_frame(frame_a, frames_a, frames_b, a_to_b, camera_a, camera_b):
    """
    Compute the row for one frame of video A.

    Arguments:
    frame_a: (FrameDetection) the frame to match
    frames_a: (list[FrameDetection]) video A around that frame, on A's clock
    frames_b: (list[FrameDetection]) video B around that frame, on A's clock
    a_to_b: (np.ndarray) fundamental matrix from camera A to camera B
    camera_a: (Camera) calibration of camera A
    camera_b: (Camera) calibration of camera B

    Return:
    (BallRow) the 3D position, or only the unmatched pixel if there is no good match
    """

    time_seconds = frame_a.time_seconds

    if frame_a.pixel is not None:
        pixel_a = frame_a.pixel
        crossing = find_crossing(epipolar_line(a_to_b, pixel_a), frames_b, time_seconds)
        if crossing is None:
            pixel_b = None
        else:
            pixel_b = crossing.pixel

        unmatched_row = BallRow(time_seconds, pixel_a=pixel_a)
    else:
        # A missed the ball, so B gives the point and A the path
        pixel_b = nearest_detection(frames_b, time_seconds)
        if pixel_b is None:
            return BallRow(time_seconds)

        # The transpose maps pixels of B to lines in A
        crossing = find_crossing(
            epipolar_line(a_to_b.T, pixel_b), frames_a, time_seconds
        )
        if crossing is None:
            pixel_a = None
        else:
            pixel_a = crossing.pixel

        unmatched_row = BallRow(time_seconds, pixel_b=pixel_b)

    if crossing is None or crossing.angle_degrees < MIN_CROSSING_ANGLE_DEGREES:
        return unmatched_row

    position_m = triangulate(camera_a, camera_b, pixel_a, pixel_b)
    if not inside_court(position_m):
        return unmatched_row

    return BallRow(
        time_seconds, tuple(position_m.tolist()), pixel_a, pixel_b, crossing.status
    )


def find_crossing(line, frames, time_seconds):
    """
    Find where the ball's path crosses a line, closest in time to the frame.

    Arguments:
    line: (np.ndarray) epipolar line (a, b, c)
    frames: (list[FrameDetection]) frames of the other video in time order
    time_seconds: (float) time of the frame being matched

    Return:
    (Crossing | None) the closest crossing, or None if none is close enough in time
    """

    closest = None
    closest_delay = MAX_CROSSING_DELAY_SECONDS

    # Each path joins a detection to the previous one, skipping frames without the ball
    previous_index = None
    for end_index in range(len(frames)):
        end = frames[end_index]
        if end.pixel is None:
            continue

        start_index = previous_index
        previous_index = end_index
        if start_index is None:
            continue

        start = frames[start_index]
        duration = end.time_seconds - start.time_seconds
        if duration > MAX_GAP_SECONDS:
            continue

        crossed = cross_line(line, start.pixel, end.pixel)
        if crossed is None:
            continue

        fraction, angle_degrees = crossed
        crossing_time = start.time_seconds + fraction * duration
        delay = abs(crossing_time - time_seconds)

        if delay <= closest_delay:
            start_x, start_y = start.pixel
            end_x, end_y = end.pixel
            pixel = (
                start_x + fraction * (end_x - start_x),
                start_y + fraction * (end_y - start_y),
            )

            if end_index == start_index + 1:
                status = MEASURED
            else:
                status = INTERPOLATED

            closest = Crossing(pixel, angle_degrees, status)
            closest_delay = delay

    return closest


def nearest_detection(frames, time_seconds):
    """
    Find the detected pixel nearest to a moment, from the frames just before and after it.

    Arguments:
    frames: (list[FrameDetection]) frames of one video in time order
    time_seconds: (float) the moment, on the same clock

    Return:
    (tuple[float, float] | None) the pixel, or None if neither frame has a detection or the
    video does not cover this moment
    """

    # Index of the first frame at or after the moment
    after = 0
    while after < len(frames) and frames[after].time_seconds < time_seconds:
        after += 1
    if after == len(frames) or (after == 0 and frames[0].time_seconds > time_seconds):
        return None

    before = after - 1
    if before < 0:
        before = 0
    if frames[after].time_seconds - frames[before].time_seconds > MAX_GAP_SECONDS:
        return None

    # The earlier frame wins a tie
    nearest_pixel = None
    nearest_delay = math.inf
    for frame in frames[before : after + 1]:
        delay = abs(frame.time_seconds - time_seconds)
        if frame.pixel is not None and delay < nearest_delay:
            nearest_pixel = frame.pixel
            nearest_delay = delay

    return nearest_pixel
