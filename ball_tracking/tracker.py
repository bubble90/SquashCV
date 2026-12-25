"""
Follow the ball through time and give one row per frame of video A.
1. match_frames lists every pair of detections that could be the ball.
2. choose_path picks the pairs that make the most believable path through the court.
3. fill_gaps estimates the position where a camera lost the ball for a short time.
Rows come out about two seconds after their frame is read, because both steps look ahead.
"""

import math
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from itertools import chain, pairwise

import numpy as np

from ball_tracking.detections import FrameDetections
from ball_tracking.geometry import Camera, project_to_pixel, sight_line
from ball_tracking.matcher import BallPair, MatchedFrame, match_frames
from ball_tracking.path_filling import fill_path

# Longest time without a pair that is filled in.
MAX_GAP_SECONDS = 1.0

# A pair is chosen once the path has been followed this much further. It may not be shorter than
# MAX_GAP_SECONDS, or a path could not be continued after a gap.
LOOKAHEAD_SECONDS = 1.0

# Longest time between reading a frame and its row
MAX_DELAY_SECONDS = LOOKAHEAD_SECONDS + MAX_GAP_SECONDS

# Faster than any squash shot. The slack is for errors in the positions.
MAX_BALL_SPEED = 60.0  # metres per second
POSITION_SLACK_M = 0.3

# What a path's score loses per metre and per second between two pairs. A pair adds up to 2, so a
# false detection far from the path costs more than it brings.
COST_PER_METRE = 0.25
COST_PER_SECOND = 1.5

# Status of a row: a pair of detections, or an estimate between two of them
MEASURED = "measured"
INTERPOLATED = "interpolated"


@dataclass(frozen=True)
class BallRow:
    """
    The result for one frame of video A, timed on A's clock.
    Without a position, the pixels are those of a camera that is confident on its own, if any.
    """

    time_seconds: float
    position_m: tuple[float, float, float] | None = None
    pixel_a: tuple[float, float] | None = None
    pixel_b: tuple[float, float] | None = None
    status: str | None = None


@dataclass(eq=False)
class PathNode:
    """
    A pair with the best path that ends in it.
    """

    time_seconds: float
    pair: BallPair
    path_score: float
    previous: PathNode | None = field(default=None, repr=False)


def track_streams(
    detections_a: Iterable[FrameDetections],
    detections_b: Iterable[FrameDetections],
    offset_seconds: float,
    camera_a: Camera,
    camera_b: Camera,
) -> Iterator[BallRow]:
    """
    Track the ball in two streams of detections.

    Arguments:
    detections_a: (Iterable[FrameDetections]) video A in time order, on its own clock
    detections_b: (Iterable[FrameDetections]) video B in time order, on its own clock
    offset_seconds: (float) time of a sound in B minus its time in A
    camera_a: (Camera) calibration of camera A
    camera_b: (Camera) calibration of camera B

    Return:
    (Iterator[BallRow]) one row per frame of video A, in order
    """

    frames = match_frames(
        detections_a, detections_b, offset_seconds, camera_a, camera_b
    )
    return fill_gaps(choose_path(frames), camera_a, camera_b)


def choose_path(
    frames: Iterable[MatchedFrame],
) -> Iterator[tuple[MatchedFrame, BallPair | None]]:
    """
    Choose which pair of every frame is the ball.

    Arguments:
    frames: (Iterable[MatchedFrame]) frames in time order

    Return:
    (Iterator[tuple]) each MatchedFrame with its chosen BallPair, or None if there is none
    """

    # The newest frames with their nodes, oldest first
    window: deque[tuple[MatchedFrame, list[PathNode]]] = deque()
    last_chosen = None
    # None marks the end, where every frame left in the window is settled
    for frame in chain(frames, [None]):
        if frame is None:
            settle_before = math.inf
        else:
            settle_before = frame.time_seconds - LOOKAHEAD_SECONDS
            earlier_nodes = [node for _, nodes in window for node in nodes]
            nodes = [
                extend_best_path(frame.time_seconds, pair, earlier_nodes)
                for pair in frame.pairs
            ]
            window.append((frame, nodes))

        while window and window[0][0].time_seconds < settle_before:
            settled_frame, chosen = settle_oldest_frame(window, last_chosen)
            if chosen is None:
                yield settled_frame, None
            else:
                last_chosen = chosen
                yield settled_frame, chosen.pair


def extend_best_path(
    time_seconds: float, pair: BallPair, earlier_nodes: Iterable[PathNode]
) -> PathNode:
    """
    Find the best path that a pair can continue.

    Arguments:
    time_seconds: (float) time of the pair
    pair: (BallPair) the pair
    earlier_nodes: (Iterable[PathNode]) nodes of earlier frames

    Return:
    (PathNode) the pair's node. It starts a new path if it cannot continue one.
    """

    best_score, best_previous = 0.0, None
    for node in earlier_nodes:
        duration = time_seconds - node.time_seconds
        distance_m = math.dist(pair.position_m, node.pair.position_m)
        if (
            duration > MAX_GAP_SECONDS
            or distance_m > MAX_BALL_SPEED * duration + POSITION_SLACK_M
        ):
            continue
        score = (
            node.path_score - COST_PER_METRE * distance_m - COST_PER_SECOND * duration
        )
        if score > best_score:
            best_score, best_previous = score, node
    return PathNode(time_seconds, pair, best_score + pair.score, best_previous)


def settle_oldest_frame(
    window: deque[tuple[MatchedFrame, list[PathNode]]], last_chosen: PathNode | None
) -> tuple[MatchedFrame, PathNode | None]:
    """
    Remove the oldest frame and choose its node, from the best path through the window.

    Arguments:
    window: (deque) frames with their nodes, oldest first
    last_chosen: (PathNode | None) the node chosen most recently

    Return:
    (tuple) the MatchedFrame, and its PathNode or None
    """

    node = max(
        (node for _, nodes in window for node in nodes),
        key=lambda node: node.path_score,
        default=None,
    )
    oldest_frame, oldest_nodes = window.popleft()
    while node is not None and node.time_seconds > oldest_frame.time_seconds:
        node = node.previous
    # The path can jump over this frame, to a pair of an earlier one
    if node is not None and node.time_seconds < oldest_frame.time_seconds:
        node = None

    # Nothing goes back past this frame any more, so let the memory of older ones go
    for oldest_node in oldest_nodes:
        oldest_node.previous = None

    # Drop the paths that contradict the choice, or the ball could jump to one of them later
    kept_start = node or last_chosen
    for _, nodes in window:
        nodes[:] = [
            other
            for other in nodes
            if (start := path_start(other)) is kept_start
            or start.time_seconds > oldest_frame.time_seconds
        ]
    return oldest_frame, node


def path_start(node: PathNode) -> PathNode:
    """
    Follow a path back to its first node that is still remembered.
    """

    while node.previous is not None:
        node = node.previous
    return node


# Filling the gaps


def fill_gaps(
    chosen_frames: Iterable[tuple[MatchedFrame, BallPair | None]],
    camera_a: Camera,
    camera_b: Camera,
) -> Iterator[BallRow]:
    """
    Turn chosen pairs into rows, and estimate the positions between them in short gaps.

    Arguments:
    chosen_frames: (Iterable[tuple]) output of choose_path
    camera_a, camera_b: (Camera) calibrations

    Return:
    (Iterator[BallRow]) one row per frame, in order
    """

    # Two rows on each side of a gap show how fast the ball enters and leaves it
    rows_before: deque[BallRow] = deque(maxlen=2)
    gap: list[MatchedFrame] = []
    # Follows the last frame, so that every frame has a next one
    end = (MatchedFrame(math.inf), None)
    for (frame, pair), (next_frame, next_pair) in pairwise(chain(chosen_frames, [end])):
        if pair is None:
            gap.append(frame)
            if (
                not rows_before
                or frame.time_seconds - rows_before[-1].time_seconds > MAX_GAP_SECONDS
            ):
                yield from map(empty_row, gap)
                gap.clear()
                rows_before.clear()
            continue

        row = measured_row(frame, pair)
        if gap and row.time_seconds - rows_before[-1].time_seconds > MAX_GAP_SECONDS:
            yield from map(empty_row, gap)
            gap.clear()
        if gap:
            rows_after = [row]
            if next_pair is not None:
                rows_after.append(measured_row(next_frame, next_pair))
            filled_rows = fill_gap(rows_before, gap, rows_after, camera_a, camera_b)
            yield from filled_rows
            rows_before.extend(filled_rows)
            gap.clear()
        yield row
        rows_before.append(row)
    yield from map(empty_row, gap)


def fill_gap(
    rows_before: Sequence[BallRow],
    gap: list[MatchedFrame],
    rows_after: Sequence[BallRow],
    camera_a: Camera,
    camera_b: Camera,
) -> list[BallRow]:
    """
    Estimate the positions in a gap.

    Arguments:
    rows_before, rows_after: (Sequence[BallRow]) one or two rows with positions on each side
    gap: (list[MatchedFrame]) the frames in between
    camera_a, camera_b: (Camera) calibrations

    Return:
    (list[BallRow]) one row per frame of the gap
    """

    sight_lines = {}
    for index, frame in enumerate(gap, start=len(rows_before)):
        # If both cameras are confident but did not pair up, one is wrong and we cannot tell which
        if frame.pixel_a is not None and frame.pixel_b is None:
            sight_lines[index] = sight_line(camera_a, frame.pixel_a)
        elif frame.pixel_b is not None and frame.pixel_a is None:
            sight_lines[index] = sight_line(camera_b, frame.pixel_b)

    positions_m = fill_path(
        np.array([item.time_seconds for item in (*rows_before, *gap, *rows_after)]),
        np.array([row.position_m for row in rows_before]),
        np.array([row.position_m for row in rows_after]),
        sight_lines,
    )
    return [
        BallRow(
            frame.time_seconds,
            tuple(position_m.tolist()),
            project_to_pixel(camera_a, position_m),
            project_to_pixel(camera_b, position_m),
            INTERPOLATED,
        )
        for frame, position_m in zip(gap, positions_m)
    ]


def measured_row(frame: MatchedFrame, pair: BallPair) -> BallRow:
    """
    Make the row of a frame with a chosen pair.
    """

    return BallRow(
        frame.time_seconds, pair.position_m, pair.pixel_a, pair.pixel_b, MEASURED
    )


def empty_row(frame: MatchedFrame) -> BallRow:
    """
    Make the row of a frame without a position.
    """

    return BallRow(frame.time_seconds, pixel_a=frame.pixel_a, pixel_b=frame.pixel_b)
