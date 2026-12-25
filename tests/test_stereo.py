"""Tests for the two-camera geometry and tracking, with two synthetic cameras."""

import itertools

import cv2
import numpy as np
import pytest

from ball_tracking.detections import Detection, FrameDetections, confident_pixel
from ball_tracking.display import MAX_WAITING_FRAMES
from ball_tracking.geometry import (
    Camera,
    epipolar_line,
    fundamental_matrix,
    inside_court,
    project_to_pixel,
    scaled_camera,
    sight_line,
    triangulate,
)
from ball_tracking.matcher import match_frames
from ball_tracking.path_filling import fill_path
from ball_tracking.tracker import (
    INTERPOLATED,
    MAX_BALL_SPEED,
    MAX_DELAY_SECONDS,
    MEASURED,
    POSITION_SLACK_M,
    choose_path,
    track_streams,
)

FRAME_WIDTH, FRAME_HEIGHT = 1920, 1080
FOCAL_LENGTH = 1000.0
FRAME_SECONDS_A = 1 / 30
FRAME_SECONDS_B = 1 / 29.6  # not the same rate as A, as with real recordings
FIRST_TIME_B = 0.007  # B's frames fall between A's
OFFSET = 2.5  # B started recording earlier than A
FLIGHT_SECONDS = 2.0


def synthetic_camera(position_m, target_m):
    """A level camera at `position_m` that looks at `target_m`."""
    position_m = np.array(position_m)
    forward = np.array(target_m) - position_m
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    intrinsics = np.array(
        [
            [FOCAL_LENGTH, 0, (FRAME_WIDTH - 1) / 2],
            [0, FOCAL_LENGTH, (FRAME_HEIGHT - 1) / 2],
            [0, 0, 1],
        ]
    )
    return Camera(intrinsics, rotation, -rotation @ position_m)


CAMERA_A = synthetic_camera((0.5, -2.0, 3.0), (3.2, 6.0, 1.0))
CAMERA_B = synthetic_camera((5.9, -2.5, 3.5), (3.2, 6.0, 1.0))


def lob(time_seconds):
    """A ball in free flight for FLIGHT_SECONDS."""
    return np.array(
        [
            1.5 + 1.5 * time_seconds,
            3.0 + 2.5 * time_seconds,
            0.3 + 10.0 * time_seconds - 4.905 * time_seconds**2,
        ]
    )


def roll(time_seconds):
    """A ball that rolls slowly along the floor, parallel to the line between the cameras."""
    return np.array([1.0 + 1.2 * time_seconds, 4.0, 0.02])


def still(time_seconds):
    return np.array([3.0, 4.0, 0.02])


def shot(time_seconds):
    """A ball that is hit at 1 s, and then goes back faster than it came."""
    after_hit = time_seconds - 1
    if after_hit < 0:
        height_m = 0.8 - 4.905 * time_seconds * after_hit
        return np.array([3.0, 3.0 - 5.0 * after_hit, height_m])
    height_m = 0.8 + 4.905 * after_hit * (1 - after_hit)
    return np.array([3.0 + 2.0 * after_hit, 3.0 + 6.0 * after_hit, height_m])


def pixel_of(camera, position_m):
    return project_to_pixel(camera, np.array(position_m, dtype=float))


def film(
    camera,
    flight,
    first_time=0.0,
    frame_seconds=FRAME_SECONDS_A,
    duration=FLIGHT_SECONDS,
    hidden=(),
    clock_offset=0.0,
    score=0.9,
):
    """Detections of a flight. Frames with a true time in a `hidden` interval have none."""
    frames = []
    for time in np.arange(first_time, duration, frame_seconds):
        is_hidden = any(start <= time < end for start, end in hidden)
        detections = (
            () if is_hidden else (Detection(pixel_of(camera, flight(time)), score),)
        )
        frames.append(FrameDetections(float(time) + clock_offset, detections))
    return frames


def film_b(flight, **options):
    return film(
        CAMERA_B, flight, FIRST_TIME_B, FRAME_SECONDS_B, clock_offset=OFFSET, **options
    )


def track(frames_a, frames_b, offset=OFFSET):
    rows = list(track_streams(frames_a, frames_b, offset, CAMERA_A, CAMERA_B))
    assert [row.time_seconds for row in rows] == [
        frame.time_seconds for frame in frames_a
    ]
    return rows


def rows_between(rows, start, end):
    return [row for row in rows if start <= row.time_seconds < end]


def assert_positions(rows, flight, tolerance_m, status):
    assert rows
    for row in rows:
        assert row.position_m is not None, f"no position at {row.time_seconds:.3f} s"
        assert np.linalg.norm(row.position_m - flight(row.time_seconds)) < tolerance_m
    assert {row.status for row in rows} == {status}


def assert_empty(rows):
    assert rows
    assert all(row.position_m is None and row.status is None for row in rows)


def add_detection(frames, start, end, pixel, score):
    """Add a wrong detection to the frames in an interval."""
    return [
        FrameDetections(
            frame.time_seconds, (*frame.detections, Detection(pixel, score))
        )
        if start <= frame.time_seconds < end
        else frame
        for frame in frames
    ]


# Geometry


def test_a_4k_calibration_is_scaled_to_the_tracking_size():
    position_m = lob(0.4)
    full_size = {
        "image_size": [3840, 2160],
        "R": CAMERA_A.rotation.tolist(),
        "t": CAMERA_A.translation.tolist(),
        "K": [[2 * FOCAL_LENGTH, 0, 1919.5], [0, 2 * FOCAL_LENGTH, 1079.5], [0, 0, 1]],
    }
    scaled = scaled_camera(full_size, FRAME_WIDTH)
    np.testing.assert_allclose(scaled.intrinsics, CAMERA_A.intrinsics)
    np.testing.assert_allclose(
        pixel_of(scaled, position_m), pixel_of(CAMERA_A, position_m)
    )


def test_scaling_agrees_with_an_actual_image_resize():
    """Each pixel holds its own column number, so the resized image shows where columns go."""
    calibration = {
        "image_size": [400, 200],
        "R": np.eye(3).tolist(),
        "t": [0, 0, 0],
        "K": [[100, 0, 150], [0, 100, 90], [0, 0, 1]],
    }
    image = np.tile(np.arange(400, dtype=np.float32), (200, 1))
    original_columns = cv2.resize(image, (100, 50), interpolation=cv2.INTER_AREA)[0]
    column_150_after_resize = np.interp(150, original_columns, np.arange(100))
    scaled = scaled_camera(calibration, 100)
    assert scaled.intrinsics[0, 2] == pytest.approx(column_150_after_resize)


def test_epipolar_line_passes_through_the_ball_in_the_other_camera():
    fundamental = fundamental_matrix(CAMERA_A, CAMERA_B)
    for time in (0.0, 0.3, 0.8):
        pixel_a, pixel_b = pixel_of(CAMERA_A, lob(time)), pixel_of(CAMERA_B, lob(time))
        assert abs(epipolar_line(fundamental, pixel_a) @ [*pixel_b, 1]) < 1e-6
        assert abs(epipolar_line(fundamental.T, pixel_b) @ [*pixel_a, 1]) < 1e-6


def test_a_sight_line_goes_from_the_camera_through_the_ball():
    position_m = lob(0.4)
    origin, direction = sight_line(CAMERA_A, pixel_of(CAMERA_A, position_m))
    np.testing.assert_allclose(origin, (0.5, -2.0, 3.0), atol=1e-9)
    distance_m = np.linalg.norm(position_m - origin)
    np.testing.assert_allclose(origin + distance_m * direction, position_m, atol=1e-6)


def test_triangulate_recovers_the_position():
    position_m = lob(0.5)
    found = triangulate(
        CAMERA_A,
        CAMERA_B,
        pixel_of(CAMERA_A, position_m),
        pixel_of(CAMERA_B, position_m),
    )
    np.testing.assert_allclose(found, position_m, atol=1e-6)


@pytest.mark.parametrize(
    "position_m, expected",
    [
        ((3, 5, 1), True),
        ((-0.29, 5, 1), True),
        ((-0.31, 5, 1), False),
        ((6.71, 5, 1), False),
        ((3, 10.04, 1), True),
        ((3, 10.06, 1), False),
        ((3, 5, 6.9), True),
        ((3, 5, 7.1), False),
        ((np.nan, 5, 1), False),
        ((np.inf, 5, 1), False),
    ],
)
def test_inside_court(position_m, expected):
    assert inside_court(np.array(position_m)) is expected


# Detections seen by both cameras


@pytest.mark.parametrize(
    "flight, tolerance_m", [(lob, 0.02), (roll, 0.01), (still, 0.001)]
)
def test_the_ball_is_measured_in_every_frame(flight, tolerance_m):
    """Also when it rolls along the epipolar lines or lies still."""
    rows = track(film(CAMERA_A, flight), film_b(flight))
    # The first frame of A is before B's first one, and the last may be after B's last
    assert_positions(rows[1:-1], flight, tolerance_m, MEASURED)
    assert rows[20].pixel_a == pytest.approx(
        pixel_of(CAMERA_A, flight(rows[20].time_seconds))
    )
    assert rows[20].pixel_b == pytest.approx(
        pixel_of(CAMERA_B, flight(rows[20].time_seconds)), abs=2
    )


def test_a_weak_detection_is_used_if_the_other_camera_is_confident():
    rows = track(film(CAMERA_A, lob, score=0.3), film_b(lob))
    assert_positions(rows[1:-1], lob, 0.02, MEASURED)


def test_two_weak_detections_are_not_a_ball():
    rows = track(film(CAMERA_A, lob, score=0.45), film_b(lob, score=0.45))
    assert_empty(rows)
    assert all(row.pixel_a is None and row.pixel_b is None for row in rows)


def test_a_ball_outside_the_court_is_left_empty():
    def outside(time_seconds):
        return lob(time_seconds) + [0, 8, 0]

    assert_empty(track(film(CAMERA_A, outside), film_b(outside)))


def test_detections_that_cannot_be_the_same_ball_are_not_paired():
    def higher(time_seconds):
        return lob(time_seconds) + [0, 0, 0.5]

    rows = track(film(CAMERA_A, lob), film_b(higher))
    assert_empty(rows)
    assert rows[20].pixel_a is not None and rows[20].pixel_b is not None


# Choosing between detections


def test_a_stronger_wrong_detection_does_not_distract_from_the_ball():
    frames_a, frames_b = film(CAMERA_A, lob, score=0.6), film_b(lob, score=0.6)
    # Something at the other end of the court that both cameras take for a ball
    elsewhere = (6.0, 9.5, 0.1)
    frames_a = add_detection(frames_a, 0.5, 0.65, pixel_of(CAMERA_A, elsewhere), 0.9)
    frames_b = add_detection(
        frames_b, OFFSET + 0.4, OFFSET + 0.75, pixel_of(CAMERA_B, elsewhere), 0.9
    )
    assert_positions(track(frames_a, frames_b)[1:-1], lob, 0.02, MEASURED)


def test_the_ball_never_moves_faster_than_the_limit_between_two_objects():
    # The path of the other object overtakes that of the ball so slowly that changing over on the
    # way never pays off. Its start is long settled by then.
    other = (6.0, 9.0, 0.1)
    frames_a = film(CAMERA_A, still, score=0.7, duration=4.0)
    frames_b = film_b(still, score=0.7, duration=4.0)
    for start, end, score in ((0.0, 1.0, 0.69), (1.0, 4.0, 0.72)):
        frames_a = add_detection(frames_a, start, end, pixel_of(CAMERA_A, other), score)
        frames_b = add_detection(
            frames_b, OFFSET + start, OFFSET + end, pixel_of(CAMERA_B, other), score
        )
    rows = [row for row in track(frames_a, frames_b) if row.status == MEASURED]
    assert np.linalg.norm(rows[0].position_m - still(0)) < 0.01
    for row, next_row in itertools.pairwise(rows):
        distance_m = np.linalg.norm(np.subtract(next_row.position_m, row.position_m))
        duration = next_row.time_seconds - row.time_seconds
        assert distance_m <= MAX_BALL_SPEED * duration + POSITION_SLACK_M


def test_a_frame_without_a_pair_does_not_get_that_of_an_earlier_frame():
    frames = match_frames(
        film(CAMERA_A, lob, hidden=[(0.5, 0.7)]),
        film_b(lob),
        OFFSET,
        CAMERA_A,
        CAMERA_B,
    )
    chosen = list(choose_path(frames))
    for frame, pair in chosen:
        assert pair is None or pair in frame.pairs
    in_gap = [pair for frame, pair in chosen if 0.5 <= frame.time_seconds < 0.7]
    assert in_gap and set(in_gap) == {None}


# Filling gaps


@pytest.mark.parametrize(
    "flight, tolerance_m", [(lob, 0.05), (roll, 0.03), (still, 0.01)]
)
@pytest.mark.parametrize("hidden_in", ["a", "b", "both"])
def test_a_gap_is_filled_in(flight, tolerance_m, hidden_in):
    gap = [(0.7, 1.2)]
    rows = track(
        film(CAMERA_A, flight, hidden=gap if hidden_in != "b" else ()),
        film_b(flight, hidden=gap if hidden_in != "a" else ()),
    )
    in_gap = rows_between(rows, 0.71, 1.16)
    if flight is not lob and hidden_in == "both":
        # Nobody saw that the ball stayed on the floor, so it may have bounced a little
        tolerance_m = 0.4
    assert_positions(in_gap, flight, tolerance_m, INTERPOLATED)
    for row in in_gap:
        assert row.pixel_a == pytest.approx(pixel_of(CAMERA_A, row.position_m))
        assert row.pixel_b == pytest.approx(pixel_of(CAMERA_B, row.position_m))
    assert_positions(rows_between(rows, 1.3, 1.9), flight, 0.02, MEASURED)


def test_a_hit_inside_a_gap_stays_sharp_if_one_camera_sees_it():
    rows = track(film(CAMERA_A, shot), film_b(shot, hidden=[(0.8, 1.2)]))
    assert_positions(rows_between(rows, 0.81, 1.16), shot, 0.15, INTERPOLATED)


def test_a_gap_of_more_than_a_second_is_left_empty():
    rows = track(film(CAMERA_A, lob), film_b(lob, hidden=[(0.4, 1.5)]))
    in_gap = rows_between(rows, 0.41, 1.45)
    assert_empty(in_gap)
    assert all(row.pixel_a is not None and row.pixel_b is None for row in in_gap)
    assert_positions(rows_between(rows, 1.55, 1.9), lob, 0.02, MEASURED)


def test_nothing_is_filled_in_before_the_first_or_after_the_last_pair():
    rows = track(film(CAMERA_A, lob), film_b(lob, hidden=[(0.0, 0.5), (1.5, 2.0)]))
    assert_empty(rows_between(rows, 0.0, 0.5))
    assert_positions(rows_between(rows, 0.55, 1.4), lob, 0.02, MEASURED)
    assert_empty(rows_between(rows, 1.5, 2.0))


def test_sight_lines_are_not_used_when_the_confident_cameras_disagree():
    # In the gap A sees the ball, and B something that is not on A's line of sight
    frames_b = add_detection(
        film_b(lob, hidden=[(0.8, 1.1)]),
        OFFSET + 0.8,
        OFFSET + 1.1,
        (100.0, 1000.0),
        0.9,
    )
    rows = track(film(CAMERA_A, lob), frames_b)
    assert_positions(rows_between(rows, 0.84, 1.03), lob, 0.05, INTERPOLATED)


def test_a_wrong_detection_does_not_pull_the_path_out_of_a_gap():
    # A sees the ball in the gap, except in one frame where it is confident of something else
    frames_a = [
        FrameDetections(frame.time_seconds, (Detection((300.0, 900.0), 0.9),))
        if 0.92 < frame.time_seconds < 0.95
        else frame
        for frame in film(CAMERA_A, lob)
    ]
    rows = track(frames_a, film_b(lob, hidden=[(0.7, 1.2)]))
    assert_positions(rows_between(rows, 0.71, 1.16), lob, 0.05, INTERPOLATED)


def test_a_break_in_as_frames_counts_towards_the_length_of_a_gap():
    frames_a = [
        frame
        for frame in film(CAMERA_A, still, hidden=[(0.3, 0.34)])
        if not 0.34 < frame.time_seconds < 1.5
    ]
    rows = track(frames_a, film_b(still))
    assert_empty(rows_between(rows, 0.29, 0.34))
    assert_positions(rows_between(rows, 1.5, 1.9), still, 0.001, MEASURED)


def test_a_filled_path_stays_inside_the_court():
    times = np.arange(12) / 10
    on_floor = np.array([[3.0, 4.0, 0.0]])
    filled = fill_path(times, on_floor, on_floor + [0, 0, 0.01], {})
    assert filled.shape == (10, 3) and (filled >= 0).all()
    falling = fill_path(times[:5], np.array([[3, 4, 1.0], [3, 4, 0.1]]), on_floor, {})
    assert (falling[:, 2] >= 0).all()


# Reading the streams


def test_frames_of_a_outside_bs_recording_are_left_empty():
    frames_a = film(CAMERA_A, lob)
    frames_b = film(CAMERA_B, lob, 0.5, FRAME_SECONDS_B, duration=1.5)
    rows = track(frames_a, frames_b, offset=0.0)
    assert_empty(rows_between(rows, 0.0, 0.5))
    assert_positions(rows_between(rows, 0.52, 1.4), lob, 0.02, MEASURED)
    assert_empty(rows_between(rows, 1.51, 2.0))


def test_b_is_not_interpolated_across_missing_frames():
    frames_b = [
        frame for frame in film_b(lob) if not 0.8 < frame.time_seconds - OFFSET < 1.0
    ]
    rows = track(film(CAMERA_A, lob), frames_b)
    assert_positions(rows_between(rows, 0.82, 0.97), lob, 0.05, INTERPOLATED)


def test_a_frame_of_b_at_exactly_the_same_time_is_used_as_it_is():
    frames_a = film(CAMERA_A, lob, duration=0.5)
    # Every second frame of B is missed, so B could not be interpolated
    frames_b = [
        frame if index % 2 == 0 else FrameDetections(frame.time_seconds)
        for index, frame in enumerate(film(CAMERA_B, lob, duration=0.5))
    ]
    rows = track(frames_a, frames_b, offset=0.0)
    assert_positions(rows[::2], lob, 1e-6, MEASURED)


def test_an_empty_video_gives_empty_rows():
    assert_empty(track(film(CAMERA_A, lob), []))
    assert track([], film_b(lob)) == []


def test_neither_video_is_read_far_ahead():
    """Endless input must work, and the display only keeps frames for so long."""

    def endless(camera, name, frame_seconds, first_time):
        for index in itertools.count():
            time_seconds = first_time + index * frame_seconds
            latest_read[name] = time_seconds
            # The ball is visible half of the time, so there are gaps to wait for
            pixel = pixel_of(camera, still(0))
            seen = (Detection(pixel, 0.9),) if time_seconds % 1.4 < 0.7 else ()
            yield FrameDetections(time_seconds, seen)

    latest_read = {}
    # B starts 3 s before A, so A has to wait while B catches up
    rows = track_streams(
        endless(CAMERA_A, "a", FRAME_SECONDS_A, 0.0),
        endless(CAMERA_B, "b", FRAME_SECONDS_B, -3.0),
        0.0,
        CAMERA_A,
        CAMERA_B,
    )
    for row in itertools.islice(rows, 300):
        assert max(latest_read.values()) <= row.time_seconds + MAX_DELAY_SECONDS + 0.15
    # The display must keep every frame at least that long, at up to 45 frames per second
    assert MAX_WAITING_FRAMES / 45 > MAX_DELAY_SECONDS + 0.15


def test_only_a_single_strong_detection_is_confident():
    weak, strong = Detection((1, 1), 0.4), Detection((2, 2), 0.8)
    assert confident_pixel([strong, Detection((3, 3), 0.7)]) is None
    assert confident_pixel([strong, weak]) == (2, 2)
    assert confident_pixel([weak]) is None
    assert confident_pixel([]) is None
