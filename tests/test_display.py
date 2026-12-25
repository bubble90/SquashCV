"""Tests for what the display draws. No window is opened."""

import numpy as np
import pytest

from ball_tracking import display
from ball_tracking.display import ORANGE, YELLOW, Display
from ball_tracking.tracker import INTERPOLATED, MEASURED, BallRow
from camera_setup.calibrate_cameras import (
    BACK_OUT_LINE_HEIGHT,
    COURT_LENGTH,
    COURT_WIDTH,
    OUT_LINE_HEIGHT,
)

GREY = 60
COURT_WIDTH_PX, COURT_HEIGHT_PX = display.COURT_VIEW_SIZE


def grey_image(width=640, height=360):
    return np.full((height, width, 3), GREY, np.uint8)


def draw(row, pixel_a, pixel_b, time_b=0.0, image=None):
    """Draw one row and split the window into the court, the text and the two videos."""
    image = grey_image() if image is None else image
    window = Display()
    window.add_frame("a", 0.0, pixel_a, image)
    window.add_frame("b", time_b, pixel_b, image)
    view = window.draw_row(row)
    left, right = view[:, :COURT_WIDTH_PX], view[:, COURT_WIDTH_PX:]
    return left[:COURT_HEIGHT_PX], left[COURT_HEIGHT_PX:], right[:360], right[360:]


def colour_at(video_view, tracking_pixel):
    x, y = (round(value / 3) for value in tracking_pixel)
    return tuple(video_view[y, x].tolist())


def row_at(position_m):
    return BallRow(0.0, position_m, (600, 300), (900, 600), MEASURED)


def drawn_ball(position_m):
    """Pixels of the court view that are the colour of the ball."""
    court, *_ = draw(row_at(position_m), None, None)
    return np.argwhere((court == YELLOW).all(axis=2))


def test_detected_balls_are_yellow_and_a_bridged_one_is_orange():
    row = BallRow(0.0, (3, 5, 1), (600, 300), (900, 600), INTERPOLATED)
    _, _, video_a, video_b = draw(row, (600, 300), None)
    assert colour_at(video_a, (600, 300)) == YELLOW
    assert colour_at(video_b, (900, 600)) == ORANGE
    _, _, video_a, video_b = draw(row, None, (900, 600))
    assert colour_at(video_a, (600, 300)) == ORANGE
    assert colour_at(video_b, (900, 600)) == YELLOW


def test_the_ball_is_marked_where_the_tracker_puts_it():
    # The detector was confident of something else in both videos
    row = BallRow(0.0, (3, 5, 1), (600, 300), (900, 600), MEASURED)
    _, _, video_a, video_b = draw(row, (1200, 900), (1200, 900))
    assert colour_at(video_a, (600, 300)) == colour_at(video_b, (900, 600)) == YELLOW
    assert colour_at(video_a, (1200, 900)) == (GREY,) * 3


def test_an_estimate_is_orange_if_the_detector_saw_something_else():
    row = BallRow(0.0, (3, 5, 1), (600, 300), (900, 600), INTERPOLATED)
    _, _, video_a, video_b = draw(row, (630, 330), (1200, 900))
    assert colour_at(video_a, (600, 300)) == YELLOW
    assert colour_at(video_b, (900, 600)) == ORANGE


def test_detections_are_marked_without_a_3d_position():
    row = BallRow(0.0, pixel_a=(600, 300))
    court, text, video_a, video_b = draw(row, (600, 300), (900, 600))
    assert colour_at(video_a, (600, 300)) == YELLOW
    assert colour_at(video_b, (900, 600)) == YELLOW
    assert not (court == YELLOW).all(axis=2).any()
    assert (text != display.COURT_BACKGROUND).any()


def test_a_ball_of_a_neighbouring_frame_is_not_marked_without_a_3d_position():
    # Neither shown frame has a detection. The row's pixel is from the frame of B before it.
    row = BallRow(0.0, pixel_b=(900, 600))
    _, _, video_a, video_b = draw(row, None, None)
    assert (video_a == GREY).all()
    assert (video_b == GREY).all()


@pytest.mark.parametrize(
    "key, keeps_going", [("q", False), ("Q", False), ("x", True), (None, True)]
)
def test_only_q_stops_the_tracking(monkeypatch, key, keeps_going):
    shown = []
    monkeypatch.setattr(display.cv2, "imshow", lambda _, view: shown.append(view))
    monkeypatch.setattr(
        display.cv2, "waitKey", lambda _: -1 if key is None else ord(key)
    )
    # What OpenCV reports while the window is minimised
    monkeypatch.setattr(display.cv2, "getWindowProperty", lambda *_: 0.0)
    assert Display().show_row(BallRow(0.0)) is keeps_going
    assert len(shown) == 1


def test_the_ball_moves_and_shrinks_with_distance():
    near, far = drawn_ball((3.2, 1, 1)), drawn_ball((3.2, 9, 1))
    low, high = drawn_ball((3.2, 5, 0.5)), drawn_ball((3.2, 5, 3))
    left, right = drawn_ball((1, 5, 1)), drawn_ball((5, 5, 1))
    assert len(near) > 1.5 * len(far)
    assert high[:, 0].mean() < low[:, 0].mean()  # rows count downwards
    assert left[:, 1].mean() < right[:, 1].mean()


def test_the_trail_fades_into_the_picture_behind_it():
    image = np.full((100, 400, 3), 200, np.uint8)
    display.draw_trail(image, [(20 + 50 * index, 50) for index in range(8)])
    # The change in blue, which yellow has none of, in the middle of each part
    changes = [200 - int(image[50, 45 + 50 * index, 0]) for index in range(7)]
    assert changes == sorted(changes)
    assert 0 < changes[0] < 80 and changes[-1] == 200


def test_the_whole_court_is_in_view():
    camera = display.court_view_camera()
    corners = [
        (x, *corner)
        for x in (0, COURT_WIDTH)
        for corner in (
            (0, 0),
            (0, BACK_OUT_LINE_HEIGHT),
            (COURT_LENGTH, 0),
            (COURT_LENGTH, OUT_LINE_HEIGHT),
        )
    ]
    pixels = display.court_to_view(camera, corners)
    assert (pixels > 0).all() and (pixels < display.COURT_VIEW_SIZE).all()


def test_the_court_has_a_wooden_floor_and_light_walls():
    camera = display.court_view_camera()
    court = display.draw_empty_court(camera)
    # Beside the middle of the front floor, and in the middle of the front and a side wall
    spots = [(2.93, 7, 0), (3.2, COURT_LENGTH, 3), (0, 7, 1.5)]
    columns, rows = display.court_to_view(camera, spots).round().astype(int).T
    floor, front_wall, side_wall = court[rows, columns].astype(int)
    assert floor[2] > floor[1] > floor[0]  # brown, in BGR
    assert front_wall.min() > side_wall.min() > 180


def test_a_video_without_a_frame_near_the_row_is_black():
    _, _, video_a, video_b = draw(BallRow(0.0), None, (900, 600), time_b=0.5)
    assert video_a.any()
    assert not video_b.any()


def test_the_frame_nearest_to_the_row_is_shown():
    window = Display()
    window.add_frame("a", 0.10, None, grey_image())
    for time_seconds, brightness in ((0.06, 50), (0.09, 100), (0.12, 150)):
        image = np.full((360, 640, 3), brightness, np.uint8)
        window.add_frame("b", time_seconds, None, image)
    view = window.draw_row(BallRow(0.10))
    assert view[400, COURT_WIDTH_PX + 10].tolist() == [100, 100, 100]


def test_a_video_filmed_upright_is_shown_whole():
    # 1080 x 1920 is shown as 202 x 360, in the middle of the 640 px wide view
    row = BallRow(0.0, pixel_a=(540, 960))
    _, _, video_a, _ = draw(row, (540, 960), None, image=grey_image(640, 1138))
    assert tuple(video_a[180, 320].tolist()) == YELLOW
    assert not video_a[:, :210].any() and not video_a[:, 430:].any()
    assert video_a[5, 320].tolist() == [GREY] * 3
    assert video_a[355, 320].tolist() == [GREY] * 3


def test_the_trail_follows_the_ball_and_breaks_where_it_was_missing():
    window = Display()
    for index, x in enumerate((300, 600, None, 1200, 1500)):
        pixel = None if x is None else (x, 540)
        window.add_frame("a", index / 30, pixel, grey_image())
        view = window.draw_row(BallRow(index / 30, pixel_a=pixel))
    on_trail = [view[180, COURT_WIDTH_PX + x].tolist() for x in (150, 300, 450)]
    assert on_trail[0] != [GREY] * 3
    assert on_trail[1] == [GREY] * 3
    assert on_trail[2] != [GREY] * 3
    assert on_trail[0][1] < on_trail[2][1]  # older is darker


@pytest.mark.parametrize("position_m", [(-0.3, -0.3, -0.3), (6.7, 10.05, 7.0)])
def test_balls_at_the_edge_of_the_accepted_area_can_be_drawn(position_m):
    draw(row_at(position_m), None, None)
