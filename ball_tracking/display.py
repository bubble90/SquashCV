"""
Show the tracking in a window while it runs.
On the left is the court from above and behind the back wall, with the ball at its 3D position. On
the right are the two videos, A above B, with the ball marked in each.
"""

import math
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from ball_tracking.timed_frames import TRACKING_LONG_SIDE
from ball_tracking.tracker import INTERPOLATED, MAX_DELAY_SECONDS, BallRow
from camera_setup.calibrate_cameras import (
    BACK_OUT_LINE_HEIGHT,
    COURT_BACKGROUND,
    COURT_WIDTH,
    draw_solid_court,
    project,
)

WINDOW_TITLE = "Squash ball tracking (Q: stop and save)"

# Width and height of the parts of the window, in pixels. The text is below the court.
COURT_VIEW_SIZE = (800, 660)
TEXT_VIEW_SIZE = (800, 60)
VIDEO_VIEW_SIZE = (640, 360)

# BGR colours
YELLOW = (0, 255, 255)
ORANGE = (0, 128, 255)
WHITE = (255, 255, 255)
SHADOW_GREY = (110, 110, 110)
GLASS_WHITE = (250, 245, 235)

# Rows that stay visible as a trail, about a quarter of a second
TRAIL_ROWS = 8

# Frames kept per video until their row is ready. Videos are tracked at up to 45 fps, and a few
# frames more are read before a row comes out.
MAX_WAITING_FRAMES = round(45 * MAX_DELAY_SECONDS) + 10

# A video frame further from its row than this is not shown
MAX_FRAME_DISTANCE_SECONDS = 0.11

# Where the court is seen from, in court metres. Chosen so that the whole court fills the view.
VIEW_POSITION_M = (3.2, -5.5, 7.5)
VIEW_TARGET_M = (3.2, 4.9, 0.9)
VIEW_FOCAL_LENGTH = 780.0

# Three times the real size, to be easy to see
DRAWN_BALL_RADIUS_M = 0.06

BALL_MARK_RADIUS = 3

# A detection this close to an estimated position is the ball, in pixels at tracking resolution. The
# video frame can be up to half a frame away in time, in which a fast ball moves this far.
SAME_BALL_PIXELS = 100


@dataclass(frozen=True)
class VideoFrame:
    """
    One small video frame that waits for its row, timed on A's clock.
    """

    time_seconds: float
    pixel: tuple[float, float] | None
    image: np.ndarray


class Display:
    """
    The window, with the frames and trails it needs to remember between rows.
    """

    def __init__(self) -> None:
        self.waiting_frames: dict[str, deque[VideoFrame]] = {
            "a": deque(maxlen=MAX_WAITING_FRAMES),
            "b": deque(maxlen=MAX_WAITING_FRAMES),
        }
        # The latest rows, and the detected ball in each video at those moments
        self.rows: deque[BallRow] = deque(maxlen=TRAIL_ROWS)
        self.detected_pixels: dict[str, deque[tuple[float, float] | None]] = {
            "a": deque(maxlen=TRAIL_ROWS),
            "b": deque(maxlen=TRAIL_ROWS),
        }
        self.view_camera = court_view_camera()
        self.empty_court = draw_empty_court(self.view_camera)

    def add_frame(
        self,
        video: str,
        time_seconds: float,
        pixel: tuple[float, float] | None,
        image: np.ndarray,
    ) -> None:
        """
        Keep a frame until its row is drawn.

        Arguments:
        video: (str) "a" or "b"
        time_seconds: (float) time of the frame on A's clock
        pixel: (tuple[float, float] | None) detected ball at tracking resolution
        image: (np.ndarray) small BGR copy of the frame
        """

        self.waiting_frames[video].append(VideoFrame(time_seconds, pixel, image))

    def draw_row(self, row: BallRow) -> np.ndarray:
        """
        Draw the window for one row.

        Arguments:
        row: (BallRow) the row, which must follow the previous one

        Return:
        (np.ndarray) BGR image of the whole window
        """

        self.rows.append(row)
        images = {}
        for video, frames in self.waiting_frames.items():
            frame = nearest_frame(frames, row.time_seconds)
            self.detected_pixels[video].append(None if frame is None else frame.pixel)
            images[video] = None if frame is None else frame.image
        return draw_window(
            self.empty_court, self.view_camera, self.rows, self.detected_pixels, images
        )

    def show_row(self, row: BallRow) -> bool:
        """
        Update the window.

        Arguments:
        row: (BallRow) see draw_row

        Return:
        (bool) False if the user pressed Q
        """

        cv2.imshow(WINDOW_TITLE, self.draw_row(row))
        return cv2.waitKey(1) & 0xFF not in (ord("q"), ord("Q"))

    def close(self) -> None:
        """
        Close the window.
        """

        cv2.destroyAllWindows()
        # macOS only closes it when events are handled
        cv2.waitKey(1)


def nearest_frame(
    frames: Iterable[VideoFrame], time_seconds: float
) -> VideoFrame | None:
    """
    Find the video frame to show for a row.

    Arguments:
    frames: (Iterable[VideoFrame]) waiting frames of one video
    time_seconds: (float) time of the row

    Return:
    (VideoFrame | None) the nearest frame, or None if the video does not cover this moment
    """

    def delay(frame: VideoFrame) -> float:
        return abs(frame.time_seconds - time_seconds)

    nearest = min(frames, key=delay, default=None)
    if nearest is None or delay(nearest) > MAX_FRAME_DISTANCE_SECONDS:
        return None
    return nearest


def draw_window(
    empty_court: np.ndarray,
    camera: dict[str, np.ndarray],
    rows: Sequence[BallRow],
    detected_pixels: Mapping[str, Sequence[tuple[float, float] | None]],
    images: Mapping[str, np.ndarray | None],
) -> np.ndarray:
    """
    Draw the whole window for the last of some rows.

    Arguments:
    empty_court: (np.ndarray) output of draw_empty_court
    camera: (dict) output of court_view_camera
    rows: (Sequence[BallRow]) the row to draw, after those that make up the trail
    detected_pixels: (Mapping) "a" and "b" -> the detected ball for every row, None if missing
    images: (Mapping) "a" and "b" -> small BGR frame for the last row, None if there is none

    Return:
    (np.ndarray) BGR image
    """

    row = rows[-1]
    court = draw_court(empty_court, camera, [row.position_m for row in rows])
    left = np.vstack((court, draw_position_text(row.position_m)))

    video_views = []
    for video in ("a", "b"):
        # The tracker knows better which detection is the ball, if it has a position
        trail = [
            detected_pixel
            if row.position_m is None
            else (row.pixel_a if video == "a" else row.pixel_b)
            for row, detected_pixel in zip(rows, detected_pixels[video])
        ]
        detected_pixel, shown_pixel = detected_pixels[video][-1], trail[-1]
        # Orange where the detector missed the ball and the tracker estimated it
        missed = row.status == INTERPOLATED and (
            detected_pixel is None
            or shown_pixel is None
            or math.dist(detected_pixel, shown_pixel) > SAME_BALL_PIXELS
        )
        colour = ORANGE if missed else YELLOW
        video_views.append(draw_video(images[video], trail, colour))

    return np.hstack((left, np.vstack(video_views)))


# Videos


def draw_video(
    image: np.ndarray | None,
    trail: Iterable[tuple[float, float] | None],
    colour: tuple[int, int, int],
) -> np.ndarray:
    """
    Draw one video frame with its ball.

    Arguments:
    image: (np.ndarray | None) small BGR frame, or None to leave the picture black
    trail: (Iterable) ball pixels at tracking resolution, the current one last, None if missing
    colour: (tuple) colour of the current ball

    Return:
    (np.ndarray) BGR image of VIDEO_VIEW_SIZE
    """

    view_width, view_height = VIDEO_VIEW_SIZE
    view = np.zeros((view_height, view_width, 3), np.uint8)
    if image is None:
        return view

    # Fit the whole frame, which matters for videos filmed upright
    height, width = image.shape[:2]
    scale = min(view_width / width, view_height / height)
    width, height = round(width * scale), round(height * scale)
    left, top = (view_width - width) // 2, (view_height - height) // 2
    view[top : top + height, left : left + width] = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA
    )

    tracking_scale = max(width, height) / TRACKING_LONG_SIDE
    points = [
        None
        if pixel is None
        else (pixel[0] * tracking_scale + left, pixel[1] * tracking_scale + top)
        for pixel in trail
    ]
    draw_trail(view, points)
    if points[-1] is not None:
        cv2.circle(
            view, whole_pixel(points[-1]), BALL_MARK_RADIUS, colour, -1, cv2.LINE_AA
        )
    return view


def draw_trail(
    image: np.ndarray, points: Sequence[Sequence[float] | np.ndarray | None]
) -> None:
    """
    Draw the recent path of the ball, fainter and thinner the older it is.

    Arguments:
    image: (np.ndarray) BGR image to draw on
    points: (list) (x, y) in the image, oldest first. The path is broken where one is None.
    """

    # How much of the trail's colour each pixel gets, from 0 to 255
    opacity = np.zeros(image.shape[:2], np.uint8)
    for index in range(1, len(points)):
        start, end = points[index - 1], points[index]
        if start is None or end is None:
            continue
        # 1 for the newest part, and less the older it is
        freshness = 1 - (len(points) - 1 - index) / TRAIL_ROWS
        cv2.line(
            opacity,
            whole_pixel(start),
            whole_pixel(end),
            round(255 * freshness),
            max(1, round(2 * freshness)),
            cv2.LINE_AA,
        )

    # Only the few pixels on the trail are mixed, which is much faster than the whole image
    rows, columns = np.nonzero(opacity)
    share = opacity[rows, columns, None] / 255
    image[rows, columns] = (1 - share) * image[rows, columns] + share * np.array(YELLOW)


def whole_pixel(point: Sequence[float] | np.ndarray) -> tuple[int, int]:
    """
    Round a point to the whole numbers that OpenCV draws with.
    """

    return round(point[0]), round(point[1])


# Court


def court_view_camera() -> dict[str, np.ndarray]:
    """
    Make the virtual camera that looks at the court from above and behind the back wall.

    Return:
    (dict) K, R and t, as calibrate_cameras uses them
    """

    position = np.array(VIEW_POSITION_M)
    forward = np.array(VIEW_TARGET_M) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])

    width, height = COURT_VIEW_SIZE
    intrinsics = np.array(
        [
            [VIEW_FOCAL_LENGTH, 0, (width - 1) / 2],
            [0, VIEW_FOCAL_LENGTH, (height - 1) / 2],
            [0, 0, 1],
        ]
    )
    return {"K": intrinsics, "R": rotation, "t": -rotation @ position}


def court_to_view(
    camera: dict[str, np.ndarray], points_m: Sequence[Sequence[float]]
) -> np.ndarray:
    """
    Project court points into the court view.

    Arguments:
    camera: (dict) output of court_view_camera
    points_m: (Sequence) points in court metres

    Return:
    (np.ndarray) N x 2 pixels
    """

    return project(
        np.array(points_m, dtype=float), camera["K"], camera["R"], camera["t"]
    )


def draw_empty_court(camera: dict[str, np.ndarray]) -> np.ndarray:
    """
    Draw the court without a ball. It never changes, so it is drawn only once.

    Arguments:
    camera: (dict) output of court_view_camera

    Return:
    (np.ndarray) BGR image of COURT_VIEW_SIZE
    """

    court = draw_solid_court(camera, COURT_VIEW_SIZE)

    # The back wall is glass, so it only brightens what is behind it a little
    corners = [
        (0, 0, 0),
        (COURT_WIDTH, 0, 0),
        (COURT_WIDTH, 0, BACK_OUT_LINE_HEIGHT),
        (0, 0, BACK_OUT_LINE_HEIGHT),
    ]
    outline = court_to_view(camera, corners).round().astype(np.int32)
    glass = court.copy()
    cv2.fillPoly(glass, [outline], GLASS_WHITE)
    court = cv2.addWeighted(court, 0.8, glass, 0.2, 0)
    cv2.polylines(court, [outline], True, GLASS_WHITE, 1, cv2.LINE_AA)
    return court


def draw_court(
    empty_court: np.ndarray,
    camera: dict[str, np.ndarray],
    trail: Sequence[tuple[float, float, float] | None],
) -> np.ndarray:
    """
    Draw the ball in the court, with its shadow on the floor and its recent path.

    Arguments:
    empty_court: (np.ndarray) output of draw_empty_court
    camera: (dict) output of court_view_camera
    trail: (Sequence) positions in court metres, the current one last, None if missing

    Return:
    (np.ndarray) BGR image of COURT_VIEW_SIZE
    """

    court = empty_court.copy()
    points = [
        None if position is None else court_to_view(camera, [position])[0]
        for position in trail
    ]
    position_m = trail[-1]
    if position_m is None:
        draw_trail(court, points)
        return court

    # The shadow is a circle on the floor, which the camera sees as an ellipse
    x, y, _ = position_m
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    shadow = [
        (
            x + DRAWN_BALL_RADIUS_M * np.cos(angle),
            y + DRAWN_BALL_RADIUS_M * np.sin(angle),
            0,
        )
        for angle in angles
    ]
    shadow_outline = court_to_view(camera, shadow).round().astype(np.int32)
    cv2.fillPoly(court, [shadow_outline], SHADOW_GREY, cv2.LINE_AA)

    ball_centre = whole_pixel(court_to_view(camera, [position_m])[0])
    floor_point = whole_pixel(court_to_view(camera, [(x, y, 0)])[0])
    cv2.line(court, floor_point, ball_centre, SHADOW_GREY, 1, cv2.LINE_AA)

    draw_trail(court, points)

    # True perspective: the ball looks smaller further away
    depth_m = camera["R"][2] @ position_m + camera["t"][2]
    radius = round(VIEW_FOCAL_LENGTH * DRAWN_BALL_RADIUS_M / depth_m)
    # The dark edge keeps it visible on the light walls
    cv2.circle(court, ball_centre, radius + 1, COURT_BACKGROUND, -1, cv2.LINE_AA)
    cv2.circle(court, ball_centre, radius, YELLOW, -1, cv2.LINE_AA)
    return court


def draw_position_text(position_m: tuple[float, float, float] | None) -> np.ndarray:
    """
    Write the ball's position.

    Arguments:
    position_m: (tuple | None) position in court metres

    Return:
    (np.ndarray) BGR image of TEXT_VIEW_SIZE
    """

    width, height = TEXT_VIEW_SIZE
    view = np.full((height, width, 3), COURT_BACKGROUND, np.uint8)
    if position_m is None:
        text = "no position"
    else:
        x, y, z = position_m
        text = f"({x:.2f}, {y:.2f}, {z:.2f}) m"
    cv2.putText(
        view, text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, WHITE, 2, cv2.LINE_AA
    )
    return view
