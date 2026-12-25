"""
Find the intrinsics and extrinsics of two cameras from hand-labelled squash court points.

Usage: uv run camera_setup/calibrate_cameras.py <camera A file> <camera B file>

Each file is a video or an image of the empty court. For each camera a window pops up
and asks for 17 points: the T, and these 8 on each side of the court:

    back corner      floor meets side wall and back wall
    short line       back edge of the mid-court line meets the side wall, on the floor
    tin              top edge of the tin, in the front corner
    service line     bottom edge of the service line, in the front corner
    out line         bottom edge of the front court out line, in the front corner
    service box      3 inside corners: front inner, back inner, and back at the side wall

Points that are out of view can be skipped.

Left and right are always as seen by a player facing the front wall.

Method, for each camera:
    1. DLT finds the 3x4 projection matrix, which is split into K, R and t.
    2. K is simplified to one focal length with the principal point at the image centre.
       A full K from a few hand clicks is too sensitive to click error to be useful.
    3. solvePnP finds R and t for that K. The focal length is then adjusted, solving PnP
       each time, to give the smallest reprojection error.

World frame, in metres and right-handed: the origin is the back-left floor corner, x points
to the right wall, y to the front wall and z up. A world point X maps to the camera as
R @ X + t. Lens distortion is not modelled.

Dependencies: numpy and opencv-python (the headless package may have no window support).
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Singles court dimensions in metres (World Squash specifications)
COURT_WIDTH = 6.40
COURT_LENGTH = 9.75
SHORT_LINE_Y = 4.26  # back wall to the back edge of the short line
SERVICE_BOX_SIZE = 1.60  # inside width and length of a service box
TIN_HEIGHT = 0.48  # floor to the top edge of the tin
SERVICE_LINE_HEIGHT = 1.78  # floor to the bottom edge of the service line
OUT_LINE_HEIGHT = 4.57  # floor to the bottom edge of the front wall out line
BACK_OUT_LINE_HEIGHT = (
    2.13  # the side wall out lines slope down to this at the back wall
)
LINE_WIDTH = 0.05

# BGR colour around the drawn court
COURT_BACKGROUND = (45, 32, 24)

# Floorboards across the width of the drawn court
FLOORBOARD_COUNT = 24

# DLT has 11 unknowns and each point gives 2 equations
MIN_POINTS = 6

# Largest accepted reprojection errors, as fractions of the longer image side (19 and 38 px at
# 1920). Careful clicks give a few pixels. The rest is room for lens distortion, which is not
# modelled. The RMS limit catches a wrong camera, and the point limit a single misplaced click,
# which the RMS averages away.
MAX_RMS_FRACTION = 0.01
MAX_POINT_FRACTION = 0.02

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# Point name -> what to click, and its (x, y, z) in metres
type CourtPoints = dict[str, tuple[str, tuple[float, float, float]]]

# Point name -> labelled (x, y) in image pixels
type Clicks = dict[str, tuple[float, float]]


class CalibrationError(RuntimeError):
    """
    Raised when a camera cannot be calibrated from the labelled points.
    """


def court_points(tin_height: float = TIN_HEIGHT) -> CourtPoints:
    """
    Build the points to label, in the order they are asked for.

    Arguments:
    tin_height: (float) floor to the top edge of the tin in metres

    Return:
    (dict) point name -> (what to click, (x, y, z) in metres)
    """

    points: CourtPoints = {}
    for side, x in (("left", 0.0), ("right", COURT_WIDTH)):
        label = side.upper()
        points[f"{side}_back_corner"] = (
            f"{label} back corner: floor meets side wall and back wall",
            (x, 0.0, 0.0),
        )
        points[f"{side}_short_line"] = (
            f"{label} short line: its BACK edge meets the side wall",
            (x, SHORT_LINE_Y, 0.0),
        )
        points[f"{side}_tin"] = (
            f"{label} front corner: TOP edge of the tin",
            (x, COURT_LENGTH, tin_height),
        )
        points[f"{side}_service_line"] = (
            f"{label} front corner: BOTTOM edge of the service line",
            (x, COURT_LENGTH, SERVICE_LINE_HEIGHT),
        )
        points[f"{side}_out_line"] = (
            f"{label} front corner: BOTTOM edge of the out line",
            (x, COURT_LENGTH, OUT_LINE_HEIGHT),
        )

    # The box is 1.60 m square inside its lines, so its inside corners are the exact ones
    box_back_y = SHORT_LINE_Y - SERVICE_BOX_SIZE
    for side, x, box_x in (
        ("left", 0.0, SERVICE_BOX_SIZE),
        ("right", COURT_WIDTH, COURT_WIDTH - SERVICE_BOX_SIZE),
    ):
        label = side.upper()
        points[f"{side}_box_front_inner"] = (
            f"{label} service box: INSIDE corner at the short line",
            (box_x, SHORT_LINE_Y, 0.0),
        )
        points[f"{side}_box_back_inner"] = (
            f"{label} service box: INSIDE corner nearest the back wall and mid-court",
            (box_x, box_back_y, 0.0),
        )
        points[f"{side}_box_back_wall"] = (
            f"{label} service box: INSIDE corner at the side wall, back line",
            (x, box_back_y, 0.0),
        )
    points["t"] = (
        "T: middle of the half-court line, at the BACK edge of the short line",
        (COURT_WIDTH / 2, SHORT_LINE_Y, 0.0),
    )
    return points


def load_frame(file_path: Path, time_seconds: float = 0.0) -> np.ndarray:
    """
    Read an image, or one frame of a video.

    Arguments:
    file_path: (Path) image or video file
    time_seconds: (float) which moment of a video to use

    Return:
    (np.ndarray) BGR image
    """

    if not file_path.is_file():
        raise CalibrationError(f"{file_path} not found")
    if file_path.suffix.lower() in IMAGE_SUFFIXES:
        image = cv2.imread(str(file_path))
    else:
        capture = cv2.VideoCapture(str(file_path))
        capture.set(cv2.CAP_PROP_POS_MSEC, time_seconds * 1000)
        image = capture.read()[1]
        capture.release()
    if image is None:
        raise CalibrationError(f"could not read a frame from {file_path}")
    return image


# --------------------------------------------------------------------------
# Manual labelling
# --------------------------------------------------------------------------


def draw_solid_court(
    camera: dict[str, np.ndarray], size: tuple[int, int], tin_height: float = TIN_HEIGHT
) -> np.ndarray:
    """
    Draw the court with its floor, walls and lines, as a camera behind the back wall sees it.

    Arguments:
    camera: (dict) K, R and t of the camera
    size: (tuple) width and height of the drawing in pixels
    tin_height: (float) floor to the top edge of the tin in metres

    Return:
    (np.ndarray) BGR image
    """

    width, height = size
    # Drawn at 4 times the size and then shrunk, which gives smooth edges
    enlargement = 4
    court = np.full(
        (height * enlargement, width * enlargement, 3), COURT_BACKGROUND, np.uint8
    )

    def fill(
        colour: tuple[int, int, int], *corners: tuple[float, float, float]
    ) -> None:
        world = np.array(corners, dtype=float)
        pixels = project(world, camera["K"], camera["R"], camera["t"])
        pixels = (pixels + 0.5) * enlargement - 0.5
        cv2.fillPoly(court, [pixels.round().astype(np.int32)], colour)

    w, l, s, box = COURT_WIDTH, COURT_LENGTH, SHORT_LINE_Y, SERVICE_BOX_SIZE
    front_height, back_height, line_width = (
        OUT_LINE_HEIGHT,
        BACK_OUT_LINE_HEIGHT,
        LINE_WIDTH,
    )
    front_wall, side_wall, tin = (240, 240, 240), (205, 205, 205), (150, 150, 150)
    floor, board_gap, red = (125, 175, 215), (105, 152, 190), (45, 45, 200)

    fill(floor, (0, 0, 0), (w, 0, 0), (w, l, 0), (0, l, 0))
    # Thin gaps between the floorboards, which run from the back wall to the front wall
    for x in np.arange(1, FLOORBOARD_COUNT) * w / FLOORBOARD_COUNT:
        fill(board_gap, (x, 0, 0), (x + 0.015, 0, 0), (x + 0.015, l, 0), (x, l, 0))
    fill(front_wall, (0, l, 0), (w, l, 0), (w, l, front_height), (0, l, front_height))
    fill(tin, (0, l, 0), (w, l, 0), (w, l, tin_height), (0, l, tin_height))
    for x in (0, w):
        fill(side_wall, (x, 0, 0), (x, l, 0), (x, l, front_height), (x, 0, back_height))
        fill(
            red,
            (x, 0, back_height),
            (x, l, front_height),
            (x, l, front_height + line_width),
            (x, 0, back_height + line_width),
        )

    # The tin is labelled on its top edge, and the lines above it on their bottom edge
    for bottom in (tin_height - line_width, SERVICE_LINE_HEIGHT, front_height):
        fill(
            red,
            (0, l, bottom),
            (w, l, bottom),
            (w, l, bottom + line_width),
            (0, l, bottom + line_width),
        )
    fill(red, (0, s, 0), (w, s, 0), (w, s + line_width, 0), (0, s + line_width, 0))
    fill(
        red,
        ((w - line_width) / 2, 0, 0),
        ((w + line_width) / 2, 0, 0),
        ((w + line_width) / 2, s, 0),
        ((w - line_width) / 2, s, 0),
    )
    for wall_x, inner_x, outer_x in (
        (0, box, box + line_width),
        (w, w - box, w - box - line_width),
    ):
        fill(
            red,
            (inner_x, s, 0),
            (outer_x, s, 0),
            (outer_x, s - box - line_width, 0),
            (inner_x, s - box - line_width, 0),
        )
        fill(
            red,
            (wall_x, s - box, 0),
            (outer_x, s - box, 0),
            (outer_x, s - box - line_width, 0),
            (wall_x, s - box - line_width, 0),
        )

    return cv2.resize(court, size, interpolation=cv2.INTER_AREA)


def draw_court_guide(
    points: CourtPoints, size: tuple[int, int]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Draw a 3D court seen from above and behind the back wall, to show where the points are.

    Arguments:
    points: (dict) output of court_points
    size: (tuple) width and height of the drawing in pixels

    Return:
    (tuple) BGR image, and a dict of point name -> (x, y) pixel in it
    """

    # A camera in the middle of the court's width, tilted down. Its numbers were chosen so that
    # the court fills a drawing of 300 x 350 pixels.
    width, height = size
    position, tilt = np.array([COURT_WIDTH / 2, -7.0, 9.0]), np.radians(34)
    rotation = np.array(
        [[1, 0, 0], [0, -np.sin(tilt), -np.cos(tilt)], [0, np.cos(tilt), -np.sin(tilt)]]
    )
    focal = 1.38 * width
    k = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])

    camera = {"K": k, "R": rotation, "t": -rotation @ position}
    guide = draw_solid_court(camera, size, tin_height=points["left_tin"][1][2])
    world = np.array([position_m for _, position_m in points.values()])
    pixels = project(world, k, rotation, camera["t"])
    return guide, dict(zip(points, pixels))


class PointPicker:
    """
    Popup window for labelling the court points in one image.

    The magnifier on the right follows the cursor, and one click labels the point. The guide
    below it shows where on the court that point is. The image stays at the top left, which keeps
    window and view coordinates the same.
    """

    MAX_VIEW = (1160, 720)  # with the magnifier, this fits a 13-inch laptop screen
    MAGNIFIER_SIZE = 300  # width and height in display pixels
    MAGNIFIER_ZOOM = 5  # how much larger than the view the magnifier shows the image
    GUIDE_HEIGHT = 350  # it is as wide as the magnifier
    CAPTION_HEIGHT = 60
    MIN_WINDOW_WIDTH = 900  # room for the caption beside an upright image

    def __init__(self, image: np.ndarray, points: CourtPoints, title: str) -> None:
        """
        Arguments:
        image: (np.ndarray) BGR image to label
        points: (dict) output of court_points
        title: (str) window title
        """

        self.image = image
        self.points = points
        self.names = list(points)
        self.title = title
        self.clicks: Clicks = {}  # point name -> (x, y) in image pixels
        self.index = 0  # which point is being asked for
        self.cursor = (0, 0)  # in view pixels
        height, width = image.shape[:2]
        self.scale = min(self.MAX_VIEW[0] / width, self.MAX_VIEW[1] / height, 1.0)
        self.view_size = (round(width * self.scale), round(height * self.scale))
        self.view = cv2.resize(image, self.view_size, interpolation=cv2.INTER_AREA)
        self.empty_guide, self.guide_pixels = draw_court_guide(
            points, (self.MAGNIFIER_SIZE, self.GUIDE_HEIGHT)
        )

    def cursor_pixel(self) -> tuple[float, float]:
        """
        Return the (x, y) image pixel under the cursor. Pixel centres are at whole numbers, as
        OpenCV expects.
        """

        x, y = ((v + 0.5) / self.scale - 0.5 for v in self.cursor)
        return x, y

    def on_mouse(
        self, event: int, x: int, y: int, flags: int = 0, param: Any = None
    ) -> None:
        """
        Move the magnifier with the cursor, and label the current point on a click.
        """

        # Ignore the magnifier, the guide and the caption
        if not (0 <= x < self.view_size[0] and 0 <= y < self.view_size[1]):
            return
        self.cursor = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and self.index < len(self.names):
            self.clicks[self.names[self.index]] = self.cursor_pixel()
            self.index += 1

    def skip(self) -> None:
        """
        Leave the current point unlabelled, for a point that is out of view.
        """

        if self.index < len(self.names):
            self.index += 1

    def undo(self) -> None:
        """
        Go back to the previous point and remove its label.
        """

        if self.index > 0:
            self.index -= 1
            self.clicks.pop(self.names[self.index], None)

    def draw_magnifier(self) -> np.ndarray:
        """
        Enlarge the image around the cursor. It is cut from the full resolution image without
        any labels, so it shows more detail than the view and nothing is hidden.

        Return:
        (np.ndarray) square BGR image with a cross on the pixel that a click would label
        """

        size = self.MAGNIFIER_SIZE
        zoom = self.scale * self.MAGNIFIER_ZOOM
        centre = size // 2
        x, y = self.cursor_pixel()
        matrix = np.array([[zoom, 0, centre - zoom * x], [0, zoom, centre - zoom * y]])
        magnifier = cv2.warpAffine(
            self.image, matrix, (size, size), flags=cv2.INTER_LINEAR
        )
        # The black outline keeps the cross visible on any background
        for colour, length, thickness in (((0, 0, 0), 18, 3), ((0, 255, 0), 16, 1)):
            cv2.drawMarker(
                magnifier, (centre, centre), colour, cv2.MARKER_CROSS, length, thickness
            )
        return magnifier

    def draw_guide(self) -> np.ndarray:
        """
        Draw the court with a target on the point to click, and a dot on those already labelled.

        Return:
        (np.ndarray) BGR image, GUIDE_HEIGHT high and as wide as the magnifier
        """

        guide = self.empty_guide.copy()
        for name in self.clicks:
            x, y = (round(v) for v in self.guide_pixels[name])
            cv2.circle(guide, (x, y), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(guide, (x, y), 3, (0, 255, 0), -1, cv2.LINE_AA)
        if self.index < len(self.names):
            x, y = (round(v) for v in self.guide_pixels[self.names[self.index]])
            for colour, extra in (((0, 0, 0), 3), ((0, 255, 255), 0)):
                cv2.circle(guide, (x, y), 13, colour, 2 + extra, cv2.LINE_AA)
                cv2.circle(guide, (x, y), 4 + extra // 2, colour, -1, cv2.LINE_AA)
        return guide

    def draw_label(
        self, view: np.ndarray, number: int, pixel: tuple[float, float]
    ) -> None:
        """
        Draw a labelled point as a numbered ring. The black outline keeps it visible on any
        background, and the ring leaves the labelled spot itself in sight.

        Arguments:
        view: (np.ndarray) BGR image to draw on
        number: (int) number of the point
        pixel: (tuple) labelled (x, y) in image pixels
        """

        x, y = (round((v + 0.5) * self.scale - 0.5) for v in pixel)
        # The number goes above and to the right, or on the other side if it would be cut off
        text_x = x + 16 if x + 60 < view.shape[1] else x - 50
        text_y = y - 10 if y > 34 else y + 28
        for colour, extra in (((0, 0, 0), 3), ((0, 255, 0), 0)):
            cv2.circle(view, (x, y), 12, colour, 2 + extra, cv2.LINE_AA)
            cv2.circle(view, (x, y), 2 + extra // 2, colour, -1, cv2.LINE_AA)
            cv2.putText(
                view,
                str(number),
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                colour,
                2 + extra,
                cv2.LINE_AA,
            )

    def render(self) -> np.ndarray:
        """
        Draw the window: the labelled image, with the magnifier and the guide beside it and a
        caption below.

        Return:
        (np.ndarray) BGR image for the window
        """

        view = self.view.copy()
        for name, pixel in self.clicks.items():
            self.draw_label(view, self.names.index(name) + 1, pixel)

        view_width, view_height = self.view_size
        size = self.MAGNIFIER_SIZE
        window_width = max(view_width + size, self.MIN_WINDOW_WIDTH)
        content_height = max(view_height, size + self.GUIDE_HEIGHT)
        window = np.zeros(
            (content_height + self.CAPTION_HEIGHT, window_width, 3), np.uint8
        )
        window[:view_height, :view_width] = view
        window[:size, view_width : view_width + size] = self.draw_magnifier()
        window[size : size + self.GUIDE_HEIGHT, view_width : view_width + size] = (
            self.draw_guide()
        )

        if self.index >= len(self.names):
            prompt = "All done. Press ENTER to accept, or U to undo"
        else:
            prompt = (
                f"{self.index + 1}/{len(self.names)}  "
                f"{self.points[self.names[self.index]][0]}"
            )
        cv2.putText(
            window,
            prompt,
            (10, content_height + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            window,
            "Click: label point    U: undo    S: skip point not in view    Q: quit",
            (10, content_height + 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return window

    def run(self) -> Clicks:
        """
        Show the window until every point is labelled or skipped, and accepted.

        Return:
        (dict) point name -> (x, y) in image pixels
        """

        cv2.namedWindow(self.title, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(self.title, self.render())
        cv2.setMouseCallback(self.title, self.on_mouse)
        try:
            while True:
                cv2.imshow(self.title, self.render())
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("u"), ord("U")):
                    self.undo()
                elif key in (ord("s"), ord("S")):
                    self.skip()
                elif key in (13, 10) and self.index >= len(self.names):
                    return self.clicks
                elif (
                    key in (ord("q"), ord("Q"), 27)
                    or cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1
                ):
                    raise CalibrationError("labelling was cancelled")
        finally:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------


def normalising_transform(points: np.ndarray) -> np.ndarray:
    """
    Build the transform that centres points on 0 with a mean distance of sqrt(dimensions).

    Arguments:
    points: (np.ndarray) N x D points

    Return:
    (np.ndarray) (D + 1) x (D + 1) matrix
    """

    dimensions = points.shape[1]
    centre = points.mean(axis=0)
    spread = np.linalg.norm(points - centre, axis=1).mean()
    if spread == 0:
        raise CalibrationError("all the labelled points are in the same place")
    scale = np.sqrt(dimensions) / spread
    transform = np.diag([scale] * dimensions + [1.0])
    transform[:dimensions, dimensions] = -scale * centre
    return transform


def solve_dlt(world: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """
    Find the projection matrix with the normalised Direct Linear Transform.

    Arguments:
    world: (np.ndarray) N x 3 court points in metres
    pixels: (np.ndarray) N x 2 image points

    Return:
    (np.ndarray) 3 x 4 projection matrix, signed so that points in front have positive depth
    """

    if len(world) < MIN_POINTS:
        raise CalibrationError(
            f"DLT needs at least {MIN_POINTS} points, got {len(world)}"
        )
    world_transform = normalising_transform(world)
    pixel_transform = normalising_transform(pixels)
    world_h = np.column_stack((world, np.ones(len(world)))) @ world_transform.T
    pixels_h = np.column_stack((pixels, np.ones(len(pixels)))) @ pixel_transform.T

    rows = []
    for point, (u, v, _) in zip(world_h, pixels_h):
        rows.append(np.concatenate((point, np.zeros(4), -u * point)))
        rows.append(np.concatenate((np.zeros(4), point, -v * point)))
    _, singular_values, vt = np.linalg.svd(np.array(rows))
    # A second near-zero singular value means more than one camera fits the points
    if singular_values[10] < 1e-3 * singular_values[0]:
        raise CalibrationError(
            "the labelled points do not determine the camera: label more "
            "points, on both the floor and the front wall"
        )

    projection = np.linalg.inv(pixel_transform) @ vt[-1].reshape(3, 4) @ world_transform
    if np.linalg.det(projection[:, :3]) < 0:
        projection = -projection
    if np.any(np.column_stack((world, np.ones(len(world)))) @ projection[2] <= 0):
        raise CalibrationError(
            "the points only fit a mirrored court: check that left and right "
            "are as seen facing the front wall"
        )
    return projection


def decompose_projection(
    projection: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split a projection matrix into K [R | t] with an RQ decomposition.

    Arguments:
    projection: (np.ndarray) 3 x 4 projection matrix with a positive left determinant

    Return:
    (tuple) K (3 x 3, K[2, 2] = 1), R (3 x 3 rotation) and t (3,)
    """

    # RQ of M is QR of M with its rows reversed and transposed
    q, r = np.linalg.qr(projection[::-1, :3].T)
    k, rotation = r.T[::-1, ::-1], q.T[::-1]
    signs = np.diag(np.sign(np.diag(k)))
    k, rotation = k @ signs, signs @ rotation
    translation = np.linalg.solve(k, projection[:, 3])
    return k / k[2, 2], rotation, translation


def project(
    world: np.ndarray, k: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """
    Project court points into the image.

    Arguments:
    world: (np.ndarray) N x 3 points in metres
    k, rotation, translation: camera parameters

    Return:
    (np.ndarray) N x 2 pixels
    """

    camera = (world @ rotation.T + translation) @ k.T
    return camera[:, :2] / camera[:, 2:]


def rms_error(
    world: np.ndarray,
    pixels: np.ndarray,
    k: np.ndarray,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> float:
    """
    Return the RMS distance in pixels between labelled and reprojected points.
    """

    residuals = project(world, k, rotation, translation) - pixels
    return float(np.sqrt((residuals**2).sum(axis=1).mean()))


def solve_pnp(
    world: np.ndarray, pixels: np.ndarray, k: np.ndarray
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Find the camera pose for a known K.

    Return:
    (tuple) R (3 x 3) and t (3,), or None if no pose puts the court in front of the camera
    """

    found, rvec, tvec = cv2.solvePnP(world, pixels, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not found:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(world, pixels, k, None, rvec, tvec)
    rotation, translation = cv2.Rodrigues(rvec)[0], tvec.ravel()
    if np.any(world @ rotation[2] + translation[2] <= 0):
        return None
    return rotation, translation


def calibrate(
    world: np.ndarray, pixels: np.ndarray, image_size: tuple[int, int]
) -> dict[str, Any]:
    """
    Find K, R and t of one camera with DLT followed by solvePnP.

    Arguments:
    world: (np.ndarray) N x 3 court points in metres
    pixels: (np.ndarray) N x 2 labelled image points
    image_size: (tuple) image width and height in pixels

    Return:
    (dict) K, R, t, rms_px, errors_px (one per point), and the unsimplified DLT result as
    dlt_K and dlt_rms_px
    """

    dlt_k, dlt_rotation, dlt_translation = decompose_projection(
        solve_dlt(world, pixels)
    )
    width, height = image_size

    def intrinsics(focal: float) -> np.ndarray:
        return np.array(
            [[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]]
        )

    def pnp_error(log_focal: float) -> float:
        k = intrinsics(np.exp(log_focal))
        pose = solve_pnp(world, pixels, k)
        return np.inf if pose is None else rms_error(world, pixels, k, *pose)

    # Search around the DLT focal length: a coarse sweep, then finer ones around the best value
    centre = np.log(np.sqrt(dlt_k[0, 0] * dlt_k[1, 1]))
    half_range = np.log(4)
    for _ in range(6):
        candidates = np.linspace(centre - half_range, centre + half_range, 41)
        centre = candidates[np.argmin([pnp_error(c) for c in candidates])]
        half_range /= 10

    k = intrinsics(np.exp(centre))
    pose = solve_pnp(world, pixels, k)
    if pose is None:
        raise CalibrationError(
            "solvePnP found no valid pose: check the labelled points"
        )
    return {
        "K": k,
        "R": pose[0],
        "t": pose[1],
        "rms_px": rms_error(world, pixels, k, *pose),
        "errors_px": np.linalg.norm(project(world, k, *pose) - pixels, axis=1),
        "dlt_K": dlt_k,
        "dlt_rms_px": rms_error(world, pixels, dlt_k, dlt_rotation, dlt_translation),
    }


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def draw_overlay(
    image: np.ndarray, camera: dict[str, Any], clicks: Clicks, points: CourtPoints
) -> np.ndarray:
    """
    Draw the court through the solved camera (green) and the labelled points (red).

    Arguments:
    image: (np.ndarray) BGR image that was labelled
    camera: (dict) output of calibrate
    clicks: (dict) point name -> (x, y) in image pixels
    points: (dict) output of court_points

    Return:
    (np.ndarray) copy of the image with the drawing
    """

    w, l, s = COURT_WIDTH, COURT_LENGTH, SHORT_LINE_Y
    segments = [
        ((0, 0, 0), (w, 0, 0)),
        ((0, 0, 0), (0, l, 0)),
        ((w, 0, 0), (w, l, 0)),
        ((0, s, 0), (w, s, 0)),
        ((w / 2, 0, 0), (w / 2, s, 0)),
        ((0, l, 0), (0, l, OUT_LINE_HEIGHT)),
        ((w, l, 0), (w, l, OUT_LINE_HEIGHT)),
    ]
    box_back_y = s - SERVICE_BOX_SIZE
    for wall_x, box_x in ((0, SERVICE_BOX_SIZE), (w, w - SERVICE_BOX_SIZE)):
        segments.append(((box_x, s, 0), (box_x, box_back_y, 0)))
        segments.append(((box_x, box_back_y, 0), (wall_x, box_back_y, 0)))
    tin_height = points["left_tin"][1][2]
    for height in (0, tin_height, SERVICE_LINE_HEIGHT, OUT_LINE_HEIGHT):
        segments.append(((0, l, height), (w, l, height)))

    overlay = image.copy()
    thickness = max(1, round(image.shape[1] / 1000))
    limit = 10 * max(image.shape[:2])
    for start, end in segments:
        # Draw in short pieces, leaving out any that are behind the camera or far off screen
        line = np.linspace(start, end, 50)
        depth = line @ camera["R"][2] + camera["t"][2]
        line = line[depth > 0.05]
        if len(line) < 2:
            continue
        pixels = project(line, camera["K"], camera["R"], camera["t"])
        for a, b in itertools.pairwise(pixels):
            if max(np.abs(a).max(), np.abs(b).max()) < limit:
                cv2.line(
                    overlay,
                    tuple(int(v) for v in a.round()),
                    tuple(int(v) for v in b.round()),
                    (0, 255, 0),
                    thickness,
                    cv2.LINE_AA,
                )
    for pixel in clicks.values():
        cv2.drawMarker(
            overlay,
            tuple(round(v) for v in pixel),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            12 * thickness,
            thickness,
            cv2.LINE_AA,
        )
    return overlay


def calibrate_view(
    file_path: Path, image: np.ndarray, clicks: Clicks, points: CourtPoints
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Calibrate one camera from its labels, print the result and pack it for the JSON file.

    Arguments:
    file_path: (Path) file the image came from
    image: (np.ndarray) labelled image
    clicks: (dict) point name -> (x, y) in image pixels
    points: (dict) output of court_points

    Return:
    (tuple) camera (output of calibrate) and its JSON-ready dict
    """

    names = list(clicks)
    world = np.array([points[name][1] for name in names], dtype=float).reshape(-1, 3)
    pixels = np.array([clicks[name] for name in names], dtype=float).reshape(-1, 2)
    height, width = image.shape[:2]
    camera = calibrate(world, pixels, (width, height))
    position = -camera["R"].T @ camera["t"]

    print(f"\n{file_path} ({width} x {height})")
    with np.printoptions(precision=4, suppress=True):
        print(f"K =\n{camera['K']}\nR =\n{camera['R']}\nt = {camera['t']}")
        print(f"camera position (m) = {position}")
    print(
        f"reprojection error: {camera['rms_px']:.2f} px RMS "
        f"(DLT alone: {camera['dlt_rms_px']:.2f} px)"
    )
    for name, error in zip(names, camera["errors_px"]):
        print(f"  {name:20s} {error:6.2f} px")

    return camera, {
        "file": str(file_path),
        "image_size": [width, height],
        "K": camera["K"].tolist(),
        "R": camera["R"].tolist(),
        "t": camera["t"].tolist(),
        "position_m": position.tolist(),
        "rms_px": camera["rms_px"],
        "dlt_K": camera["dlt_K"].tolist(),
        "dlt_rms_px": camera["dlt_rms_px"],
        "labels_px": {name: list(pixel) for name, pixel in clicks.items()},
    }


def check_fit(
    camera: dict[str, Any], names: list[str], image_size: tuple[int, int]
) -> None:
    """
    Raise CalibrationError if the solved camera does not fit the labels.

    Arguments:
    camera: (dict) output of calibrate
    names: (list[str]) labelled point names, in the order they were given to calibrate
    image_size: (tuple) image width and height in pixels
    """

    max_rms = MAX_RMS_FRACTION * max(image_size)
    max_point_error = MAX_POINT_FRACTION * max(image_size)
    worst = int(np.argmax(camera["errors_px"]))
    worst_error = camera["errors_px"][worst]
    if camera["rms_px"] > max_rms or worst_error > max_point_error:
        raise CalibrationError(
            f"the camera does not fit the labels: {camera['rms_px']:.1f} px RMS (limit "
            f"{max_rms:.1f}), and {worst_error:.1f} px at the worst point, {names[worst]} (limit "
            f"{max_point_error:.1f}). Check the overlay for misplaced points, starting with that "
            "one, or label more points on both the floor and the front wall. Strong lens "
            "distortion can also cause this"
        )


def main(argv: list[str] | None = None) -> None:
    """
    Label and calibrate both cameras, then write the JSON file and the overlay images.

    Arguments:
    argv: (list[str] | None) command line arguments, or None to use sys.argv
    """

    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument(
        "a", type=Path, help="camera A (video or image of the empty court)"
    )
    parser.add_argument(
        "b", type=Path, help="camera B (video or image of the empty court)"
    )
    parser.add_argument(
        "--time",
        type=float,
        default=0.0,
        help="moment of a video to label, in seconds (default 0)",
    )
    parser.add_argument(
        "--tin-height",
        type=float,
        default=TIN_HEIGHT,
        help="top edge of the tin in metres (default 0.48; 0.43 on pro courts)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("out/calibration.json"),
        help="JSON file to write (default out/calibration.json)",
    )
    args = parser.parse_args(argv)

    points = court_points(args.tin_height)
    try:
        # Read both files first, so a bad path does not waste any labelling
        images = {
            name: load_frame(path, args.time)
            for name, path in (("a", args.a), ("b", args.b))
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cameras = {}
        for name, path in (("a", args.a), ("b", args.b)):
            title = f"Camera {name.upper()} - {path.name}"
            clicks = PointPicker(images[name], points, title).run()
            camera, cameras[name] = calibrate_view(path, images[name], clicks, points)
            overlay_path = args.out.with_name(f"{args.out.stem}_{name}.jpg")
            cv2.imwrite(
                str(overlay_path), draw_overlay(images[name], camera, clicks, points)
            )
            print(f"wrote {overlay_path}")
            # Checked after the overlay is written, because it helps to find a wrong label
            check_fit(camera, list(clicks), images[name].shape[1::-1])
            # Written after each camera, so a problem with B does not lose A
            args.out.write_text(json.dumps(cameras, indent=2))
    except CalibrationError as error:
        sys.exit(f"Error: {error}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
