"""
Two-camera geometry: camera scaling, epipolar lines, lines of sight and triangulation.
Court coordinates are in metres from the back-left floor corner: x right, y to the front wall, z up.
A world point X maps into a camera as R @ X + t. Pixels are at tracking resolution.
"""

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from camera_setup.calibrate_cameras import COURT_LENGTH, COURT_WIDTH, project

# Starting values, not tested on real footage

# Slack around the court, so calibration error does not drop a ball near a wall
COURT_MARGIN_M = 0.3

# Highest ball position accepted
MAX_BALL_HEIGHT_M = 7.0


@dataclass(frozen=True)
class Camera:
    """
    One calibrated camera. intrinsics is K at tracking resolution.
    """

    intrinsics: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray


def scaled_camera(calibration: dict[str, Any], tracking_width: int) -> Camera:
    """
    Scale a full resolution calibration to the size the ball is tracked at.

    Arguments:
    calibration: (dict) one camera's entry in the calibration JSON
    tracking_width: (int) width of the tracked frames in pixels

    Return:
    (Camera) the camera with K scaled
    """

    scale = tracking_width / calibration["image_size"][0]
    intrinsics = np.array(calibration["K"], dtype=float)
    intrinsics[0, 0] *= scale
    intrinsics[1, 1] *= scale
    # Pixel centres are whole numbers, so scale about the image edge at -0.5
    intrinsics[:2, 2] = (intrinsics[:2, 2] + 0.5) * scale - 0.5
    return Camera(
        intrinsics,
        np.array(calibration["R"], dtype=float),
        np.array(calibration["t"], dtype=float),
    )


def fundamental_matrix(point_camera: Camera, line_camera: Camera) -> np.ndarray:
    """
    Compute the matrix F that turns a pixel in one camera into a line in the other.

    Arguments:
    point_camera: (Camera) camera the pixel is from
    line_camera: (Camera) camera the line is in

    Return:
    (np.ndarray) 3 x 3 fundamental matrix
    """

    relative_rotation = line_camera.rotation @ point_camera.rotation.T
    x, y, z = line_camera.translation - relative_rotation @ point_camera.translation
    # skew @ v is the cross product of the relative translation and v
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (
        np.linalg.inv(line_camera.intrinsics).T
        @ skew
        @ relative_rotation
        @ np.linalg.inv(point_camera.intrinsics)
    )


def epipolar_line(fundamental: np.ndarray, pixel: tuple[float, float]) -> np.ndarray:
    """
    Find the line on which the other camera must see the same ball.

    Arguments:
    fundamental: (np.ndarray) 3 x 3 fundamental matrix
    pixel: (tuple[float, float]) (x, y) of the ball

    Return:
    (np.ndarray) (a, b, c) of a*x + b*y + c = 0, scaled to give signed distance in pixels
    """

    line = fundamental @ [pixel[0], pixel[1], 1.0]
    return line / math.hypot(line[0], line[1])


def sight_line(
    camera: Camera, pixel: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """
    Find the line in the court on which a camera sees a pixel.

    Arguments:
    camera: (Camera) the camera
    pixel: (tuple[float, float]) (x, y) in its picture

    Return:
    (tuple[np.ndarray, np.ndarray]) position of the camera in metres, and direction of length 1
    """

    origin = -camera.rotation.T @ camera.translation
    direction = camera.rotation.T @ np.linalg.solve(
        camera.intrinsics, [pixel[0], pixel[1], 1.0]
    )
    return origin, direction / np.linalg.norm(direction)


def project_to_pixel(camera: Camera, position_m: np.ndarray) -> tuple[float, float]:
    """
    Find where a camera sees a court position.

    Arguments:
    camera: (Camera) the camera
    position_m: (np.ndarray) [x, y, z] in metres

    Return:
    (tuple[float, float]) (x, y) pixel, which can be outside the picture
    """

    x, y = project(
        np.array([position_m]), camera.intrinsics, camera.rotation, camera.translation
    )[0]
    return float(x), float(y)


def triangulate(
    camera_a: Camera,
    camera_b: Camera,
    pixel_a: tuple[float, float],
    pixel_b: tuple[float, float],
) -> np.ndarray:
    """
    Find the 3D position of a ball seen by both cameras.

    Arguments:
    camera_a: (Camera) calibration of camera A
    camera_b: (Camera) calibration of camera B
    pixel_a: (tuple[float, float]) (x, y) of the ball in A
    pixel_b: (tuple[float, float]) (x, y) of the ball in B

    Return:
    (np.ndarray) [x, y, z] court position in metres
    """

    projection_a, projection_b = (
        camera.intrinsics @ np.column_stack((camera.rotation, camera.translation))
        for camera in (camera_a, camera_b)
    )
    # OpenCV needs 2 x 1 columns and silently misreads a flat [x, y]
    column_a, column_b = (
        np.array(pixel, dtype=float).reshape(2, 1) for pixel in (pixel_a, pixel_b)
    )
    homogeneous = cv2.triangulatePoints(projection_a, projection_b, column_a, column_b)[
        :, 0
    ]
    return homogeneous[:3] / homogeneous[3]


def inside_court(position_m: np.ndarray) -> bool:
    """
    Check that a position is in the court, with a margin for error.

    Arguments:
    position_m: (np.ndarray) [x, y, z] in metres

    Return:
    (bool) True if the position is plausible
    """

    x, y, z = position_m
    return bool(
        -COURT_MARGIN_M <= x <= COURT_WIDTH + COURT_MARGIN_M
        and -COURT_MARGIN_M <= y <= COURT_LENGTH + COURT_MARGIN_M
        and -COURT_MARGIN_M <= z <= MAX_BALL_HEIGHT_M
    )
