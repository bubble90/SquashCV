"""Camera fitting for close rear views and moving phones."""

import cv2 as cv
import numpy as np

from .camera import (
    camera_pose,
    fit_court,
    fit_marks,
    landmarks,
    plausible,
    predict,
    project,
    refine_court,
    skewed,
)

MIRROR = (1, 0, 6, 5, 4, 3, 2, 9, 8, 7)
FLOOR = [fit_court.LANDMARKS_M[k] for k in fit_court.ORDER]

# A far fit (back corners far outside the frame) must come from a camera like this.
MAX_AXIS_COSINE = 0.1  # recovered floor axes must be this close to perpendicular
FOCAL_WIDTHS = (0.25, 2.5)  # focal length in image widths: 150 to 22 degrees across
CAMERA_HEIGHT_M = (0.5, 8.0)
CAMERA_SIDE_M = 1.0  # how far outside the side walls the camera may stand
CAMERA_BEHIND_M = 6.0  # how far behind the back wall the camera may stand
# Painted-line support: samples found within LINE_TOL_PX of the projected line.
LINE_TOL_PX = 3.0
SIDE_LINES = ("left_box_rear", "right_box_rear", "left_box_side", "right_box_side")


def close_geometry(matrix):
    """Allow off-screen rear corners, but bound perspective and visible floor depth."""
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8:
        return False
    p = project(matrix, [(0, 0), (6.4, 0), (3.2, 5.465), (0, 9.75), (6.4, 9.75)])
    if p is None:
        return False
    (x, y), (u, v), (tx, ty), (l, b), (r, d) = p
    return bool(
        300 < u - x < 1550
        and u - x < r - l < 5500
        and abs(y - v) < 120
        and 400 < tx < 1520
        and max(y, v) + 40 < ty < min(b, d) - 45
        and 320 < ty < 1040
        and l < tx < r
        and min(y, v) > 15
        and 0 <= x < u < 1920
        and max(b, d) < 3500
        and not skewed(matrix)
    )


def consensus(points, flipped):
    # Require both views to place the same landmarks near each other.
    marks = {}
    for i, (x, y, s) in enumerate(points):
        u, v, t = flipped[MIRROR[i]]
        u = 1919 - u
        if min(s, t) >= 0.35 and np.hypot(u - x, v - y) <= 25:
            marks[fit_court.ORDER[i]] = ((x + u) / 2, (y + v) / 2)
    if (
        len(marks) < 7
        or not {"front_left", "front_right", "t_point"} <= marks.keys()
        or not {"service_left_rear", "service_right_rear"} & marks.keys()
    ):
        return None
    fit = fit_marks(marks)
    if (
        not fit
        or len(fit[1]) != len(marks)
        or fit[2] > 10
        or not close_geometry(fit[0])
    ):
        return None
    return fit[0]


def close_court(rgb, points, flipped):
    h = consensus(points, flipped)
    if h is None:
        return None
    refined, report = refine_court.refine(h, rgb)
    if report["accepted"] and close_geometry(refined):
        return refined
    # Grazing views can make refinement unstable in metres. Require evidence
    # along the actual short and half lines before retaining the initial fit.
    _, _, names = refine_court.measure(h, rgb.astype(np.float32), 6.0)
    if (
        np.count_nonzero(names == "short") >= 20
        and np.count_nonzero(names == "half") >= 8
    ):
        return h
    return None


def near_camera(matrix, shape):
    """A real camera behind the service boxes, above the floor, near the court."""
    if matrix is None or not np.isfinite(matrix).all():
        return False
    pose = camera_pose(matrix, shape[1], shape[0])
    if pose is None:
        return False
    focal, cosine, (x, y, z) = pose
    return bool(
        FOCAL_WIDTHS[0] * shape[1] < focal < FOCAL_WIDTHS[1] * shape[1]
        and abs(cosine) <= MAX_AXIS_COSINE
        and CAMERA_HEIGHT_M[0] <= -z <= CAMERA_HEIGHT_M[1]
        and -CAMERA_SIDE_M <= x <= fit_court.W_M + CAMERA_SIDE_M
        and fit_court.SVC_Y <= y <= fit_court.L_M + CAMERA_BEHIND_M
    )


def painted(matrix, rgb):
    """Painted stripes on the short line, the half line and one service-box line."""
    points, lines, names = refine_court.measure(matrix, rgb.astype(np.float32), 6.0)
    if not len(points):
        return False
    image_lines = lines @ np.linalg.inv(matrix)
    distance = np.abs((image_lines[:, :2] * points).sum(1) + image_lines[:, 2])
    near = names[distance / np.hypot(*image_lines[:, :2].T) <= LINE_TOL_PX]
    count = {
        n: int(np.count_nonzero(near == n)) for n in ("short", "half", *SIDE_LINES)
    }
    return bool(
        count["short"] >= 20
        and count["half"] >= 8
        and max(count[n] for n in SIDE_LINES) >= 8
    )


def far_fit(rgb, points):
    """A confident full fit whose back corners fall far outside a close, wide frame."""
    marks = {k: (x, y) for k, (x, y, s) in zip(fit_court.ORDER, points) if s >= 0.5}
    if (
        len(marks) < 6
        or "t_point" not in marks
        or not {"front_left", "front_right"} & marks.keys()
        or not {"service_left_rear", "service_center_rear", "service_right_rear"}
        & marks.keys()
    ):
        return None
    fit = fit_marks(marks)
    if not fit or len(fit[1]) != len(marks) or fit[2] > 8:
        return None
    refined, report = refine_court.refine(fit[0], rgb)
    h = refined if report["accepted"] else fit[0]
    if plausible(h, rear=np.inf) and near_camera(h, rgb.shape) and painted(h, rgb):
        return h
    return None


def close_fit(rgb, points, flipped):
    """Close, then far, rear views that the broadcast bounds reject: (matrix, method)."""
    h = close_court(rgb, points, flipped)
    if h is not None:
        return h, "close-court"
    h = far_fit(rgb, points)
    if h is not None:
        return h, "far-court"
    return None


def lock_fit(rgb):
    """The kit's own Court Lock fit, kept only if a real camera near the court explains it.

    Court Lock on its own also accepts oblique and distorted views. The
    camera position must be one `near_camera` allows. Nothing here checks the
    painted lines, so treat the result as roughly right.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            h = predict.court_lock(rgb)
        except np.linalg.LinAlgError:
            return None
    return h if h is not None and near_camera(h, rgb.shape) else None


def static_fit(rgb, points, flipped):
    """Every fallback for a fixed view, most demanding first: (matrix, method)."""
    found = close_fit(rgb, points, flipped)
    if found is not None:
        return found
    h = lock_fit(rgb)
    return None if h is None else (h, "court-lock")


def shifted(first, second):
    delta = np.array(
        [
            [u - x, v - y]
            for (x, y, s), (u, v, t) in zip(first, second)
            if min(s, t) >= 0.5
        ]
    )
    if len(delta) < 4:
        return False
    offset = np.median(delta, axis=0)
    return bool(
        np.linalg.norm(offset) > 15
        and np.median(np.linalg.norm(delta - offset, axis=1)) < 20
    )


def moving_view(files):
    anchor = None
    for i in [*range(0, len(files) - 1, 10), len(files) - 1]:
        frame = cv.imread(str(files[i]))
        points = landmarks(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
        if anchor is None:
            if sum(p[2] >= 0.5 for p in points) >= 5:
                anchor = points
        elif shifted(anchor, points):
            return True
    return False


def reacquire(rgb, points, anchor):
    """Seed a new line fit from a recent lock when the front wall leaves view."""
    previous = project(anchor, FLOOR)
    if previous is None:
        return None
    indices = [i for i, (_, _, s) in enumerate(points) if s >= 0.5]
    if len(indices) < 5:
        return None
    observed = np.array([points[i][:2] for i in indices], dtype=float)
    transform, inliers = cv.estimateAffinePartial2D(
        previous[indices], observed, ransacReprojThreshold=12
    )
    if transform is None:
        return None
    matched = np.array(indices)[inliers.ravel().astype(bool)]
    if (
        len(matched) < 5
        or not any(i <= 1 for i in matched)
        or not any(i >= 7 for i in matched)
    ):
        return None
    scale = np.linalg.norm(transform[:, 0])
    if not 0.9 < scale < 1.1 or transform[0, 0] < 0.88:
        return None
    seed = np.vstack((transform, [0, 0, 1])) @ anchor
    if not close_geometry(seed):
        return None
    refined, report = refine_court.refine(seed, rgb)
    if not report["accepted"] or not close_geometry(refined):
        return None
    support = project(refined, FLOOR)
    residual = [np.linalg.norm(support[i] - points[i][:2]) for i in matched]
    return refined if np.median(residual) < 10 and max(residual) < 24 else None


class Pan:
    """Maintain a recent independent fit within one shot. Never chain predictions."""

    def __init__(self):
        self.anchor = None
        self.age = 0

    def step(self, rgb):
        from .camera import calibrate

        self.age += 1
        h, method = calibrate(rgb, fallback=close_fit)
        if h is not None:
            self.anchor = h
            self.age = 0
        elif self.anchor is not None and self.age <= 20:
            h = reacquire(rgb, landmarks(rgb), self.anchor)
            if h is not None:
                return h, "reacquired"
        return h, method
