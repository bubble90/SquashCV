"""Segment rear-camera shots, then fit and validate each one independently."""

import itertools
import sys
from functools import lru_cache

import cv2 as cv
import numpy as np
from PIL import Image

from .extract import ROOT

# The reference code beside this folder uses sibling imports.
sys.path.insert(0, str(ROOT))

import fit_court
import predict
import refine_court


def thumbnail(im):
    return cv.resize(im, (96, 54), interpolation=cv.INTER_AREA)


def change(a, b):
    diff = cv.absdiff(a, b).max(axis=2)
    return float((diff > 24).mean())


def boundaries(thumbs):
    """Half-open shots. Detect hard cuts and sustained changes from a slow transition."""
    cuts = [0]
    for i in range(1, len(thumbs)):
        if (
            change(thumbs[i - 1], thumbs[i]) > 0.16
            or i - cuts[-1] >= 10
            and change(thumbs[i - 10], thumbs[i]) > 0.32
        ):
            cuts.append(i)
    # Collapse a burst of adjacent changes to one excluded transition interval.
    merged = [0]
    for j, c in enumerate(cuts[1:], 1):
        if j > 1 and c - cuts[j - 1] < 5 and j + 1 < len(cuts) and cuts[j + 1] - c < 5:
            continue
        merged.append(c)
    return merged + [len(thumbs)]


def project(matrix, points):
    m = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if np.any(m[:, 2] * matrix[2, 2] <= 1e-8):
        return None
    return m[:, :2] / m[:, 2:]


def plausible(matrix, rear=3400):
    """Pixel bounds on a rear view. `rear` caps the projected back-wall width."""
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.cond(matrix) > 1e8:
        return False
    p = project(matrix, [(0, 0), (6.4, 0), (3.2, 5.465), (0, 9.75), (6.4, 9.75)])
    if p is None:
        return False
    (x, y), (u, v), (tx, ty), (l, b), (r, d) = p
    return bool(
        300 < u - x < 1550
        and u - x < r - l < rear
        and abs(y - v) < 120
        and 400 < tx < 1520
        and max(y, v) + 40 < ty < min(b, d) - 45
        and 320 < ty < 1040
        and l < tx < r
        and min(y, v) > 80
        and not skewed(matrix)
    )


def camera_pose(matrix, width, height):
    """Focal length (px), floor-axis cosine and centre (m, z down) of a centred pinhole.

    For a real camera with square pixels and a centred principal point, removing the
    focal length leaves two perpendicular floor axes of equal length. One focal length
    is fitted to both conditions; the cosine left between the axes measures how far
    the homography is from any such camera.
    """
    c = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1.0]]) @ matrix
    c = c / np.linalg.norm(c[:, :2])
    (a, b, _), (d, e, _), (g, k, _) = c
    rows = np.array([a * b + d * e, a * a + d * d - b * b - e * e])
    rhs = -np.array([g * k, g * g - k * k])
    inverse_square = rows @ rhs / (rows @ rows)
    if not inverse_square > 0:
        return None
    focal = inverse_square**-0.5
    m = np.diag([1 / focal, 1 / focal, 1]) @ c
    n1, n2 = np.linalg.norm(m[:, 0]), np.linalg.norm(m[:, 1])
    cosine = m[:, 0] @ m[:, 1] / (n1 * n2)
    r1, r2, t = m[:, 0] / n1, m[:, 1] / n2, m[:, 2] * 2 / (n1 + n2)
    if (r1 * 3.2 + r2 * 5.465 + t)[2] < 0:
        r1, r2, t = -r1, -r2, -t
    rotation = np.column_stack((r1, r2, np.cross(r1, r2)))
    return focal, float(cosine), -rotation.T @ t


MAX_SKEW = 0.6


def skewed(matrix):
    """No real camera sees the floor like this: its two axes are far from square.

    Correct fits stay under 0.3, or 0.46 through a long broadcast lens where the
    estimate is least stable. When no focal length exists there is no evidence.
    """
    pose = camera_pose(matrix, 1920, 1080)
    return pose is not None and abs(pose[1]) > MAX_SKEW


@lru_cache(maxsize=1)
def court_model():
    return predict.session("court")


def landmarks(rgb):
    canvas = Image.new("RGB", (480, 480), (114, 114, 114))
    canvas.paste(
        Image.fromarray(rgb).resize((480, 270), Image.Resampling.BILINEAR), (0, 105)
    )
    maps = predict.forward(
        court_model(), np.array(canvas).transpose(2, 0, 1)[None] / 255
    )[0]
    return [
        (float(x * 4), float((y - 105) * 4), float(s))
        for x, y, s in predict.court_net.decode_heatmaps(maps)
    ]


def fit_marks(marks):
    # Degenerate heatmap peaks during transitions may map points to infinity.
    with np.errstate(divide="ignore", invalid="ignore"):
        try:
            return fit_court.fit(marks)
        except np.linalg.LinAlgError:
            return None


def calibrate(rgb, *, fallback=None):
    points = landmarks(rgb)
    marks = {key: (x, y) for key, (x, y, s) in zip(fit_court.ORDER, points) if s >= 0.5}
    if len(marks) >= 4:
        fit = fit_marks(marks)
        if fit and plausible(fit[0]) and fit[2] < 24:
            matrix = refine_court.refine(fit[0], rgb)[0]
            if plausible(matrix):
                return matrix, "court"
    # Glass and TV graphics can hide the rear boxes. Fit the front and short
    # lines, require a consistent fifth point and independent stripe evidence.
    for keys in ([0, 1, 3, 4, 5], [0, 1, 4, 5, 6], [0, 1, 2, 3, 4]):
        if min(points[i][2] for i in keys) < 0.075:
            continue
        marks = {fit_court.ORDER[i]: points[i][:2] for i in keys}
        # A reflection can stretch one side of a centred glass court.
        # Try a narrower symmetric seed as well, still requiring both axes
        # of painted lines to agree with the refinement.
        tx = points[4][0]
        radius = min(tx - points[0][0], points[1][0] - tx)
        for symmetric in (False, True):
            if symmetric:
                marks["front_left"] = (tx - radius, points[0][1])
                marks["front_right"] = (tx + radius, points[1][1])
            fit = fit_marks(marks)
            if not fit or len(fit[1]) != 5 or fit[2] > 12 or not plausible(fit[0]):
                continue
            matrix, report = refine_court.refine(fit[0], rgb)
            if report["accepted"] and plausible(matrix):
                return matrix, "lines"
    # If the network mistakes a service corner for the T, recover opposite
    # corners by running the same model in both display orientations.
    flipped = landmarks(rgb[:, ::-1])
    mirror = {0: 1, 1: 0, 3: 5, 5: 3}
    for a, b in ((0, 5), (1, 3)):
        if min(p[j][2] for p in (points, flipped) for j in (a, b)) < 0.15:
            continue
        candidates = {}
        for j in (a, b):
            candidates[fit_court.ORDER[j]] = points[j][:2]
            x, y, _ = flipped[j]
            candidates[fit_court.ORDER[mirror[j]]] = (1919 - x, y)
        fit = fit_marks(candidates)
        if fit and plausible(fit[0]):
            matrix, report = refine_court.refine(fit[0], rgb)
            if report["accepted"] and plausible(matrix):
                return matrix, "mirrored-lines"
    if fallback is not None:
        found = fallback(rgb, points, flipped)
        if found is not None:
            return found
    return None, "unlocked"


def shots(files, *, ball_only=False, adaptive=False):
    if adaptive:
        from .adaptive import moving_view, static_fit

    thumbs = [thumbnail(cv.imread(str(p), cv.IMREAD_REDUCED_COLOR_8)) for p in files]
    cuts = boundaries(thumbs)
    pending = None
    for start, end in itertools.pairwise(cuts):
        if ball_only:
            yield start, end, None, "ball-only"
            continue
        matrix, method = None, "transition"
        if end - start >= 5 and adaptive and moving_view(files[start:end]):
            if pending is not None:
                yield pending, start, None, "unlocked"
                pending = None
            yield start, end, None, "moving"
            continue
        if end - start >= 5:
            indices = np.linspace(start, end - 1, min(9, end - start), dtype=int)
            images = np.stack([cv.imread(str(files[i])) for i in indices])
            median = np.partition(images, len(images) // 2, axis=0)[len(images) // 2]
            matrix, method = calibrate(
                cv.cvtColor(median, cv.COLOR_BGR2RGB),
                fallback=static_fit if adaptive else None,
            )
        if matrix is None:
            if pending is None:
                pending = start
            continue
        if pending is not None:
            yield pending, start, None, "unlocked"
            pending = None
        yield start, end, matrix, method
    if pending is not None:
        yield pending, len(files), None, "unlocked"
