"""Combine frozen SquashKit heatmaps and local movement, for either contrast direction."""

import math
import sys
from collections import namedtuple

import cv2 as cv
import numpy as np

from .ball import Detector, gray, proposals
from .extract import HERE, ROOT
from .sessions import session

sys.path.insert(0, str(ROOT))
import ball_net
from decoding import peaks

VERSION = 2
MODEL = HERE / "fusion-ball.npz"
Candidate = namedtuple("Candidate", "pixel score moving")
Evidence = namedtuple("Evidence", "fast early now late")


class Heatmaps:
    def __init__(self):
        self.motion = session(ROOT / "ball-v2.onnx")
        self.fast = session(ROOT / "ball-v01.onnx")

    def canvas(self, image):
        # Each frame is in five consecutive windows. Convert it once.
        recent = self.__dict__.setdefault("recent", [])
        for kept, canvas in recent:
            if kept is image:
                return canvas
        canvas = ball_net.to_canvas(cv.cvtColor(image, cv.COLOR_BGR2RGB))
        recent.append((image, canvas))
        del recent[:-5]
        return canvas

    def __call__(self, frames):
        h, w = frames[2].shape[:2]
        # All candidate coordinates use a 1920-pixel long side, including 720p phone inputs.
        scale = 1920 / max(w, h)
        w, h = round(w * scale), round(h * scale)
        canvas = np.concatenate([self.canvas(im) for im in frames])
        result = []
        for src in (canvas, 255 - canvas):
            tensor = src[None].astype(np.float32) / 255

            def run(net, x):
                return net.run(None, {net.get_inputs()[0].name: x})[0][0]

            motion = run(self.motion, tensor)
            fast = run(self.fast, tensor[:, 3:12])[0]
            result.append(Evidence(*(peaks(m, w, h) for m in [fast, *motion])))
        return result


def _distances(points, peaks):
    return np.hypot(*(points[:, None, :] - peaks[None, :, :2]).transpose(2, 0, 1))


def _nearby(points, peaks, radius=8.0):
    """`ball_decision.nearby` for every point at once."""
    if not len(peaks):
        return np.zeros(len(points))
    peaks = np.asarray(peaks, float)
    return np.where(_distances(points, peaks) <= radius, peaks[:, 2], 0.0).max(axis=1)


def _continuity(points, earlier, later):
    """`ball_decision.continuity` for every point at once."""
    if not len(earlier) or not len(later):
        return np.zeros(len(points))
    a, b = np.asarray(earlier, float), np.asarray(later, float)
    speed = np.maximum(
        _distances(points, a)[:, :, None], _distances(points, b)[:, None, :]
    )
    middle = a[:, None, :2] + b[None, :, :2] - 2 * points[:, None, None, :]
    residual = np.hypot(middle[..., 0], middle[..., 1]) / (4.0 + 0.22 * speed)
    value = np.sqrt(a[:, None, 2] * b[None, :, 2]) / (1.0 + residual**2)
    return np.where(speed > 190, 0.0, value).max(axis=(1, 2))


def candidates(frames, maps):
    xy, raw = proposals([gray(f) for f in frames])
    points = xy.tolist()
    # Include neural centres even when the ball merges into a player or wall.
    for e in maps:
        for x, y, s in e.fast + e.now:
            if s >= 0.04 and not any(math.dist([x, y], p) < 5 for p in points):
                points.append([x, y])
    if not points:
        return np.empty((0, 2)), np.empty((0, 15), np.float32)
    xy = np.asarray(points, float)
    # Per polarity: fast peak, centre peak and support from the neighbouring frames.
    vals = np.stack(
        [
            np.stack(
                [
                    _nearby(xy, e.fast),
                    _nearby(xy, e.now),
                    _continuity(xy, e.early, e.late),
                ],
                axis=1,
            )
            for e in maps
        ]
    )
    # Use the polarity with the strongest evidence, without any court or colour metadata.
    first = (vals[0].sum(axis=1) >= vals[1].sum(axis=1))[:, None]
    best, other = np.where(first, vals[0], vals[1]), np.where(first, vals[1], vals[0])
    # Retain peak, contrast, activity and isolation. Avoid learning absolute
    # intensity or apparent ball size from a small collection of courts.
    patch = np.zeros((len(xy), 7))
    if len(raw):
        patch[: len(raw)] = raw[:, [6, 10, 17, 18, 19, 20, 21]]
    features = np.column_stack([best, other, best.max(axis=1), best.sum(axis=1), patch])
    return xy, features.astype(np.float32)


def moving(window, point):
    """A bright/dark centre should change relative to both ends of the window."""
    x, y = map(round, point)
    patch = np.s_[max(0, y - 7) : y + 8, max(0, x - 7) : x + 8]
    a, c, e = [gray(window[i])[patch] for i in (0, 2, 4)]
    if not c.size:
        return False
    delta = cv.max(cv.subtract(c, cv.max(a, e)), cv.subtract(cv.min(a, e), c))
    # Reuse the motion proposal contrast floor and minimum 2x2 footprint.
    return np.count_nonzero(delta > 15) >= 4


class Fusion:
    def __init__(self, model=MODEL):
        self.net = Heatmaps()
        self.ranker = Detector(model, version=VERSION)

    def ranked(self, frames):
        """Highest ranker scores first, including candidates rejected by motion."""
        points, features = candidates(frames, self.net(frames))
        scores = self.ranker.scores(features)
        # Share the three gray conversions across the motion checks.
        window = [gray(frames[i]) if i % 2 == 0 else None for i in range(5)]
        return [
            Candidate(
                points[j].tolist(), float(scores[j]), bool(moving(window, points[j]))
            )
            for j in np.argsort(-scores, kind="stable")[:8]
        ]
