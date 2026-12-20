"""Motion proposals and the tree ranker for ball candidates. Inputs have a 1920 px long side."""

import cv2 as cv
import numpy as np

VERSION = 1


def gray(image):
    if image is None:
        raise ValueError("Missing frame")
    if image.ndim == 3:
        image = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    scale = 1920 / max(image.shape)
    if scale != 1:
        image = cv.resize(image, None, fx=scale, fy=scale)
    return image


def proposals(window):
    a, b, c, d, e = window
    # The centre must change in the same direction relative to both flanks.
    light = cv.subtract(c, cv.max(a, e))
    dark = cv.subtract(cv.min(a, e), c)
    magnitude = cv.max(light, dark)
    mask = cv.threshold(
        cv.GaussianBlur(magnitude, (3, 3), 0), 15, 255, cv.THRESH_BINARY
    )[1]
    near = cv.max(cv.subtract(c, cv.max(b, d)), cv.subtract(cv.min(b, d), c))
    motion = cv.absdiff(a, e)
    points = []
    features = []
    for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv.boundingRect(contour)
        if min(w, h) < 2 or max(w, h) > 48 or w * h > 680:
            continue
        if min(x, y, c.shape[0] - y - h, c.shape[1] - x - w) < 22:
            continue
        core = np.s_[y : y + h, x : x + w]
        patch = magnitude[core]
        peak = float(patch.max())
        if peak < 22:
            continue
        pos = light[core].sum() > dark[core].sum()
        lobe = light if pos else dark
        energy = lobe[core]
        weight = energy.astype(np.float32)
        m = cv.moments(weight)
        if not m["m00"]:
            continue
        u, v = m["m10"] / m["m00"], m["m01"] / m["m00"]
        points.append([x + u, y + v])
        box = np.s_[y - 10 : y + h + 10, x - 10 : x + w + 10]
        outer = np.s_[y - 22 : y + h + 22, x - 22 : x + w + 22]
        area = np.count_nonzero(energy > 15)
        # Sign-normalized isolation, texture, shape and temporal persistence.
        contrast = float(c[core].mean() - c[box].mean()) * (1 if pos else -1)
        features.append(
            [
                min(w, h),
                max(w, h),
                w * h,
                max(w, h) / min(w, h),
                area,
                area / (w * h),
                peak,
                energy.mean(),
                energy.mean() / peak,
                energy.std() / peak,
                contrast,
                contrast / peak,
                c[box].std(),
                a[box].std(),
                e[box].std(),
                near[core].max() / peak,
                near[core].mean() / peak,
                motion[core].mean(),
                motion[box].mean(),
                motion[outer].mean(),
                np.count_nonzero(magnitude[box] > 15) - area,
                np.count_nonzero(magnitude[outer] > 15) - area,
                np.count_nonzero(magnitude[box] > peak * 0.5) / max(1, area),
                magnitude[box].sum() / m["m00"],
                abs(m["mu11"]) / max(1, max(0, m["mu20"] * m["mu02"]) ** 0.5),
                abs((u + 0.5) / w - 0.5) + abs((v + 0.5) / h - 0.5),
                float(pos),
                float(c[core].mean()),
            ]
        )
    return np.array(points, dtype=float).reshape(-1, 2), np.asarray(
        features, np.float32
    )


class Detector:
    """Compact numeric decision trees. Scores are rankings, not calibrated probabilities."""

    def __init__(self, path, *, version=VERSION):
        with np.load(path, allow_pickle=False) as data:
            if data["version"] != version:
                raise ValueError("Incompatible ball features")
            self.nodes = data["nodes"]
            self.roots = data["roots"]
            self.threshold = float(data["threshold"])

    def scores(self, features):
        if not len(features):
            return np.empty(0)
        index = np.broadcast_to(self.roots, (len(features), len(self.roots)))
        rows = np.arange(len(features))[:, None]
        while True:
            nodes = self.nodes[index]
            left, right, feature, threshold, value = nodes.transpose(2, 0, 1)
            if (left < 0).all():
                return value.mean(axis=1)
            child = np.where(
                features[rows, feature.astype(int)] <= threshold, left, right
            )
            index = np.where(left < 0, index, child).astype(int)
