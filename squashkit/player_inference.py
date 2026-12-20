"""ONNX inference and clothing features for the two RallyIQ Player detectors."""

import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def resize(image, size):
    return np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BILINEAR))


def describe_clothing(image, background, x, y, pixels_per_metre):
    """Replay appearance profile from foreground shirt, shorts, and shoe pixels."""
    features = []
    xx, yy = int(x / 2), int(y / 2)
    scale = pixels_per_metre / 2
    for low, high, half_width in (
        (0.90, 1.36, 0.19),
        (0.47, 0.86, 0.17),
        (0.0, 0.22, 0.22),
    ):
        left = max(0, round(xx - scale * half_width))
        right = min(image.shape[1], round(xx + scale * half_width) + 1)
        top = max(0, round(yy - high * scale))
        bottom = min(image.shape[0], round(yy - low * scale) + 1)
        if top >= bottom or left >= right:
            features.extend([0.0] * 6)
            continue
        crop = image[top:bottom, left:right].reshape(-1, 3).astype(float)
        earlier = background[top:bottom, left:right].reshape(-1, 3).astype(float)
        change = np.abs(crop - earlier).max(axis=1)
        foreground = crop[change > max(14.0, np.quantile(change, 0.38))]
        if len(foreground) < 5:
            foreground = crop
        luminance = foreground.mean(axis=1) / 255.0
        red_green = (foreground[:, 0] - foreground[:, 1]) / 255.0
        features.extend(np.quantile(luminance, [0.15, 0.40, 0.65, 0.86]))
        features.extend(np.quantile(red_green, [0.4, 0.8]))
    return np.asarray(features)


def prepare_anchor(frame):
    """Return a 512 × 288 image and the exact inverse of its display transformation."""
    image = Image.fromarray(frame)
    rotated = image.height > image.width
    if rotated:
        image = image.transpose(Image.Transpose.ROTATE_270)
    scale = min(512 / image.width, 288 / image.height)
    pad_x = (512 - image.width * scale) / 2
    pad_y = (288 - image.height * scale) / 2
    canvas = Image.new("RGB", (512, 288), (114, 114, 114))
    resized = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.BILINEAR,
    )
    canvas.paste(resized, (round(pad_x), round(pad_y)))

    def to_display(point):
        x, y = (point[0] - pad_x) / scale, (point[1] - pad_y) / scale
        return (y, frame.shape[0] - x) if rotated else (x, y)

    return np.asarray(canvas), to_display


def refine(heatmap, r, c):
    """Log-parabolic sub-cell fit for the stride-four body/foot heatmaps."""

    def offset(a, b, d):
        left, center, right = np.log(np.maximum([float(a), float(b), float(d)], 1e-6))
        curvature = left - 2 * center + right
        if curvature >= -1e-9:
            return 0.0
        return float(np.clip(0.5 * (left - right) / curvature, -1.0, 1.0))

    h, w = heatmap.shape
    dx = offset(*heatmap[r, c - 1 : c + 2]) if 0 < c < w - 1 else 0.0
    dy = offset(*heatmap[r - 1 : r + 2, c]) if 0 < r < h - 1 else 0.0
    return np.array([(c + dx + 0.5) * 4, (r + dy + 0.5) * 4])


def decode_anchor(outputs, to_display, inverse, size):
    body, feet, offsets, boxes = (x[0] for x in outputs)
    heat = body[0].copy()
    shape = np.array([512.0, 288.0])
    result = []
    centers = []
    for _ in range(6):
        row, col = np.unravel_index(heat.argmax(), heat.shape)
        confidence = float(heat[row, col])
        if confidence < 0.15:
            break
        torso = refine(body[0], row, col)
        foot = torso + offsets[:, row, col] * shape
        box = boxes[:, row, col] * shape
        fc, fr = np.clip(
            np.rint(foot / 4 - 0.5), 0, [heat.shape[1] - 1, heat.shape[0] - 1]
        ).astype(int)
        rx, ry = np.maximum(3, np.rint(box * [0.22, 0.18] / 4).astype(int))
        r0, c0 = max(0, fr - ry), max(0, fc - rx)
        nearby = feet[0, r0 : fr + ry + 1, c0 : fc + rx + 1]
        peak = float(nearby.max())
        if peak >= 0.25:
            wr, wc = np.unravel_index(nearby.argmax(), nearby.shape)
            shoes = refine(feet[0], r0 + wr, c0 + wc)
            weight = min(1.0, (peak - 0.25) / 0.30)
            foot = weight * shoes + (1 - weight) * foot
        pixel = to_display(foot)
        body_pixel = to_display(torso)
        q = inverse @ [*pixel, 1.0]
        floor = q[:2] / q[2]
        on_court = -0.35 <= floor[0] <= 6.75 and -0.35 <= floor[1] <= 9.95
        radius = 2 if on_court else 3
        heat[
            max(0, row - radius) : row + radius + 1,
            max(0, col - radius) : col + radius + 1,
        ] = 0.0
        if not on_court:
            continue
        if any(
            math.dist(body_pixel, b) < 0.025 * max(size) or math.dist(floor, p) < 0.22
            for b, p in centers
        ):
            continue
        result.append([*pixel, confidence, peak if peak >= 0.25 else 0.0])
        centers.append((body_pixel, floor))
        if len(result) == 2:
            break
    return result


def decode_background(heatmap, inverse, size):
    """Decode the two strongest distinct, on-court footpoints, including marginal peaks."""
    width, height = size
    rows, cols = heatmap.shape
    y, x = np.indices((rows, cols))
    pixels = np.stack(
        [
            (x.ravel() + 0.5) * width / cols,
            (y.ravel() + 0.5) * height / rows,
            np.ones(x.size),
        ]
    )
    floor = inverse @ pixels
    mx, my = (floor[:2] / floor[2]).reshape(2, rows, cols)
    heatmap = np.where((mx >= 0) & (mx <= 6.4) & (my >= 0) & (my <= 9.75), heatmap, 0.0)
    points = []
    for _ in range(2):
        r, c = np.unravel_index(heatmap.argmax(), heatmap.shape)
        confidence = float(heatmap[r, c])
        if confidence < 0.20:
            break
        r0, c0 = max(0, r - 1), max(0, c - 1)
        weights = heatmap[r0 : r + 2, c0 : c + 2] ** 3
        yy, xx = np.indices(weights.shape)
        u = c0 + (xx * weights).sum() / weights.sum()
        v = r0 + (yy * weights).sum() / weights.sum()
        points.append([(u + 0.5) * width / cols, (v + 0.5) * height / rows, confidence])
        heatmap[max(0, r - 2) : r + 3, max(0, c - 2) : c + 3] = 0.0
    return points


class PlayerDetectors:
    """Pair an RGB torso-to-floor detector with a background-aware footpoint detector."""

    def __init__(self, models=None):
        here = Path(__file__).resolve().parent
        if models is None:
            models = here if (here / "player.onnx").is_file() else here / "models"
        models = Path(models)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.anchor = ort.InferenceSession(
            str(models / "player-anchor.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.feet = ort.InferenceSession(
            str(models / "player.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    @staticmethod
    def tensor(image):
        return (
            np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)
            / 255.0
        )

    def predict(self, frame, background, matrix):
        """Detect both Players in an RGB uint8 frame using a prior RGB background image."""
        height, width = frame.shape[:2]
        inverse = np.linalg.inv(matrix)
        small = resize(frame, (320, 192))
        bg = resize(background, (320, 192))
        delta = np.clip((small.astype(np.float32) - bg) * 2 + 128, 0, 255).astype(
            np.uint8
        )
        six = self.tensor(np.concatenate([small, delta], -1))
        heatmap = self.feet.run(None, {self.feet.get_inputs()[0].name: six})[0][0, 0]
        canvas, to_display = prepare_anchor(frame)
        outputs = self.anchor.run(
            ["body_hm", "foot_hm", "body_to_foot", "box_wh"],
            {"image": self.tensor(canvas)},
        )
        return dict(
            anchor=decode_anchor(outputs, to_display, inverse, (width, height)),
            feet=decode_background(heatmap, inverse, (width, height)),
        )

    def predict_files(self, files, background, matrix):
        detections = {}
        small = resize(background, (320, 192))
        for path in files:
            with Image.open(path) as image:
                frame = np.asarray(image.convert("RGB"))
            detections[path.name] = self.predict(frame, small, matrix)
        return detections
