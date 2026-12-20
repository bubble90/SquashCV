"""ONNX Runtime inference for a five-frame ball window plus a background image."""

from pathlib import Path
import json

import numpy as np
import onnxruntime as ort
from PIL import Image

import ball_net
from decoding import crop, peaks
from ball_patch import appearance
from ball_decision import decide


def _forward(model, tensor):
    data = np.asarray(tensor, dtype=np.float32, order="C") / 255.0
    image = model.get_inputs()[0]
    if image.shape[0] == 1 and len(data) > 1:
        return np.concatenate(
            [model.run(None, {image.name: row[None]})[0] for row in data]
        )
    return model.run(None, {image.name: data})[0]


def _motion_peaks(heat, width, height):
    scores = heat.copy()
    found = []
    for _ in range(4):
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        if scores[row, col] < 0.04:
            break
        r0, c0 = max(row - 1, 0), max(col - 1, 0)
        u, v, confidence = ball_net.decode_heatmap(heat[r0 : row + 2, c0 : col + 2])
        x, y = ball_net.to_display_xy((u + c0 * 2, v + r0 * 2), width, height)
        found.append([float(x), float(y), float(confidence)])
        scores[max(0, row - 4) : row + 5, max(0, col - 4) : col + 5] = 0.0
    return found


class BallReplay:
    """Run on consecutive RGB uint8 frames, in the source video's display orientation."""

    def __init__(self, directory=None):
        directory = Path(directory) if directory else Path(__file__).resolve().parent

        def load(name):
            return ort.InferenceSession(
                str(directory / (name + ".onnx")), providers=["CPUExecutionProvider"]
            )

        self.base = load("ball-v01")
        self.slow = load("ball-proposals")
        self.verify = load("ball-verifier")
        self.motion = load("ball-v2")
        self.decision = json.loads((directory / "decision.json").read_text())

    def predict(self, frames, background, previous=None):
        """Return [x, y, score] for the centre frame. Emit a position when score >= 0.5.

        For a continuous recording, pass the preceding result as previous. Reset
        on cuts or gaps. A single five-frame window can be evaluated independently.
        """
        if len(frames) != 5 or any(f.shape != frames[0].shape for f in frames):
            raise ValueError("Supply five equally sized RGB frames")
        h, w = frames[2].shape[:2]
        scale = 1920 / max(w, h)
        size = (round(w * scale), round(h * scale))
        if background.shape[1::-1] != size:
            background = np.asarray(
                Image.fromarray(background).resize(size, Image.Resampling.BILINEAR)
            )
        canvas = np.concatenate([ball_net.to_canvas(f) for f in frames], axis=0)
        triples = np.stack([canvas[3 * i : 3 * i + 9] for i in range(3)])
        primary = _forward(self.base, triples)[:, 0]
        proposals = _forward(self.slow, triples)[:, 0]
        motion = [
            _motion_peaks(m, w, h) for m in _forward(self.motion, canvas[None])[0]
        ]
        patches = []
        targets = []
        context = []
        for j in range(3):
            points = peaks(proposals[j], w, h)
            u, v, score = ball_net.decode_heatmap(primary[j])
            x, y = ball_net.to_display_xy((u, v), w, h)
            fast = [float(x), float(y), float(score)]
            context.append([points, fast])
            to_check = [*points, *motion[1], fast] if j == 1 else points
            for point in to_check:
                patches.append(crop(frames[j : j + 3], background, *point[:2]))
                targets.append(point)
        patches = np.stack(patches)
        prob = _forward(self.verify, patches).reshape(-1)
        for p, q, stats in zip(targets, prob, appearance(patches)):
            p.extend([float(q), *stats])
        return decide(
            dict(context=context, peaks=motion, scale=scale), self.decision, previous
        )
