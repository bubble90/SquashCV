"""Recover Court Lock from an RGB view in display orientation."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

import court_net
import fit_court
import refine_court

HERE = Path(__file__).resolve().parent


def session(name):
    return ort.InferenceSession(
        str(HERE / (name + ".onnx")), providers=["CPUExecutionProvider"]
    )


def forward(model, value):
    return model.run(
        None,
        {model.get_inputs()[0].name: np.ascontiguousarray(value, dtype=np.float32)},
    )[0]


def court_lock(image):
    h, w = image.shape[:2]
    scale, px, py = court_net.letterbox_geometry(w, h)
    canvas = Image.new("RGB", (480, 480), (114, 114, 114))
    canvas.paste(
        Image.fromarray(image).resize(
            (round(w * scale), round(h * scale)), Image.Resampling.BILINEAR
        ),
        (round(px), round(py)),
    )
    maps = forward(session("court"), np.array(canvas).transpose(2, 0, 1)[None] / 255)[0]
    marks = {
        key: ((x - px) / scale, (y - py) / scale)
        for key, (x, y, conf) in zip(fit_court.ORDER, court_net.decode_heatmaps(maps))
        if conf >= 0.5
    }
    if len(marks) < 4:
        return None
    matrix, inliers, _ = fit_court.fit(marks)
    if matrix is None or len(inliers) < 4:
        return None
    return refine_court.refine(matrix, image)[0]
