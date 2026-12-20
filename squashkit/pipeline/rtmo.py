"""Player keypoints from RTMO-t, the Apache-2.0 one-stage pose model from MMPose."""

import cv2 as cv
import numpy as np
import onnxruntime as ort

from .extract import ROOT

# https://huggingface.co/Xenova/RTMO-t, onnx/model.onnx
MODEL = ROOT / "rtmo-t.onnx"
SHA256 = "cb54dd042bf997df86d938721c94238940f2bff98ba8d2ccc834430de5c65c13"


class Pose:
    """COCO keypoints per person in 1920 × 1080 pixels, most confident person first."""

    def __init__(self, model=MODEL):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.model = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        self.size = self.model.get_inputs()[0].shape[2]

    def __call__(self, image):
        # A square, centred crop plus padding keeps proportions unchanged.
        crop = cv.copyMakeBorder(
            image[:, 240:1680],
            180,
            180,
            0,
            0,
            cv.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        # Unscaled RGB, as in the model's preprocessor configuration.
        tensor = cv.dnn.blobFromImage(crop, 1.0, (self.size, self.size), swapRB=True)
        dets, points = self.model.run(None, {"input": tensor})
        scores = dets[0, :, 4]
        # The export can return one person twice.
        boxes = dets[0, :, :4].copy()
        boxes[:, 2:] -= boxes[:, :2]
        keep = cv.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.3, 0.45)
        poses = []
        for j in sorted(np.asarray(keep, int).ravel(), key=lambda j: -scores[j]):
            pose = points[0, j].astype(float)
            pose[:, :2] = pose[:, :2] * 1440 / self.size + [240, -180]
            poses.append(pose.tolist())
        return poses
