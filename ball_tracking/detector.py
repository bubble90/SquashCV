"""
Find the ball in every frame of a video with SquashKit's ball-v2 model.
The model sees five consecutive frames and gives a heatmap for each of the middle three.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import batched

import numpy as np
from PIL import Image

from ball_tracking.detections import Detection
from ball_tracking.frames import SQUASHKIT
from ball_tracking.timed_frames import TRACKING_LONG_SIDE, TimedFrame

# isort: split
# SquashKit modules, which can only be imported after ball_tracking.frames
from ball_net import to_canvas
from decoding import peaks

# Weaker detections are ignored. Most of those below CONFIDENT_SCORE are not the ball, but the
# tracker can use them where the other camera is confident.
MIN_SCORE = 0.25

# Frames the model gives a heatmap for in one run
FRAMES_PER_RUN = 3

COREML_INPUTS = ("frame_m2", "frame_m1", "frame_0", "frame_p1", "frame_p2")

# Turns five canvases from to_canvas into three heatmaps
type BallModel = Callable[[Sequence[np.ndarray]], np.ndarray]


def load_model() -> BallModel:
    """
    Load the ball model, with Core ML if possible and ONNX Runtime otherwise.

    Return:
    (Callable) function that turns five canvases from to_canvas into three heatmaps
    """

    try:
        run_model = load_coreml_model()
    # coremltools raises plain Exceptions when it cannot load
    except Exception as error:  # noqa: BLE001
        print(f"Ball model: ONNX Runtime, because Core ML failed ({error})", flush=True)
        return load_onnx_model()
    print("Ball model: Core ML", flush=True)
    return run_model


def load_coreml_model() -> BallModel:
    """
    Load the Core ML version of the ball model.

    Return:
    (Callable) see load_model
    """

    from coremltools.models import MLModel

    model = MLModel(str(SQUASHKIT / "ball-v2.mlpackage"))

    def run_model(canvases: Sequence[np.ndarray]) -> np.ndarray:
        images = [Image.fromarray(canvas.transpose(1, 2, 0)) for canvas in canvases]
        heatmaps = model.predict(dict(zip(COREML_INPUTS, images)))["heatmaps"]
        return heatmaps[0].astype(np.float32)

    # MLModel does not raise if Core ML cannot load the model. The error comes with the first run.
    run_model([np.zeros((3, 544, 960), np.uint8)] * 5)
    return run_model


def load_onnx_model() -> BallModel:
    """
    Load the ONNX version of the ball model.

    Return:
    (Callable) see load_model
    """

    from pipeline.sessions import session

    model = session(SQUASHKIT / "ball-v2.onnx")

    def run_model(canvases: Sequence[np.ndarray]) -> np.ndarray:
        frames = np.concatenate(canvases)[None].astype(np.float32) / 255
        return model.run(["heatmaps"], {"frames": frames})[0][0].astype(np.float32)

    return run_model


def find_ball(
    frames: Iterable[TimedFrame], run_model: BallModel
) -> Iterator[tuple[TimedFrame, tuple[Detection, ...]]]:
    """
    Find the ball in every frame.

    Arguments:
    frames: (Iterable[TimedFrame]) consecutive frames of one video
    run_model: (Callable) a function from load_model

    Return:
    (Iterator[tuple]) each TimedFrame with its detections, a tuple[Detection, ...], strongest first
    """

    windows = model_windows(frames)
    # A thread decodes and resizes the next frames while the model runs on the current ones
    with ThreadPoolExecutor(max_workers=1) as executor:
        next_window = executor.submit(lambda: next(windows, None))
        while (window := next_window.result()) is not None:
            next_window = executor.submit(lambda: next(windows, None))
            window_frames, canvases = window
            for frame, heatmap in zip(window_frames, run_model(canvases)):
                yield frame, read_detections(heatmap, frame.image)


def model_windows(
    frames: Iterable[TimedFrame],
) -> Iterator[tuple[tuple[TimedFrame, ...], list[np.ndarray]]]:
    """
    Arrange frames into the five-frame inputs of the model.

    Arguments:
    frames: (Iterable[TimedFrame]) consecutive frames of one video

    Return:
    (Iterator[tuple]) up to three frames that get a heatmap, and the five canvases for the model
    """

    prepared = ((frame, to_canvas(frame.image)) for frame in frames)
    groups = batched(prepared, FRAMES_PER_RUN)
    group = next(groups, None)
    canvas_before = None
    while group is not None:
        next_group = next(groups, None)
        group_frames, canvases = zip(*group)
        # The first and last frame are repeated where the video has no frame to give
        if canvas_before is None:
            canvas_before = canvases[0]
        missing_count = FRAMES_PER_RUN - len(canvases)
        canvas_after = next_group[0][1] if next_group else canvases[-1]
        padding = [canvases[-1]] * missing_count
        yield group_frames, [canvas_before, *canvases, *padding, canvas_after]
        canvas_before = canvases[-1]
        group = next_group


def read_detections(heatmap: np.ndarray, image: np.ndarray) -> tuple[Detection, ...]:
    """
    Read the detections from a heatmap.

    Arguments:
    heatmap: (np.ndarray) the model's output for one frame
    image: (np.ndarray) that frame

    Return:
    (tuple[Detection, ...]) those of at least MIN_SCORE, strongest first, in pixels of a frame with
        TRACKING_LONG_SIDE
    """

    height, width = image.shape[:2]
    tracking_scale = TRACKING_LONG_SIDE / max(height, width)
    kept = []
    for x, y, score in peaks(heatmap, width * tracking_scale, height * tracking_scale):
        if score >= MIN_SCORE:
            kept.append(Detection((x, y), score))
    return tuple(kept)
