"""
Track the ball of one video in its own process.
Processes share no memory, so results come back through a queue. The queue has a maximum size, so
a fast worker waits for the main process instead of filling the memory.
"""

import multiprocessing
import signal
import traceback
from collections.abc import Callable, Iterator
from multiprocessing import Process
from multiprocessing.queues import Queue
from pathlib import Path

import cv2
import numpy as np

from ball_tracking import detector
from ball_tracking.detections import Detection
from ball_tracking.timed_frames import read_frames

# About two seconds of video
MAX_QUEUED_RESULTS = 60

# Width of the small frames for the display, in pixels
DISPLAY_FRAME_WIDTH = 640


def start_worker(
    video_path: Path,
    with_images: bool,
    load_model: Callable[[], detector.BallModel] = detector.load_model,
) -> tuple[Process, Queue]:
    """
    Start tracking one video in a new process.

    Arguments:
    video_path: (Path) video file
    with_images: (bool) also send a small copy of every frame, for the display
    load_model: (Callable) loads the ball model. Tests replace it with a fake one.

    Return:
    (tuple[Process, Queue]) the process and its results, for read_results
    """

    results = multiprocessing.Queue(maxsize=MAX_QUEUED_RESULTS)
    # A daemon process is stopped if the main process ends without calling stop_worker
    process = Process(
        target=track_video,
        args=(video_path, with_images, load_model, results),
        daemon=True,
    )
    process.start()
    # Only the worker may hold the sending end. Then its death ends the pipe, and read_results
    # gets an error at once instead of waiting forever. Queue has no public way to do this.
    results._writer.close()  # ty: ignore[missing-attribute]
    return process, results


def track_video(
    video_path: Path,
    with_images: bool,
    load_model: Callable[[], detector.BallModel],
    results: Queue,
) -> None:
    """
    Track the ball through one video. This is what the worker process runs.

    Arguments:
    video_path, with_images, load_model: see start_worker
    results: (Queue) gets a (time, detections, image) tuple per frame, then None at the end of the
        video. If something fails it gets the error as text instead.
    """

    # Ctrl+C reaches every process. The main process handles it and stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        for frame, detections in detector.find_ball(
            read_frames(video_path), load_model()
        ):
            image = small_image(frame.image) if with_images else None
            results.put((frame.time_seconds, detections, image))
        results.put(None)
    # Whatever went wrong, the main process has to hear about it
    except Exception:  # noqa: BLE001
        results.put(traceback.format_exc())


def small_image(image: np.ndarray) -> np.ndarray:
    """
    Shrink a frame for the display.

    Arguments:
    image: (np.ndarray) RGB frame

    Return:
    (np.ndarray) BGR image, the order OpenCV draws in, DISPLAY_FRAME_WIDTH pixels wide
    """

    height = round(image.shape[0] * DISPLAY_FRAME_WIDTH / image.shape[1])
    small = cv2.resize(
        image, (DISPLAY_FRAME_WIDTH, height), interpolation=cv2.INTER_AREA
    )
    return cv2.cvtColor(small, cv2.COLOR_RGB2BGR)


def read_results(
    process: Process, results: Queue
) -> Iterator[tuple[float, tuple[Detection, ...], np.ndarray | None]]:
    """
    Read a worker's results in the main process, waiting for each one.
    Raises RuntimeError if the worker failed or stopped without finishing.

    Arguments:
    process: (Process) the worker
    results: (Queue) its results

    Return:
    (Iterator[tuple]) time in seconds, tuple of Detection, and small image or None
    """

    while True:
        try:
            result = results.get()
        except EOFError, OSError:  # OSError if it stopped in the middle of a result
            process.join()
            raise RuntimeError(
                f"A tracking process stopped unexpectedly (exit code {process.exitcode})"
            ) from None
        if result is None:
            return
        if isinstance(result, str):
            # The text is the worker's error, not a value of the wrong type
            raise RuntimeError(f"A tracking process failed:\n{result}")  # noqa: TRY004
        yield result


def stop_worker(process: Process) -> None:
    """
    Stop a worker, whether or not it has finished.

    Arguments:
    process: (Process) the worker
    """

    process.terminate()
    process.join()
