"""Tests for the worker process, with real processes and a fake model."""

import os
import subprocess
import threading
import time

import numpy as np
import pytest

from ball_tracking import worker
from ball_tracking.timed_frames import frame_times
from ball_tracking.worker import read_results, start_worker, stop_worker

# These run in the worker process, so they must be plain functions of this module


def load_fake_model():
    def run_model(canvases):
        heatmaps = np.zeros((3, 272, 480), np.float32)
        heatmaps[:, 136, 240] = 0.9
        return heatmaps

    return run_model


def load_failing_model():
    raise ValueError("the model file is damaged")


def load_crashing_model():
    os._exit(3)


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("videos") / "clip.mov"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=320x180:rate=60",
    ]
    command += ["-f", "lavfi", "-i", "sine", "-t", "4", str(path)]
    subprocess.run(command, check=True)
    return path


def test_two_workers_send_every_tracked_frame_in_order(video):
    workers = [
        start_worker(video, with_images, load_fake_model)
        for with_images in (False, True)
    ]
    try:
        without_images, with_images = (list(read_results(*each)) for each in workers)
    finally:
        for process, _ in workers:
            stop_worker(process)
    for results in (without_images, with_images):
        assert [time_seconds for time_seconds, _, _ in results] == frame_times(video)[
            ::2
        ]  # recorded at 60 fps
        for _, (detection,), _ in results:
            assert detection.pixel == pytest.approx((962, 541), abs=1)
    assert all(image is None for _, _, image in without_images)
    for _, _, image in with_images:
        assert image is not None
        assert image.shape == (360, 640, 3)


def test_small_images_are_in_opencv_colour_order():
    red = np.zeros((1080, 1920, 3), np.uint8)
    red[:, :, 0] = 255
    assert worker.small_image(red)[0, 0].tolist() == [0, 0, 255]


@pytest.mark.parametrize(
    "load_model, message",
    [
        (load_failing_model, "the model file is damaged"),
        (load_crashing_model, "exit code 3"),
    ],
)
def test_a_worker_that_fails_raises_its_error_in_the_main_process(
    video, load_model, message
):
    process, results = start_worker(video, False, load_model)
    try:
        with pytest.raises(RuntimeError, match=message):
            list(read_results(process, results))
    finally:
        stop_worker(process)


def wait_until_full(results):
    deadline = time.perf_counter() + 20
    while not results.full():
        assert time.perf_counter() < deadline, "the queue never filled up"
        time.sleep(0.02)


def test_a_worker_waits_when_its_results_are_not_read_and_can_be_stopped(video):
    process, results = start_worker(video, False, load_fake_model)
    wait_until_full(results)
    assert process.is_alive()
    began = time.perf_counter()
    stop_worker(process)
    assert time.perf_counter() - began < 1
    assert not process.is_alive()


def test_a_worker_killed_while_sending_an_image_does_not_hang_the_main_process(video):
    process, results = start_worker(video, True, load_fake_model)
    wait_until_full(results)
    process.kill()
    errors = []

    def read_everything():
        try:
            list(read_results(process, results))
        except RuntimeError as error:
            errors.append(str(error))

    # In a thread, so a hang fails this test instead of blocking all of them
    reader = threading.Thread(target=read_everything, daemon=True)
    reader.start()
    reader.join(timeout=10)
    assert errors == ["A tracking process stopped unexpectedly (exit code -9)"]
