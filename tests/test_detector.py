"""Tests for the ball detector: windows of frames, the score limit and the model backends."""

import sys

import numpy as np
import pytest

from ball_tracking import detector
from ball_tracking.detections import Detection
from ball_tracking.detector import (
    MIN_SCORE,
    find_ball,
    load_coreml_model,
    load_onnx_model,
)
from ball_tracking.timed_frames import TimedFrame


def numbered_frames(count):
    """Frames whose brightness is their number."""
    return [
        TimedFrame(i / 60, np.full((90, 160, 3), i, np.uint8)) for i in range(count)
    ]


def heatmap_with_peak(row, column, score):
    heatmap = np.zeros((272, 480), np.float32)
    heatmap[row, column] = score
    return heatmap


def windows_seen(frame_count):
    """The frame numbers in every window the model is given, and the times that come back."""
    seen = []

    def run_model(canvases):
        seen.append([int(canvas[0, 272, 480]) for canvas in canvases])
        return np.zeros((3, 272, 480), np.float32)

    results = list(find_ball(numbered_frames(frame_count), run_model))
    return seen, [round(frame.time_seconds * 60) for frame, _ in results]


@pytest.mark.parametrize(
    "frame_count, expected_windows",
    [
        (0, []),
        (1, [[0, 0, 0, 0, 0]]),
        (3, [[0, 0, 1, 2, 2]]),
        (4, [[0, 0, 1, 2, 3], [2, 3, 3, 3, 3]]),
        (8, [[0, 0, 1, 2, 3], [2, 3, 4, 5, 6], [5, 6, 7, 7, 7]]),
    ],
)
def test_every_frame_gets_a_heatmap_with_its_neighbours_in_view(
    frame_count, expected_windows
):
    windows, frames_returned = windows_seen(frame_count)
    assert windows == expected_windows
    assert frames_returned == list(range(frame_count))


def test_heatmaps_are_matched_to_their_own_frames_in_frame_pixels():
    def run_model(canvases):
        return np.array(
            [
                heatmap_with_peak(100, 30 * int(canvas[0, 272, 480]) + 60, 0.9)
                for canvas in canvases[1:4]
            ]
        )

    results = find_ball(numbered_frames(6), run_model)
    pixels = [detections[0].pixel for _, detections in results]
    # Two canvas pixels per cell, then a 160-wide frame on a 960-wide canvas with a 2-row border
    expected = [((30 * i + 60.5) * 2 / 6, (100.5 * 2 - 2) / 6) for i in range(6)]
    np.testing.assert_allclose(pixels, expected, atol=0.01)


def test_all_detections_above_the_limit_are_given_strongest_first():
    image = np.zeros((544, 960, 3), np.uint8)
    weak, strong, too_weak = (
        heatmap_with_peak(row, row, score)
        for row, score in ((150, 0.3), (50, 0.9), (100, MIN_SCORE - 0.01))
    )
    first, second = detector.read_detections(weak + strong + too_weak, image)
    assert first == Detection(
        pytest.approx((101, 101), abs=0.1), pytest.approx(0.9, abs=0.01)
    )
    assert second.pixel == pytest.approx((301, 301), abs=0.1)
    assert detector.read_detections(np.zeros((272, 480), np.float32), image) == ()


def test_an_error_while_reading_frames_reaches_the_caller():
    def broken_frames():
        yield from numbered_frames(7)
        raise RuntimeError("bad file")

    with pytest.raises(RuntimeError, match="bad file"):
        list(
            find_ball(
                broken_frames(), lambda canvases: np.zeros((3, 272, 480), np.float32)
            )
        )


def test_onnx_is_used_when_core_ml_fails(monkeypatch, capsys):
    def fail():
        # A plain Exception, as coremltools raises
        raise Exception("no native library")  # noqa: TRY002

    monkeypatch.setattr(detector, "load_coreml_model", fail)
    monkeypatch.setattr(detector, "load_onnx_model", lambda: "the ONNX model")
    assert detector.load_model() == "the ONNX model"
    assert (
        "ONNX Runtime, because Core ML failed (no native library)"
        in capsys.readouterr().out
    )


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_onnx_is_used_when_core_ml_only_fails_on_its_first_run(monkeypatch):
    class BrokenModel:
        def __init__(self, path):
            pass

        def predict(self, inputs):
            raise RuntimeError("could not build the model")

    monkeypatch.setattr("coremltools.models.MLModel", BrokenModel)
    monkeypatch.setattr(detector, "load_onnx_model", lambda: "the ONNX model")
    assert detector.load_model() == "the ONNX model"


@pytest.mark.skipif(sys.platform != "darwin", reason="Core ML needs macOS")
def test_both_backends_find_the_same_moving_ball():
    """A small dark ball that crosses a bright wall."""
    canvases = []
    rows, columns = np.mgrid[:544, :960]
    for index in range(5):
        canvas = np.full((3, 544, 960), 200, np.uint8)
        canvas[:, np.hypot(rows - 270, columns - (400 + 15 * index)) < 5] = 20
        canvases.append(canvas)
    coreml_heatmaps, onnx_heatmaps = (
        load()(canvases) for load in (load_coreml_model, load_onnx_model)
    )
    assert coreml_heatmaps.shape == onnx_heatmaps.shape == (3, 272, 480)
    assert coreml_heatmaps.dtype == onnx_heatmaps.dtype == np.float32
    np.testing.assert_allclose(coreml_heatmaps, onnx_heatmaps, atol=0.05)
