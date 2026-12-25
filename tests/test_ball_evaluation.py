import json
import sys
import types
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from ball_tracking import evaluate_ball, label_ball
from ball_tracking.evaluation import UNSURE, above, clip_frames, save_json, score


def test_clip_frames_are_consecutive_runs_inside_the_margin():
    frames = clip_frames(frame_count=104, clips=2, clip_length=10)
    assert len(frames) == len(set(frames)) == 20
    assert frames[:10] == list(range(frames[0], frames[0] + 10))
    assert frames[0] >= 2 and frames[-1] < 102
    assert frames[10] - frames[9] > 1


def test_clip_frames_can_fill_the_segment_exactly():
    assert clip_frames(frame_count=24, clips=2, clip_length=10) == list(range(2, 22))


def test_clip_frames_reject_clips_that_do_not_fit():
    with pytest.raises(ValueError):
        clip_frames(frame_count=20, clips=2, clip_length=10)


def test_score_counts_each_outcome_once():
    labels = {
        "0": [10, 10],
        "1": [10, 10],
        "2": [10, 10],
        "3": None,
        "4": None,
        "5": UNSURE,
    }
    predictions = [[13, 14], [100, 10], None, [1, 1], None, [1, 1]]
    assert score(labels, predictions, tolerance=5) == {
        "visible": 3,
        "hit": 1,
        "wrong": 1,
        "missed": 1,
        "empty": 2,
        "false": 1,
    }


def test_above_drops_weak_and_absent_peaks():
    assert above([[1, 2, 0.6], [3, 4, 0.4], None], 0.5) == [[1, 2], None, None]


def test_save_json_replaces_the_file(tmp_path):
    path = tmp_path / "new" / "labels.json"
    save_json(path, {"a": 1})
    save_json(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 2}
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("cursor", [(0, 0), (1199, 0), (0, 674), (1199, 674)])
def test_draw_never_covers_the_frame(cursor):
    image = np.full((675, 1200, 3), 100, np.uint8)
    canvas = label_ball.draw(image, None, cursor, "caption")
    assert np.array_equal(canvas[:675, :1200], image)


def test_display_scale_fits_portrait_frames():
    assert label_ball.display_scale(1920, 1080) == 1200 / 1920
    assert label_ball.display_scale(1080, 1920) == 800 / 1920


def test_predict_puts_results_on_the_centre_frame_of_each_shot(monkeypatch):
    """Frames are numbered by their pixel value, so alignment is visible."""

    class Fusion:
        def __init__(self):
            self.net = lambda window: [types.SimpleNamespace(fast=[], now=[])]

        def ranked(self, window):
            self.net(window)
            values = [int(image) for image in window]
            assert values == list(range(values[0], values[0] + 5)), "crossed a cut"
            best = types.SimpleNamespace(pixel=[values[2], 0], score=1.0)
            return [best]

    fakes = {
        "pipeline.camera": {
            "shots": lambda files, ball_only: [(0, 7, None, ""), (7, 13, None, "")]
        },
        "pipeline.fusion": {"Fusion": Fusion},
        "pipeline.trajectory": {
            "link": lambda seq: [{"pixel": c[0].pixel} for c in seq]
        },
    }
    for name, members in fakes.items():
        module = types.ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(cv, "imread", lambda path: int(path))

    result = evaluate_ball.predict([Path(str(i)) for i in range(13)])

    centres = [2, 3, 4, 9, 10]
    for i in range(13):
        assert result["full pipeline"][i] == ([i, 0] if i in centres else None)


def test_report_keeps_the_published_threshold_when_it_is_best(capsys):
    # A score of 0.27 passes the ranker's 0.25 but no higher sweep value, and
    # the false peak at 0.22 passes every lower one.
    predictions = {
        "ball-v01 alone": [None, None],
        "ball-v2 alone": [None, None],
        "ranker top guess": [[10, 10, 0.27], [50, 50, 0.22]],
        "full pipeline": [None, None],
    }
    evaluate_ball.report(predictions, {"0": [10, 10], "1": None})
    assert "ranker top guess (best: 0.25)" in capsys.readouterr().out
