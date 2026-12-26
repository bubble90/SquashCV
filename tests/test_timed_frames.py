"""Tests for reading frames with their timestamps, on small generated videos."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ball_tracking import timed_frames
from ball_tracking.timed_frames import (
    frame_step,
    frame_times,
    read_frames,
    tracking_size,
)

FRAME_COUNT = 12
GREY_STEP = 20  # each frame is this much brighter than the one before
VIDEO_DELAY_SECONDS = 0.25


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """A video with uneven frame times, stored out of order, that starts after its audio."""
    path = tmp_path_factory.mktemp("videos") / "uneven.mov"
    source = f"color=black:size=320x180:rate=30,geq=lum='N*{GREY_STEP}':cb=128:cr=128"
    # Every third frame comes 10 ms late
    source += ",settb=1/600,setpts='N*20+if(eq(mod(N,3),2),6,0)'"
    command = ["ffmpeg", "-loglevel", "error"]
    command += ["-itsoffset", str(VIDEO_DELAY_SECONDS), "-f", "lavfi", "-i", source]
    command += ["-f", "lavfi", "-i", "sine=duration=1", "-frames:v", str(FRAME_COUNT)]
    command += ["-fps_mode", "passthrough", "-enc_time_base:v", "1/600"]
    command += ["-c:v", "libx264", "-bf", "2", "-color_range", "tv", str(path)]
    subprocess.run(command, check=True)
    return path


def expected_times():
    return [
        VIDEO_DELAY_SECONDS + index / 30 + 0.01 * (index % 3 == 2)
        for index in range(FRAME_COUNT)
    ]


def test_frame_times_are_real_and_count_from_the_start_of_the_audio(video):
    assert frame_times(video) == pytest.approx(expected_times(), abs=0.001)


def test_a_late_audio_start_is_subtracted(monkeypatch):
    def fake_probe(video_path, stream, entries):
        if stream == "a:0":
            return {"streams": [{"start_time": "0.5"}]}
        times_and_flags = [
            ("1.0", "K__"),
            ("1.2", "___"),
            ("1.1", "___"),
            ("0.9", "_D_"),
        ]
        return {"packets": [{"pts_time": t, "flags": f} for t, f in times_and_flags]}

    monkeypatch.setattr(timed_frames, "probe", fake_probe)
    assert frame_times(Path("any.mov")) == pytest.approx([0.5, 0.6, 0.7])


def test_every_frame_is_paired_with_its_own_time(video):
    frames = list(read_frames(video))
    assert [frame.time_seconds for frame in frames] == frame_times(video)
    assert {frame.image.shape for frame in frames} == {(1080, 1920, 3)}
    brightness = [np.median(frame.image) for frame in frames]
    # Limited-range video: full-range grey is (luma - 16) * 255 / 219
    expected = [
        max(0, index * GREY_STEP - 16) * 255 / 219 for index in range(FRAME_COUNT)
    ]
    np.testing.assert_allclose(brightness, expected, atol=4)


@pytest.mark.parametrize(
    "fps, step", [(24, 1), (29.97, 1), (30, 1), (50, 2), (59.9, 2), (60, 2), (120, 4)]
)
def test_frame_step_brings_any_recording_to_about_30_fps(fps, step):
    assert frame_step([index / fps for index in range(10)]) == step


def test_frame_step_of_a_video_too_short_to_have_a_rate():
    assert frame_step([]) == frame_step([0.0]) == 1


def test_frames_that_are_kept_keep_their_own_image_and_time(video, monkeypatch):
    every_frame = list(read_frames(video))
    monkeypatch.setattr(timed_frames, "TRACKING_FPS", 15)
    kept = list(read_frames(video))
    assert [frame.time_seconds for frame in kept] == frame_times(video)[::2]
    for frame, original in zip(kept, every_frame[::2], strict=True):
        np.testing.assert_array_equal(frame.image, original.image)


def test_a_rotated_recording_is_read_upright(video, tmp_path):
    rotated = tmp_path / "rotated.mov"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-display_rotation",
        "90",
        "-i",
        str(video),
    ]
    subprocess.run([*command, "-c", "copy", str(rotated)], check=True)
    assert tracking_size(rotated) == (1080, 1920)
    assert next(read_frames(rotated)).image.shape == (1920, 1080, 3)


@pytest.mark.parametrize(
    "count_change, message", [(1, "12 frames for 13"), (-1, "more frames")]
)
@pytest.mark.parametrize("tracking_fps", [30, 15])  # 15 skips every second frame
def test_frames_and_times_must_stay_one_to_one(
    video, monkeypatch, count_change, message, tracking_fps
):
    monkeypatch.setattr(timed_frames, "TRACKING_FPS", tracking_fps)
    wrong_times = [index / 30 for index in range(FRAME_COUNT + count_change)]
    monkeypatch.setattr(timed_frames, "frame_times", lambda path: wrong_times)
    with pytest.raises(RuntimeError, match=message):
        list(read_frames(video))


def test_a_video_without_audio_is_refused(video, tmp_path):
    silent = tmp_path / "silent.mov"
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        str(video),
        "-an",
        "-c",
        "copy",
        str(silent),
    ]
    subprocess.run(command, check=True)
    with pytest.raises(ValueError, match="no audio"):
        frame_times(silent)


def test_ffmpeg_is_silent_when_reading_stops_early(video, capfd):
    for _ in read_frames(video):
        break
    assert capfd.readouterr().err == ""


def test_the_messages_of_ffmpeg_are_shown_when_it_fails(video, monkeypatch, tmp_path):
    times, size = frame_times(video), timed_frames.tracking_size(video)
    broken = tmp_path / "broken.mov"
    broken.write_bytes(b"not a video")
    monkeypatch.setattr(timed_frames, "frame_times", lambda _: times)
    monkeypatch.setattr(timed_frames, "tracking_size", lambda _: size)
    with pytest.raises(RuntimeError, match="gave 0 frames") as error:
        list(read_frames(broken))
    assert "Invalid data" in str(error.value)
