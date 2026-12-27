"""Tests for reading frames with their timestamps, on small generated videos."""

import subprocess
from pathlib import Path

import numpy as np
import pytest

from ball_tracking import timed_frames
from ball_tracking.timed_frames import (
    can_decode_on_chip,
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


@pytest.fixture(params=["chip", "cpu"])
def decoder(request, video, monkeypatch):
    """Run a test once with the video chip, if this computer has one, and once with the CPU."""
    if request.param == "cpu":
        monkeypatch.setattr(timed_frames, "can_decode_on_chip", lambda *_: False)
    elif not can_decode_on_chip(video, tracking_size(video)):
        pytest.skip("this computer has no video chip that FFmpeg can use")
    return request.param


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


def test_every_frame_is_paired_with_its_own_time(video, decoder, capsys):
    frames = list(read_frames(video))
    assert [frame.time_seconds for frame in frames] == frame_times(video)
    used = {"chip": "Mac video chip", "cpu": "CPU"}[decoder]
    assert f"Video decoding of uneven.mov: {used}" in capsys.readouterr().out
    assert {frame.image.shape for frame in frames} == {(540, 960, 3)}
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


def test_frames_that_are_kept_keep_their_own_image_and_time(
    video, decoder, monkeypatch
):
    every_frame = list(read_frames(video))
    monkeypatch.setattr(timed_frames, "TRACKING_FPS", 15)
    kept = list(read_frames(video))
    assert [frame.time_seconds for frame in kept] == frame_times(video)[::2]
    for frame, original in zip(kept, every_frame[::2], strict=True):
        np.testing.assert_array_equal(frame.image, original.image)


@pytest.mark.parametrize("degrees, is_upright", [(90, True), (180, False)])
def test_a_rotated_recording_is_turned_by_the_cpu(video, tmp_path, degrees, is_upright):
    rotated = tmp_path / "rotated.mov"
    command = ["ffmpeg", "-loglevel", "error", "-display_rotation", str(degrees)]
    command += ["-i", str(video), "-c", "copy", str(rotated)]
    subprocess.run(command, check=True)
    size = tracking_size(rotated)
    assert size == ((1080, 1920) if is_upright else (1920, 1080))
    # The chip would give the picture without turning it
    assert not can_decode_on_chip(rotated, size)
    shape = next(read_frames(rotated)).image.shape
    assert shape == ((960, 540, 3) if is_upright else (540, 960, 3))


def test_the_cpu_is_used_for_a_format_the_chip_cannot_decode(tmp_path, capsys):
    path = tmp_path / "unusual.mkv"
    command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i"]
    command += ["testsrc=size=320x180:rate=30", "-f", "lavfi", "-i", "sine"]
    subprocess.run([*command, "-t", "0.2", "-c:v", "ffv1", str(path)], check=True)
    assert len(list(read_frames(path))) == 6
    assert "Video decoding of unusual.mkv: CPU" in capsys.readouterr().out


@pytest.mark.parametrize(
    "count_change, tracking_fps, message",
    [
        (1, 30, "12 frames for 13"),
        (-1, 30, "more frames"),
        # Every second frame is skipped
        (1, 15, "6 frames for 7"),
        (-2, 15, "more frames"),
    ],
)
def test_frames_and_times_must_stay_one_to_one(
    video, decoder, monkeypatch, count_change, tracking_fps, message
):
    monkeypatch.setattr(timed_frames, "TRACKING_FPS", tracking_fps)
    wrong_times = [index / 30 for index in range(FRAME_COUNT + count_change)]
    monkeypatch.setattr(timed_frames, "frame_times", lambda path: wrong_times)
    with pytest.raises(RuntimeError, match=message):
        list(read_frames(video))


def test_a_single_missing_frame_is_noticed_when_frames_are_skipped(
    video, decoder, monkeypatch
):
    """The number of kept frames is right here, but from the middle on they are one too late."""
    times = frame_times(video)
    monkeypatch.setattr(timed_frames, "TRACKING_FPS", 15)
    monkeypatch.setattr(timed_frames, "frame_times", lambda _: times[:5] + times[6:])
    with pytest.raises(RuntimeError, match="do not match the timestamps"):
        list(read_frames(video))


def test_a_missing_first_frame_is_noticed_when_frames_are_skipped(
    tmp_path, monkeypatch
):
    """All frames are equally late here, and their number is right."""
    path = tmp_path / "even.mov"
    command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i"]
    command += ["testsrc=size=320x180:rate=60", "-f", "lavfi", "-i", "sine"]
    subprocess.run([*command, "-t", "0.2", str(path)], check=True)
    times = frame_times(path)
    assert len(times) == 12
    monkeypatch.setattr(timed_frames, "frame_times", lambda _: times[1:])
    with pytest.raises(RuntimeError, match="do not match the timestamps"):
        list(read_frames(path))


def test_a_recording_whose_clock_does_not_start_at_zero_is_read(
    video, decoder, tmp_path
):
    late = tmp_path / "late.ts"
    command = ["ffmpeg", "-loglevel", "error", "-i", str(video), "-c:v", "copy"]
    subprocess.run([*command, "-output_ts_offset", "5", str(late)], check=True)
    assert timed_frames.audio_start(late) > 4
    times = [frame.time_seconds for frame in read_frames(late)]
    assert times == pytest.approx(expected_times(), abs=0.05)


def test_a_recording_trimmed_without_encoding_it_again_keeps_its_times(
    video, decoder, monkeypatch, tmp_path
):
    """The frames before the cut are still in the file, but marked as not shown."""
    trimmed = tmp_path / "trimmed.mov"
    command = ["ffmpeg", "-loglevel", "error", "-ss", "0.42", "-i", str(video)]
    subprocess.run([*command, "-c", "copy", str(trimmed)], check=True)
    packets = timed_frames.probe(trimmed, "v:0", "packet=flags")["packets"]
    assert any("D" in packet["flags"] for packet in packets)

    monkeypatch.setattr(timed_frames, "TRACKING_FPS", 15)
    frames = list(read_frames(trimmed))
    assert len(frames) >= 3
    # The brightness tells which frame of the original video it is
    luma = [np.median(frame.image) * 219 / 255 + 16 for frame in frames]
    original_times = [expected_times()[round(value / GREY_STEP)] for value in luma]
    shifts = np.array(original_times) - [frame.time_seconds for frame in frames]
    assert np.ptp(shifts) < 0.002
    assert np.median(shifts) == pytest.approx(0.42, abs=0.05)  # sound is cut per packet


def test_a_10_bit_recording_is_decoded_by_the_cpu(tmp_path):
    path = tmp_path / "hdr.mov"
    command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i"]
    command += [
        "testsrc=size=320x180:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine",
        "-t",
        "0.2",
    ]
    command += ["-c:v", "libx265", "-x265-params", "log-level=none"]
    command += ["-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", str(path)]
    subprocess.run(command, check=True)
    assert not can_decode_on_chip(path, tracking_size(path))
    assert len(list(read_frames(path))) == 6


def test_the_times_of_a_long_recording_are_compared_exactly(tmp_path):
    path = tmp_path / "long.mov"
    command = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i"]
    command += ["color=black:size=320x180:rate=30,settb=1/600,setpts=N*600*1000.005"]
    command += ["-f", "lavfi", "-i", "sine=duration=1", "-frames:v", "8"]
    command += ["-fps_mode", "passthrough", "-enc_time_base:v", "1/600", str(path)]
    subprocess.run(command, check=True)
    times = [frame.time_seconds for frame in read_frames(path)]
    assert times == pytest.approx([index * 1000.005 for index in range(8)], abs=0.002)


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
    monkeypatch.setattr(timed_frames, "can_decode_on_chip", lambda *_: False)
    with pytest.raises(RuntimeError, match="gave 0 frames") as error:
        list(read_frames(broken))
    assert "Invalid data" in str(error.value)
