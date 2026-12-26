"""
Stream a video's frames together with their real timestamps.
Recordings do not have an exact frame rate, so ffprobe lists the times and FFmpeg passes every
frame through unchanged. Times count from the start of the audio, like the times of clap_offset.
Faster recordings are reduced to about 30 fps, which the ball model was made for, by skipping
frames. The frames that are kept keep their own real times.
"""

import json
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Long side of the frames the ball is tracked on, in pixels
TRACKING_LONG_SIDE = 1920

# Frame rate the ball model was made for
TRACKING_FPS = 30

# How much of FFmpeg's messages to show when it fails, in characters
MAX_MESSAGE_LENGTH = 2000


@dataclass(frozen=True)
class TimedFrame:
    """
    One video frame. image is RGB at tracking resolution.
    """

    time_seconds: float
    image: np.ndarray


def probe(video_path: Path, stream: str, entries: str) -> dict[str, Any]:
    """
    Read information about one stream of a video with ffprobe.

    Arguments:
    video_path: (Path) video file
    stream: (str) which stream, such as "v:0" for the first video stream
    entries: (str) what to read, in the format of ffprobe's -show_entries

    Return:
    (dict) ffprobe's JSON output
    """

    command = ["ffprobe", "-v", "error", "-select_streams", stream]
    command += ["-show_entries", entries, "-of", "json", str(video_path)]
    return json.loads(
        subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    )


def tracking_size(video_path: Path) -> tuple[int, int]:
    """
    Find the size of the frames from read_frames.

    Arguments:
    video_path: (Path) video file

    Return:
    (tuple[int, int]) width and height in pixels
    """

    entries = "stream=width,height:stream_side_data=rotation"
    stream = probe(video_path, "v:0", entries)["streams"][0]
    width, height = stream["width"], stream["height"]
    # FFmpeg turns a rotated recording upright before scaling it
    rotations = [data.get("rotation", 0) for data in stream.get("side_data_list", [])]
    if sum(rotations) % 180 != 0:
        width, height = height, width
    scale = TRACKING_LONG_SIDE / max(width, height)
    return round(width * scale), round(height * scale)


def frame_times(video_path: Path) -> list[float]:
    """
    List the time of every frame.

    Arguments:
    video_path: (Path) video file

    Return:
    (list[float]) seconds since the start of the audio, in the order the frames are shown
    """

    audio_streams = probe(video_path, "a:0", "stream=start_time")["streams"]
    if not audio_streams:
        raise ValueError(f"{video_path} has no audio")
    audio_start = float(audio_streams[0]["start_time"])
    packets = probe(video_path, "v:0", "packet=pts_time,flags")["packets"]
    # Packets are stored in decoding order. Those flagged D are cut from the video, not shown.
    shown_times = [float(p["pts_time"]) for p in packets if "D" not in p["flags"]]
    return [video_time - audio_start for video_time in sorted(shown_times)]


def frame_step(times: list[float]) -> int:
    """
    Find how many frames to move forward each time to get about TRACKING_FPS.

    Arguments:
    times: (list[float]) output of frame_times

    Return:
    (int) 1 to keep every frame, 2 to keep every second one, and so on
    """

    if len(times) < 2:
        return 1
    recorded_fps = 1 / np.median(np.diff(times))
    return max(1, round(recorded_fps / TRACKING_FPS))


def read_frames(video_path: Path) -> Iterator[TimedFrame]:
    """
    Decode a video at about TRACKING_FPS, one frame at a time.

    Arguments:
    video_path: (Path) video file

    Return:
    (Iterator[TimedFrame]) the frames that are kept, in time order
    """

    width, height = tracking_size(video_path)
    times = frame_times(video_path)
    step = frame_step(times)
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video_path)]
    command += ["-map", "0:v:0", "-vf", f"scale={width}:{height}:flags=area"]
    command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    # FFmpeg also reports harmless things, such as frames with almost the same time, or that it was
    # stopped before the end. Its messages are only shown if frames are missing.
    messages = tempfile.TemporaryFile()  # noqa: SIM115  closed below
    ffmpeg = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=messages)
    assert ffmpeg.stdout is not None  # because of PIPE
    try:
        for index, time_seconds in enumerate(times):
            pixels = ffmpeg.stdout.read(width * height * 3)
            if len(pixels) < width * height * 3:
                ffmpeg.wait()  # so all its messages are there
                messages.seek(0)
                raise RuntimeError(
                    f"{video_path}: FFmpeg gave {index} frames for {len(times)} timestamps\n"
                    + messages.read().decode(errors="replace")[-MAX_MESSAGE_LENGTH:]
                )
            # Skipped here and not in FFmpeg, so the check above still covers every frame
            if index % step == 0:
                image = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
                yield TimedFrame(time_seconds, image)
        if ffmpeg.stdout.read(1):
            raise RuntimeError(
                f"{video_path}: FFmpeg gave more frames than the {len(times)} timestamps"
            )
    finally:
        # Also reached when the caller stops early
        ffmpeg.kill()
        ffmpeg.stdout.close()
        ffmpeg.wait()
        messages.close()
