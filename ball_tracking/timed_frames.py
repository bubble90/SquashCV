"""
Stream a video's frames together with their real timestamps.
Recordings do not have an exact frame rate, so ffprobe lists the times and FFmpeg gives the frames
without changing their times. Times count from the start of the audio, like the times of
clap_offset. Faster recordings are reduced to about 30 fps, which the ball model was made for, by
skipping frames. The frames that are kept keep their own real times.
Decoding 4K video is the slowest part of the program, so a Mac's video chip does it if it can.
"""

import json
import subprocess
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

# All ball positions in a video are in pixels of a frame with this long side
TRACKING_LONG_SIDE = 1920

# Long side of the images, in pixels. The ball model takes this size, so larger ones would only
# have to be shrunk again.
IMAGE_LONG_SIDE = 960

# Frame rate the ball model was made for
TRACKING_FPS = 30

# Largest difference between the times of ffprobe and FFmpeg for the same frame, for rounding
MAX_TIME_DIFFERENCE_SECONDS = 0.002

# How much of FFmpeg's messages to show when it fails, in characters
MAX_MESSAGE_LENGTH = 2000


@dataclass(frozen=True)
class TimedFrame:
    """
    One video frame. image is RGB, with IMAGE_LONG_SIDE.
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
    Find the size of the frame that ball positions refer to.

    Arguments:
    video_path: (Path) video file

    Return:
    (tuple[int, int]) width and height in pixels
    """

    stream = probe(video_path, "v:0", "stream=width,height")["streams"][0]
    width, height = stream["width"], stream["height"]
    if rotation(video_path) % 180 != 0:
        width, height = height, width
    scale = TRACKING_LONG_SIDE / max(width, height)
    return round(width * scale), round(height * scale)


def rotation(video_path: Path) -> int:
    """
    Find how far a recording has to be turned to be upright, in degrees.
    """

    entries = "stream_side_data=rotation"
    stream = probe(video_path, "v:0", entries)["streams"][0]
    return sum(data.get("rotation", 0) for data in stream.get("side_data_list", []))


def audio_start(video_path: Path) -> float:
    """
    Find when the audio of a recording starts, in seconds on the file's own clock.
    """

    audio_streams = probe(video_path, "a:0", "stream=start_time")["streams"]
    if not audio_streams:
        raise ValueError(f"{video_path} has no audio")
    return float(audio_streams[0]["start_time"])


def frame_times(video_path: Path) -> list[float]:
    """
    List the time of every frame.

    Arguments:
    video_path: (Path) video file

    Return:
    (list[float]) seconds since the start of the audio, in the order the frames are shown
    """

    clock_start = audio_start(video_path)
    packets = probe(video_path, "v:0", "packet=pts_time,flags")["packets"]
    # Packets are stored in decoding order. Those flagged D are cut from the video, not shown.
    shown_times = [float(p["pts_time"]) for p in packets if "D" not in p["flags"]]
    return [video_time - clock_start for video_time in sorted(shown_times)]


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


def decoding_command(
    video_path: Path, size: tuple[int, int], step: int, on_chip: bool
) -> list[str]:
    """
    Build the FFmpeg command that writes the images of a video to its standard output.

    Arguments:
    video_path: (Path) video file
    size: (tuple[int, int]) output of tracking_size
    step: (int) output of frame_step
    on_chip: (bool) decode on the Mac's video chip instead of the CPU

    Return:
    (list[str]) the command, to which more output options and the output can be added
    """

    width, height = size
    image_width, image_height = image_size(size)
    # Frames are skipped before anything else is done with them
    filters = [f"select='not(mod(n,{step}))'"]
    chip_options = []
    if on_chip:
        # The large frames stay in the chip's memory, because copying them is slow. The chip does not
        # shrink as smoothly as the CPU, so it only does the first step.
        chip_options = ["-hwaccel", "videotoolbox"]
        chip_options += ["-hwaccel_output_format", "videotoolbox_vld"]
        filters += [f"scale_vt=w={width}:h={height}", "hwdownload", "format=nv12"]
    filters.append(f"scale={image_width}:{image_height}:flags=area")
    command = ["ffmpeg", "-nostdin", "-y", "-loglevel", "error", *chip_options]
    # Keep the file's own clock, to compare the times with those of ffprobe
    command += [
        "-copyts",
        "-i",
        str(video_path),
        "-map",
        "0:v:0",
        "-vf",
        ",".join(filters),
    ]
    command += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    return command


def image_size(size: tuple[int, int]) -> tuple[int, int]:
    """
    Find the size of the images from read_frames.

    Arguments:
    size: (tuple[int, int]) output of tracking_size

    Return:
    (tuple[int, int]) width and height in pixels
    """

    width, height = size
    scale = IMAGE_LONG_SIDE / TRACKING_LONG_SIDE
    return round(width * scale), round(height * scale)


def can_decode_on_chip(video_path: Path, size: tuple[int, int]) -> bool:
    """
    Check if this computer has a video chip that can decode a video, by trying its first frame.

    Arguments:
    video_path: (Path) video file
    size: (tuple[int, int]) output of tracking_size

    Return:
    (bool) True if the chip can be used
    """

    # FFmpeg only turns recordings upright on the CPU. On the chip it gives no error.
    if rotation(video_path) != 0:
        return False
    command = decoding_command(video_path, size, step=1, on_chip=True)
    command += ["-frames:v", "1", "-"]
    attempt = subprocess.run(command, check=False, capture_output=True)
    width, height = image_size(size)
    return attempt.returncode == 0 and len(attempt.stdout) == width * height * 3


def read_frames(video_path: Path) -> Iterator[TimedFrame]:
    """
    Decode a video at about TRACKING_FPS, one frame at a time.

    Arguments:
    video_path: (Path) video file

    Return:
    (Iterator[TimedFrame]) the frames that are kept, in time order
    """

    size = tracking_size(video_path)
    width, height = image_size(size)
    times = frame_times(video_path)
    step = frame_step(times)
    kept_times = times[::step]
    on_chip = can_decode_on_chip(video_path, size)
    decoder = "Mac video chip" if on_chip else "CPU"
    print(f"Video decoding of {video_path.name}: {decoder}", flush=True)

    with (
        # FFmpeg also reports harmless things, such as frames with almost the same time, or that it
        # was stopped before the end. Its messages are only shown if frames are missing.
        tempfile.TemporaryFile() as messages,
        tempfile.TemporaryFile("w+") as decoded_times,
    ):
        command = decoding_command(video_path, size, step, on_chip)
        # Also write the time of every frame that is given, to check them at the end. The file has no
        # name, so nothing is left behind if this process is stopped.
        command += ["-stats_enc_pre:v", f"/dev/fd/{decoded_times.fileno()}"]
        # In whole time units and the length of a unit, because FFmpeg rounds its times in seconds
        command += ["-stats_enc_pre_fmt:v", "{ptsi} {tbi}", "-"]
        ffmpeg = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=messages,
            pass_fds=[decoded_times.fileno()],
        )
        assert ffmpeg.stdout is not None  # because of PIPE
        try:
            for index, time_seconds in enumerate(kept_times):
                pixels = ffmpeg.stdout.read(width * height * 3)
                if len(pixels) < width * height * 3:
                    ffmpeg.wait()  # so all its messages are there
                    messages.seek(0)
                    raise RuntimeError(
                        f"{video_path}: FFmpeg gave {index} frames for {len(kept_times)} timestamps\n"
                        + messages.read().decode(errors="replace")[-MAX_MESSAGE_LENGTH:]
                    )
                image = np.frombuffer(pixels, np.uint8).reshape(height, width, 3)
                yield TimedFrame(time_seconds, image)
            if ffmpeg.stdout.read(1):
                raise RuntimeError(
                    f"{video_path}: FFmpeg gave more frames than the {len(kept_times)} timestamps"
                )
            ffmpeg.wait()  # so all the times are there
            decoded_times.seek(0)
            clock_start = audio_start(video_path)
            file_times = [time + clock_start for time in kept_times]
            check_times(video_path, file_times, decoded_times.read().splitlines())
        finally:
            # Also reached when the caller stops early
            ffmpeg.kill()
            ffmpeg.stdout.close()
            ffmpeg.wait()


def check_times(
    video_path: Path, expected_times: list[float], decoded_times: list[str]
) -> None:
    """
    Check that every frame was given its own time. A single frame that FFmpeg leaves out would
    shift all later ones, which counting the frames does not show if others are skipped anyway.
    Raises RuntimeError if a time is wrong.

    Arguments:
    video_path: (Path) video file
    expected_times: (list[float]) times that the frames were given, on the file's clock
    decoded_times: (list[str]) times of the same frames according to FFmpeg, as a number of time
        units and the length of a unit in seconds, such as "50 1/600"
    """

    units_and_lengths = [line.split() for line in decoded_times]
    seconds = [
        float(int(units) * Fraction(length)) for units, length in units_and_lengths
    ]
    differences = np.array(seconds) - np.array(expected_times)
    if np.any(np.abs(differences) > MAX_TIME_DIFFERENCE_SECONDS):
        raise RuntimeError(f"{video_path}: FFmpeg's frames do not match the timestamps")
