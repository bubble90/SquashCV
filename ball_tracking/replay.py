"""
Save the small frames of a run, and replay the run from them.
The recordings themselves are too large to jump around in smoothly. The small frames, which the
workers already make for the display, take a few megabytes per minute.
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ball_tracking.display import (
    MAX_FRAME_DISTANCE_SECONDS,
    TRAIL_ROWS,
    WHITE,
    court_view_camera,
    draw_empty_court,
    draw_window,
)
from ball_tracking.timed_frames import TRACKING_FPS
from ball_tracking.tracker import BallRow

WINDOW_TITLE = "Squash replay (Space: pause, arrows: 1 s, A/D: 1 frame, Q: quit)"
SLIDER_NAME = "Frame"

# Key codes of the arrows on macOS, Linux and Windows
LEFT_ARROWS = (63234, 65361, 2424832)
RIGHT_ARROWS = (63235, 65363, 2555904)

ARROW_SECONDS = 1.0

# How often the keys and the slider are checked while paused
PAUSED_WAIT_MS = 20

# After a longer hold-up than this, play on from there instead of rushing to catch up
MAX_CATCH_UP_SECONDS = 0.1


def frames_path(folder: Path, video: str) -> Path:
    """
    Name the file with the small frames of video "a" or "b".
    """

    return folder / f"frames_{video}.mp4"


# Saving


class FrameRecorder:
    """
    Saves the small frames of one video while it is tracked.
    """

    def __init__(self, path: Path) -> None:
        """
        Arguments:
        path: (Path) MP4 file to write
        """

        self.path = path
        # Time on A's clock and detected (x, y) pixel or None, for every frame
        self.frames: list[tuple[float, tuple[float, float] | None]] = []
        self.writer: cv2.VideoWriter | None = None

    def add(
        self, time_seconds: float, pixel: tuple[float, float] | None, image: np.ndarray
    ) -> None:
        """
        Save one frame.

        Arguments:
        time_seconds: (float) time of the frame on A's clock
        pixel: (tuple[float, float] | None) detected ball at tracking resolution
        image: (np.ndarray) small BGR copy of the frame
        """

        if self.writer is None:
            height, width = image.shape[:2]
            codec = cv2.VideoWriter.fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(
                str(self.path), codec, TRACKING_FPS, (width, height)
            )
            if not self.writer.isOpened():
                raise RuntimeError(f"could not write {self.path}")
        self.writer.write(image)
        self.frames.append((time_seconds, pixel))

    def close(self) -> None:
        """
        Finish the file.
        """

        if self.writer is not None:
            self.writer.release()


# Replaying


class RecordedVideo:
    """
    The small frames of one video, which can be read in any order.
    """

    def __init__(self, path: Path, frames: list) -> None:
        """
        Arguments:
        path: (Path) file written by a FrameRecorder
        frames: (list) the recorder's frames, as read from the JSON file
        """

        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"could not read {path}")
        self.times = np.array([time_seconds for time_seconds, _ in frames])
        self.pixels = [pixel for _, pixel in frames]
        # The frame that was read last
        self.index = -1
        self.image: np.ndarray | None = None

    def nearest_index(self, time_seconds: float) -> int | None:
        """
        Find the frame to show at a moment on A's clock, or None if the video does not cover it.
        """

        delays = np.abs(self.times - time_seconds)
        nearest = int(np.argmin(delays))
        return nearest if delays[nearest] <= MAX_FRAME_DISTANCE_SECONDS else None

    def read(self, index: int) -> np.ndarray | None:
        """
        Read one frame.

        Arguments:
        index: (int) which frame, from 0

        Return:
        (np.ndarray | None) BGR image, or None if it cannot be read
        """

        if index != self.index:
            # Reading on from the last frame is much faster than jumping
            if index != self.index + 1:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            was_read, image = self.capture.read()
            self.index, self.image = index, image if was_read else None
        return self.image


class Replay:
    """
    Plays the saved results of a run, like a video player.
    """

    def __init__(self, folder: Path) -> None:
        """
        Arguments:
        folder: (Path) output folder of the run
        """

        results_path = folder / "ball.json"
        if not results_path.is_file():
            raise RuntimeError(f"there is no earlier run in {folder} to replay")
        results = json.loads(results_path.read_text())
        # Runs from before the replay existed did not save their frames
        if "frames" not in results:
            raise RuntimeError(
                f"the run in {folder} has no saved frames. Run it once more without --replay"
            )
        self.rows = [
            BallRow(
                row["t"], row["xyz_m"], row["pixel_a"], row["pixel_b"], row["status"]
            )
            for row in results["rows"]
        ]
        self.videos = {
            video: RecordedVideo(frames_path(folder, video), frames)
            for video, frames in results["frames"].items()
        }
        self.view_camera = court_view_camera()
        self.empty_court = draw_empty_court(self.view_camera)
        self.index = 0
        self.is_playing = True
        # The index and is_playing that the window shows now
        self.shown: tuple[int, bool] | None = None

    def go_to(self, index: int) -> None:
        """
        Move to a row, or to the first or last one if there is no such row.
        """

        self.index = min(max(index, 0), len(self.rows) - 1)

    def skip_seconds(self, seconds: float) -> None:
        """
        Move to the row nearest to that much later, or earlier if seconds is negative.
        """

        target = self.rows[self.index].time_seconds + seconds
        times = np.array([row.time_seconds for row in self.rows])
        self.go_to(int(np.argmin(np.abs(times - target))))

    def press(self, key: int) -> bool:
        """
        React to a key.

        Arguments:
        key: (int) code from cv2.waitKeyEx, -1 if no key was pressed

        Return:
        (bool) False if the user wants to quit
        """

        if key in (ord("q"), ord("Q")):
            return False
        if key == ord(" "):
            self.is_playing = not self.is_playing
            # At the end there is nothing left to play, so start again
            if self.is_playing and self.index == len(self.rows) - 1:
                self.go_to(0)
        elif key in LEFT_ARROWS:
            self.skip_seconds(-ARROW_SECONDS)
        elif key in RIGHT_ARROWS:
            self.skip_seconds(ARROW_SECONDS)
        elif key in (ord("a"), ord("A"), ord("d"), ord("D")):
            self.is_playing = False
            self.go_to(self.index + (1 if key in (ord("d"), ord("D")) else -1))
        return True

    def draw(self) -> np.ndarray:
        """
        Draw the window for the current row.

        Return:
        (np.ndarray) BGR image, the same as the display showed plus the time
        """

        rows = self.rows[max(0, self.index + 1 - TRAIL_ROWS) : self.index + 1]
        detected_pixels, images = {}, {}
        for name, video in self.videos.items():
            indices = [video.nearest_index(row.time_seconds) for row in rows]
            detected_pixels[name] = [
                None if index is None else video.pixels[index] for index in indices
            ]
            images[name] = None if indices[-1] is None else video.read(indices[-1])
        view = draw_window(
            self.empty_court, self.view_camera, rows, detected_pixels, images
        )

        text = f"{clock_text(rows[-1].time_seconds)} / {clock_text(self.rows[-1].time_seconds)}"
        if not self.is_playing:
            text += "  paused"
        cv2.putText(
            view, text, (520, 698), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 1, cv2.LINE_AA
        )
        return view

    def show(self) -> None:
        """
        Update the window, if anything has changed.
        """

        if self.shown != (self.index, self.is_playing):
            self.shown = (self.index, self.is_playing)
            cv2.imshow(WINDOW_TITLE, self.draw())
            cv2.setTrackbarPos(SLIDER_NAME, WINDOW_TITLE, self.index)

    def slide_to(self, index: int) -> None:
        """
        React to the slider. The window is updated here, because macOS does not return to the loop
        in run until the mouse button is released.
        """

        self.go_to(index)
        self.show()

    def run(self) -> None:
        """
        Show the window until the user quits.
        """

        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar(
            SLIDER_NAME, WINDOW_TITLE, 0, max(1, len(self.rows) - 1), self.slide_to
        )
        # When the current row was due, so small delays do not add up
        row_began = time.perf_counter()
        keeps_going = True
        while keeps_going:
            self.show()
            index = self.index
            key = cv2.waitKeyEx(self.wait_ms(time.perf_counter() - row_began))
            keeps_going = self.press(key)
            now = time.perf_counter()
            # Not if a key or the slider has just moved it
            if self.is_playing and key == -1 and self.index == index:
                next_row_due = row_began + self.row_seconds()
                row_began = max(next_row_due, now - MAX_CATCH_UP_SECONDS)
                self.play_on()
            else:
                row_began = now
        cv2.destroyAllWindows()
        # macOS only closes it when events are handled
        cv2.waitKey(1)

    def row_seconds(self) -> float:
        """
        Find how long the current row lasts in the recording, 0 for the last one.
        """

        next_index = min(self.index + 1, len(self.rows) - 1)
        return self.rows[next_index].time_seconds - self.rows[self.index].time_seconds

    def wait_ms(self, passed_seconds: float) -> int:
        """
        Find how long to wait for a key, to play at the speed of the recording.

        Arguments:
        passed_seconds: (float) time since the current row was due

        Return:
        (int) milliseconds, at least 1 because 0 would wait until a key is pressed
        """

        if not self.is_playing:
            return PAUSED_WAIT_MS
        return max(1, round(1000 * (self.row_seconds() - passed_seconds)))

    def play_on(self) -> None:
        """
        Move to the next row, or pause at the end.
        """

        if self.index == len(self.rows) - 1:
            self.is_playing = False
        else:
            self.index += 1


def clock_text(time_seconds: float) -> str:
    """
    Write a time as minutes and seconds, such as 1:05.
    """

    minutes, seconds = divmod(int(max(0, time_seconds)), 60)
    return f"{minutes}:{seconds:02d}"
