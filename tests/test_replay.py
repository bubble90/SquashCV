"""Tests for the replay. No window is opened."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import main
from ball_tracking import replay
from ball_tracking.replay import (
    LEFT_ARROWS,
    PAUSED_WAIT_MS,
    RIGHT_ARROWS,
    FrameRecorder,
    RecordedVideo,
    Replay,
    clock_text,
    frames_path,
)
from ball_tracking.tracker import MEASURED, BallRow

FRAME_COUNT = 90
FRAME_SECONDS = 1 / 30
BAR_STEP = 7  # a white bar moves this many pixels to the right in every frame
FIRST_TIME_B = 1.01  # B only covers the last two seconds of A


def record(path, first_time=0.0, count=FRAME_COUNT):
    recorder = FrameRecorder(path)
    for index in range(count):
        image = np.full((360, 640, 3), 60, np.uint8)
        image[:, BAR_STEP * index : BAR_STEP * (index + 1)] = 255
        recorder.add(first_time + index * FRAME_SECONDS, (600.0, 300.0), image)
    recorder.close()
    return recorder


def frame_number(image):
    """Find the bar in a row of pixels away from the ball."""
    columns = np.flatnonzero(image[50, :, 0] > 160)
    return round((columns.mean() - (BAR_STEP - 1) / 2) / BAR_STEP)


@pytest.fixture
def folder(tmp_path):
    """The output folder of a run of three seconds."""
    (tmp_path / "temporary").mkdir()
    recorders = {
        "a": record(frames_path(tmp_path / "temporary", "a")),
        "b": record(frames_path(tmp_path / "temporary", "b"), FIRST_TIME_B, 60),
    }
    rows = [
        BallRow(index * FRAME_SECONDS, (3, 5, 1), (600, 300), (900, 600), MEASURED)
        for index in range(FRAME_COUNT)
    ]
    videos, sizes = (
        {"a": Path("a.mov"), "b": Path("b.mov")},
        {"a": (1920, 1080), "b": (1920, 1080)},
    )
    main.save_results(tmp_path / "out", videos, 0.0, sizes, rows, recorders)
    return tmp_path / "out"


@pytest.fixture
def player(folder):
    return Replay(folder)


def test_frames_can_be_read_in_any_order(tmp_path):
    recorder = record(tmp_path / "frames.mp4")
    video = RecordedVideo(recorder.path, recorder.frames)
    for index in (0, 1, 2, 50, 51, 7, 7, 89, 0, 88, 13):
        assert frame_number(video.read(index)) == index


def test_each_row_shows_the_nearest_frame_of_both_videos(player):
    player.go_to(60)
    view = player.draw()
    # 2.00 s is 0.99 s after the start of B
    assert frame_number(view[:360, 800:]) == 60
    assert frame_number(view[360:, 800:]) == 30
    player.go_to(10)
    assert not player.draw()[360:, 800:].any()  # before the start of B


def test_the_keys_pause_step_and_skip(player):
    assert player.press(ord(" ")) and not player.is_playing
    assert player.press(ord(" ")) and player.is_playing
    player.go_to(40)
    player.press(RIGHT_ARROWS[0])
    assert player.index == 70 and player.is_playing
    player.press(LEFT_ARROWS[0])
    assert player.index == 40
    player.press(ord("d"))
    assert player.index == 41 and not player.is_playing
    player.press(ord("a"))
    player.press(ord("a"))
    assert player.index == 39
    assert player.press(-1) and player.index == 39
    assert not player.press(ord("q"))


def test_moving_stops_at_both_ends(player):
    player.press(ord("a"))
    player.press(LEFT_ARROWS[0])
    assert player.index == 0
    player.go_to(80)
    player.press(RIGHT_ARROWS[0])
    player.press(ord("d"))
    assert player.index == FRAME_COUNT - 1


def test_it_pauses_at_the_end_and_space_starts_again(player):
    player.go_to(FRAME_COUNT - 2)
    player.play_on()
    assert player.index == FRAME_COUNT - 1 and player.is_playing
    player.play_on()
    assert player.index == FRAME_COUNT - 1 and not player.is_playing
    player.press(ord(" "))
    assert player.index == 0 and player.is_playing


def test_it_plays_at_the_speed_of_the_recording(player):
    assert player.wait_ms(0.0) == 33
    assert player.wait_ms(0.01) == 23
    assert player.wait_ms(1.0) == 1  # never 0, which would wait for a key forever
    player.is_playing = False
    assert player.wait_ms(0.0) == PAUSED_WAIT_MS


class FakeWindow:
    """Stands in for the OpenCV window and the clock. Every wait ends 3 ms late."""

    def __init__(self, player, monkeypatch):
        self.player = player
        self.clock = 0.0
        self.shown = []  # (index, time) of every picture
        self.actions = {}  # number of pictures shown -> key to press, or function to call
        monkeypatch.setattr(replay.time, "perf_counter", lambda: self.clock)
        monkeypatch.setattr(player, "draw", lambda: None)
        for name in ("namedWindow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, lambda *_: None)
        monkeypatch.setattr(cv2, "waitKey", lambda _: -1)
        monkeypatch.setattr(cv2, "imshow", self.show)
        monkeypatch.setattr(cv2, "createTrackbar", self.create_slider)
        monkeypatch.setattr(cv2, "setTrackbarPos", self.set_slider)
        monkeypatch.setattr(cv2, "waitKeyEx", self.wait_key)

    def show(self, title, image):
        self.shown.append((self.player.index, self.clock))

    def create_slider(self, name, title, value, maximum, on_change):
        self.slider_maximum, self.on_change = maximum, on_change

    def set_slider(self, name, title, value):
        # The real one also reports the changes that the program makes
        self.on_change(value)

    def wait_key(self, milliseconds):
        assert milliseconds > 0
        self.clock += milliseconds / 1000 + 0.003
        action = self.actions.pop(len(self.shown), -1)
        if callable(action):
            action()
            return -1
        return action

    def indices(self):
        return [index for index, _ in self.shown]


@pytest.fixture
def window(player, monkeypatch):
    return FakeWindow(player, monkeypatch)


def test_small_delays_do_not_add_up(player, window):
    window.actions = {61: ord("q")}
    player.run()
    assert window.shown[60][1] - window.shown[0][1] == pytest.approx(2.0, abs=0.01)


def test_a_long_delay_is_not_caught_up_in_a_rush(player, window):
    def hold_up():
        window.clock += 1.0

    window.actions = {10: hold_up, 41: ord("q")}
    player.run()
    assert window.indices() == list(range(41))
    # 30 rows take one second, of which only a tenth may be caught up
    assert window.shown[40][1] - window.shown[10][1] > 0.85


def test_the_picture_follows_the_slider_while_it_is_dragged(player, window):
    def drag():
        # All of this happens before the wait for a key ends
        for index in (30, 40, 50):
            window.on_change(index)
        assert window.indices()[-3:] == [30, 40, 50]

    window.actions = {5: drag, 10: ord("q")}
    player.run()
    assert window.slider_maximum == FRAME_COUNT - 1
    assert window.indices() == [0, 1, 2, 3, 4, 30, 40, 50, 51, 52]


def test_space_pauses_and_resumes_playing(player, window):
    # Pausing draws the same row again, with the word "paused"
    window.actions = {3: ord(" "), 4: ord(" "), 7: ord("q")}
    player.run()
    assert window.indices() == [0, 1, 2, 2, 2, 3, 4]


def test_a_single_row_can_be_replayed(player, window):
    player.rows = player.rows[:1]
    window.actions = {2: ord("q")}  # shown again when it pauses at the end
    player.run()
    assert window.indices() == [0, 0]


def test_a_video_filmed_upright_is_shown_whole(folder):
    path = frames_path(folder, "a")
    recorder = FrameRecorder(path)
    recorder.add(0.0, None, np.full((1138, 640, 3), 200, np.uint8))
    recorder.close()
    view = Replay(folder).draw()[:360, 800:]
    columns = np.flatnonzero(view[20, :, 0] > 100)
    assert len(columns) == pytest.approx(360 * 640 / 1138, abs=3)


def test_a_run_without_saved_frames_cannot_be_replayed(folder, tmp_path):
    with pytest.raises(RuntimeError, match="no earlier run"):
        Replay(tmp_path / "missing")
    results = json.loads((folder / "ball.json").read_text())
    del results["frames"]
    (folder / "ball.json").write_text(json.dumps(results))
    with pytest.raises(RuntimeError, match="no saved frames"):
        Replay(folder)


def test_the_replay_option_opens_the_folder_of_the_two_videos(monkeypatch):
    opened = []

    class ReplayWithoutWindow:
        def __init__(self, folder):
            opened.append(str(folder))

        def run(self):
            opened.append("run")

    monkeypatch.setattr(main, "Replay", ReplayWithoutWindow)
    main.main(["videos/left.mov", "videos/right.mov", "--replay"])
    assert opened == ["out/left_right", "run"]


def test_the_replay_option_explains_what_is_missing(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="no earlier run"):
        main.main(["left.mov", "right.mov", "--replay"])


def test_times_are_shown_in_minutes_and_seconds():
    assert [clock_text(time) for time in (-0.2, 5, 65.9, 600)] == [
        "0:00",
        "0:05",
        "1:05",
        "10:00",
    ]
