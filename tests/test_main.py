"""
End-to-end tests of main.py: two generated videos of a known flight, real processes, and a fake
model that finds the white ball in them.
"""

import itertools
import json
import multiprocessing
import signal
import subprocess
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_clap_offset import write_track
from test_stereo import CAMERA_A, CAMERA_B, lob, pixel_of

import main
from ball_tracking.display import Display
from ball_tracking.replay import Replay
from ball_tracking.timed_frames import TRACKING_LONG_SIDE, frame_times
from ball_tracking.tracker import BallRow
from ball_tracking.worker import start_worker

VIDEO_WIDTH, VIDEO_HEIGHT = 640, 360
VIDEO_SCALE = VIDEO_WIDTH / TRACKING_LONG_SIDE
VIDEO_SECONDS = 3.0
# On A's clock. No two gaps are equal, so the claps of both videos line up in only one way.
CLAP_TIMES = (0.40, 0.48, 0.72, 1.20, 1.36, 1.76)
FLIGHT_START = 1.2  # on A's clock
FLIGHT_SECONDS = 0.6  # after this it leaves the top of A's picture
OFFSET = 0.31  # B started recording this much earlier than A
HIDDEN_IN_B = (1.50, 1.56)  # on A's clock


def film_video(path, camera, clock_shift, hidden=(0.0, 0.0)):
    """Write a 60 fps video of the flight, with claps in its sound."""
    sound_path = path.with_suffix(".wav")
    clap_times = [time + clock_shift for time in CLAP_TIMES]
    write_track(str(sound_path), duration=VIDEO_SECONDS, clap_times=clap_times)
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo"]
    command += ["-pix_fmt", "bgr24", "-s", f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}", "-r", "60"]
    command += ["-i", "-", "-i", str(sound_path), "-c:a", "pcm_s16le"]
    command += ["-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p", str(path)]
    ffmpeg = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert ffmpeg.stdin is not None  # because of PIPE
    for index in range(round(VIDEO_SECONDS * 60)):
        image = np.full((VIDEO_HEIGHT, VIDEO_WIDTH, 3), 40, np.uint8)
        time_seconds = index / 60 - clock_shift
        flight_time = time_seconds - FLIGHT_START
        if (
            0 <= flight_time <= FLIGHT_SECONDS
            and not hidden[0] <= time_seconds < hidden[1]
        ):
            # The last 4 bits of the drawn position are fractions of a pixel
            x, y = (
                round(((value + 0.5) * VIDEO_SCALE - 0.5) * 16)
                for value in pixel_of(camera, lob(flight_time))
            )
            cv2.circle(image, (x, y), 3 * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
        ffmpeg.stdin.write(image.tobytes())
    ffmpeg.stdin.close()
    assert ffmpeg.wait() == 0


def calibration_of(camera):
    """The camera as calibrate_cameras would save it for the small video."""
    intrinsics = camera.intrinsics * VIDEO_SCALE
    intrinsics[:2, 2] = (VIDEO_WIDTH - 1) / 2, (VIDEO_HEIGHT - 1) / 2
    intrinsics[2, 2] = 1
    return {
        "image_size": [VIDEO_WIDTH, VIDEO_HEIGHT],
        "K": intrinsics.tolist(),
        "R": camera.rotation.tolist(),
        "t": camera.translation.tolist(),
    }


# These two run in the worker processes, so they must be plain functions of this module


def load_white_ball_model():
    from ball_tracking import detector  # noqa: F401  makes ball_net importable

    # isort: split
    from ball_net import encode_heatmap

    def run_model(canvases):
        heatmaps = np.zeros((3, 272, 480), np.float32)
        for heatmap, canvas in zip(heatmaps, canvases[1:4]):
            rows, columns = np.nonzero(canvas[0] > 150)
            if len(rows):
                heatmap[:] = encode_heatmap((columns.mean(), rows.mean()))
        return heatmaps

    return run_model


def load_failing_model():
    raise ValueError("the model file is damaged")


def load_model_that_fails_later():
    run_white_ball_model = load_white_ball_model()
    runs = itertools.count()

    def run_model(canvases):
        if next(runs) == 25:  # after 2.5 s, when the first rows are out
            raise ValueError("the model stopped working")
        return run_white_ball_model(canvases)

    return run_model


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    folder = tmp_path_factory.mktemp("recordings")
    film_video(folder / "left.mov", CAMERA_A, 0.0)
    film_video(folder / "right.mov", CAMERA_B, OFFSET, HIDDEN_IN_B)
    calibration = {"a": calibration_of(CAMERA_A), "b": calibration_of(CAMERA_B)}
    (folder / "calibration.json").write_text(json.dumps(calibration))
    return folder


@pytest.fixture
def run_main(recordings, tmp_path, monkeypatch):
    """Run the program in an empty folder. Gives a function that returns the output folder."""
    monkeypatch.chdir(tmp_path)

    def run(*options, load_model=load_white_ball_model, calibrated=True):
        monkeypatch.setattr(
            main, "start_worker", partial(start_worker, load_model=load_model)
        )
        arguments = [str(recordings / "left.mov"), str(recordings / "right.mov")]
        if calibrated:
            arguments += ["--calibration", str(recordings / "calibration.json")]
        main.main([*arguments, *options])
        return tmp_path / "out" / "left_right"

    # Programs that a shell starts in the background ignore Ctrl+C, and that may include pytest.
    # The program also changes this itself.
    previous_handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield run
    signal.signal(signal.SIGINT, previous_handler)
    assert multiprocessing.active_children() == []


def read_json(path):
    return json.loads(path.read_text())


def test_a_known_flight_is_recovered_and_saved(run_main, recordings):
    folder = run_main()
    results = read_json(folder / "ball.json")
    rows = results["rows"]

    assert results["videos"]["a"].endswith("left.mov")
    assert results["videos"]["b"].endswith("right.mov")
    assert results["offset_seconds"] == pytest.approx(OFFSET, abs=0.002)
    assert results["tracking_size"] == {"a": [1920, 1080], "b": [1920, 1080]}
    # One row per frame of A that is kept when 60 fps is reduced to 30
    assert [row["t"] for row in rows] == frame_times(recordings / "left.mov")[::2]

    flight_end = FLIGHT_START + FLIGHT_SECONDS
    in_flight = [
        row for row in rows if FLIGHT_START + 0.05 < row["t"] < flight_end - 0.05
    ]
    assert len(in_flight) >= 14
    for row in in_flight:
        error_m = np.linalg.norm(np.array(row["xyz_m"]) - lob(row["t"] - FLIGHT_START))
        assert error_m < 0.03, row
    statuses = {row["t"]: row["status"] for row in in_flight}
    assert set(statuses.values()) == {"measured", "interpolated"}
    assert all(
        status == "interpolated"
        for time_seconds, status in statuses.items()
        if HIDDEN_IN_B[0] < time_seconds < HIDDEN_IN_B[1]
    )

    # Rows within one frame of the flight may still use the other video's detection
    outside = [
        row
        for row in rows
        if row["t"] < FLIGHT_START - 0.05 or row["t"] > flight_end + 0.05
    ]
    assert outside
    for row in outside:
        assert row["xyz_m"] is row["pixel_a"] is row["pixel_b"] is row["status"] is None

    assert read_json(folder / "ball_xyz.json") == [
        dict(zip("txyz", (row["t"], *row["xyz_m"]))) for row in rows if row["xyz_m"]
    ]


def test_a_given_offset_is_used_instead_of_the_sound(run_main, monkeypatch):
    def unexpected_search(*files):
        raise AssertionError("the sound was compared")

    monkeypatch.setattr(main, "find_offset_files", unexpected_search)
    folder = run_main("--offset", "-0.25")
    assert read_json(folder / "ball.json")["offset_seconds"] == -0.25


def test_ctrl_c_saves_the_rows_so_far(run_main, monkeypatch):
    track_streams = main.track_streams

    def interrupted_track_streams(*arguments):
        for count, row in enumerate(track_streams(*arguments)):
            if count == 45:
                signal.raise_signal(signal.SIGINT)
            yield row

    monkeypatch.setattr(main, "track_streams", interrupted_track_streams)
    folder = run_main()
    assert len(read_json(folder / "ball.json")["rows"]) == 45
    assert (folder / "ball_xyz.json").is_file()
    player = Replay(folder)
    player.go_to(44)
    assert player.draw()[:, 800:].any()


def test_ctrl_c_while_stopping_does_not_lose_the_rows(run_main, monkeypatch):
    stop_worker = main.stop_worker

    def interrupted_stop_worker(process):
        signal.raise_signal(signal.SIGINT)
        stop_worker(process)

    monkeypatch.setattr(main, "stop_worker", interrupted_stop_worker)
    folder = run_main()
    assert len(read_json(folder / "ball.json")["rows"]) == 90


def test_the_display_gets_every_row_and_quitting_it_saves_the_rows_so_far(
    run_main, monkeypatch
):
    shown_rows, views = [], []

    class DisplayWithoutWindow(Display):
        def show_row(self, row):
            shown_rows.append(row)
            view = self.draw_row(row)
            assert view.shape == (720, 1440, 3)
            # Both videos have a frame at this moment, so neither view is black
            assert view[10, 810].any() and view[370, 810].any()
            views.append(view)
            return len(shown_rows) < 50

        def close(self):
            pass

    monkeypatch.setattr(main, "Display", DisplayWithoutWindow)
    folder = run_main("--display")
    assert len(shown_rows) == 50
    assert len(read_json(folder / "ball.json")["rows"]) == 50

    # The replay shows the same, also after a jump. The text below the court is left out,
    # because only the replay shows the time there.
    player = Replay(folder)
    for index in (0, 49, 35, 36):
        player.go_to(index)
        difference = cv2.absdiff(player.draw(), views[index])
        assert not difference[:660, :800].any()
        assert difference[:, 800:].mean() < 3  # the saved frames are compressed


def test_a_failing_worker_stops_the_program_with_its_error(run_main, tmp_path):
    with pytest.raises(SystemExit, match="the model file is damaged"):
        run_main(load_model=load_failing_model)
    assert not (tmp_path / "out").exists()


def test_a_worker_that_fails_later_does_not_leave_partial_results(
    run_main, tmp_path, monkeypatch
):
    track_streams = main.track_streams
    rows = []

    def recorded_track_streams(*arguments):
        for row in track_streams(*arguments):
            rows.append(row)
            yield row

    monkeypatch.setattr(main, "track_streams", recorded_track_streams)
    with pytest.raises(SystemExit, match="the model stopped working"):
        run_main(load_model=load_model_that_fails_later)
    assert rows
    assert not (tmp_path / "out").exists()


def test_a_failed_run_keeps_the_files_of_the_previous_one(run_main):
    folder = run_main()
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert {"ball.json", "frames_a.mp4", "frames_b.mp4"} <= before.keys()
    with pytest.raises(SystemExit, match="the model stopped working"):
        run_main(load_model=load_model_that_fails_later)
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_a_failure_while_saving_keeps_the_rows_but_not_the_old_frames(
    run_main, monkeypatch
):
    run_main()

    def failing_move(source, target):
        raise OSError("the disk is full")

    monkeypatch.setattr(main.shutil, "move", failing_move)
    with pytest.raises(OSError, match="the disk is full"):
        run_main("--offset", "-0.25")
    folder = Path("out/left_right")
    assert read_json(folder / "ball.json")["offset_seconds"] == -0.25
    with pytest.raises(RuntimeError, match="could not read"):
        Replay(folder)


def test_a_second_video_without_frames_is_refused(run_main, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "track_ball", lambda *_: [BallRow(0.0)])
    with pytest.raises(SystemExit, match="right.mov has no frames"):
        run_main()
    assert not (tmp_path / "out").exists()


def test_the_court_is_calibrated_when_no_calibration_is_given(
    run_main, recordings, monkeypatch
):
    def fake_calibration(arguments):
        video_a, video_b, option, path = arguments
        assert video_a.endswith("left.mov") and video_b.endswith("right.mov")
        assert option == "--out"
        main.save_json(path, read_json(recordings / "calibration.json"))

    monkeypatch.setattr(main.calibrate_cameras, "main", fake_calibration)
    folder = run_main(calibrated=False)
    assert (folder / "calibration.json").is_file()
    assert read_json(folder / "ball_xyz.json")


def test_an_unfinished_calibration_is_refused(recordings, tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"a": calibration_of(CAMERA_A)}))
    with pytest.raises(SystemExit, match="no calibration for camera B"):
        main.load_calibration(path, {}, tmp_path)
