"""
Track a squash ball in 3D from two recordings of the same court.

Usage: uv run main.py <video A> <video B> [--display] [--calibration out/calibration.json]
       [--offset 28.62]
       uv run main.py <video A> <video B> --replay

Each video is tracked in its own process. This process matches the two by time, computes the 3D
positions and writes them to out/<video A>_<video B>/.
"""

import argparse
import json
import shutil
import signal
import sys
import tempfile
from collections.abc import Iterator
from multiprocessing import Process
from multiprocessing.queues import Queue
from pathlib import Path
from typing import Any

from ball_tracking.detections import FrameDetections, confident_pixel
from ball_tracking.display import Display
from ball_tracking.evaluation import save_json
from ball_tracking.geometry import Camera, scaled_camera
from ball_tracking.replay import FrameRecorder, Replay, frames_path
from ball_tracking.timed_frames import tracking_size
from ball_tracking.tracker import BallRow, track_streams
from ball_tracking.worker import read_results, start_worker, stop_worker
from camera_setup import calibrate_cameras
from camera_setup.clap_offset import find_offset_files


def main(argv: list[str] | None = None) -> None:
    """
    Run the whole program.

    Arguments:
    argv: (list[str] | None) command line arguments, or None to use sys.argv
    """

    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("a", type=Path, help="video from camera A")
    parser.add_argument("b", type=Path, help="video from camera B")
    parser.add_argument(
        "--display", action="store_true", help="show the tracking while it runs"
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        help="reuse a calibration JSON file instead of clicking the court points",
    )
    parser.add_argument(
        "--offset",
        type=float,
        help="seconds that B started recording before A (negative if A started first), "
        "instead of finding it from the sound",
    )
    parser.add_argument(
        "--replay",
        action="store_true",
        help="replay the last run of these videos instead of tracking them again",
    )
    args = parser.parse_args(argv)
    video_paths = {"a": args.a, "b": args.b}
    output_folder = Path("out") / f"{args.a.stem}_{args.b.stem}"

    if args.replay:
        try:
            Replay(output_folder).run()
        except RuntimeError as error:  # nothing to replay
            sys.exit(f"Error: {error}")
        except KeyboardInterrupt:  # Ctrl+C quits, like Q
            pass
        return

    try:
        offset_seconds = args.offset
        if offset_seconds is None:
            offset_seconds = find_offset_files(args.a, args.b)
        print(f"Offset (B - A): {offset_seconds:+.3f} s")
        calibration = load_calibration(args.calibration, video_paths, output_folder)
        tracking_sizes = {
            video: tracking_size(path) for video, path in video_paths.items()
        }
        cameras = {
            video: scaled_camera(calibration[video], tracking_sizes[video][0])
            for video in video_paths
        }
        # The frames of the previous run stay until this one has succeeded
        with tempfile.TemporaryDirectory() as temporary_folder:
            recorders = {
                video: FrameRecorder(frames_path(Path(temporary_folder), video))
                for video in video_paths
            }
            rows = track_ball(
                video_paths, offset_seconds, cameras, recorders, args.display
            )
            if not rows:
                sys.exit("No frames were processed, so nothing was written")
            if not recorders["b"].frames:
                sys.exit(f"Error: {args.b} has no frames, so nothing was written")
            save_results(
                output_folder,
                video_paths,
                offset_seconds,
                tracking_sizes,
                rows,
                recorders,
            )
    except RuntimeError as error:  # no clear offset, or a worker or FFmpeg failed
        sys.exit(f"Error: {error}")


def load_calibration(
    calibration_path: Path | None, video_paths: dict[str, Path], output_folder: Path
) -> dict[str, Any]:
    """
    Read a saved calibration, or ask the user to click the court points for a new one.

    Arguments:
    calibration_path: (Path | None) saved calibration, or None to make a new one
    video_paths: (dict) "a" and "b" -> video file
    output_folder: (Path) where a new calibration is written

    Return:
    (dict) "a" and "b" -> calibration of that camera
    """

    if calibration_path is None:
        calibration_path = output_folder / "calibration.json"
        calibrate_cameras.main(
            [
                str(video_paths["a"]),
                str(video_paths["b"]),
                "--out",
                str(calibration_path),
            ]
        )
    calibration = json.loads(calibration_path.read_text())
    if "b" not in calibration:
        # Camera A is saved before B is clicked, so B is missing if that was not finished
        sys.exit(f"Error: {calibration_path} has no calibration for camera B")
    return calibration


def track_ball(
    video_paths: dict[str, Path],
    offset_seconds: float,
    cameras: dict[str, Camera],
    recorders: dict[str, FrameRecorder],
    with_display: bool,
) -> list[BallRow]:
    """
    Track both videos and match them. Stops early on Ctrl+C, or on Q in the display.

    Arguments:
    video_paths: (dict) "a" and "b" -> video file
    offset_seconds: (float) time of a sound in B minus its time in A
    cameras: (dict) "a" and "b" -> Camera at tracking resolution
    recorders: (dict) "a" and "b" -> FrameRecorder, which gets every frame and is closed here
    with_display: (bool) show the tracking in a window

    Return:
    (list[BallRow]) one row per tracked frame of video A that was processed
    """

    display = Display() if with_display else None
    workers = []
    rows = []
    try:
        for path in video_paths.values():
            workers.append(start_worker(path))
        detections_a = read_detections(workers[0], "a", 0.0, recorders["a"], display)
        detections_b = read_detections(
            workers[1], "b", -offset_seconds, recorders["b"], display
        )
        for row in track_streams(
            detections_a, detections_b, offset_seconds, cameras["a"], cameras["b"]
        ):
            rows.append(row)
            if display is not None and not display.show_row(row):
                print("Stopped early")
                break
    except KeyboardInterrupt:
        print("Stopped early")
    finally:
        # A second Ctrl+C must not interrupt the cleanup or the saving that follows
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # B's worker may still be running even at the normal end, if its video is longer
        for process, _ in workers:
            stop_worker(process)
        for recorder in recorders.values():
            recorder.close()
        if display is not None:
            display.close()
    return rows


def read_detections(
    worker: tuple[Process, Queue],
    video: str,
    clock_shift: float,
    recorder: FrameRecorder,
    display: Display | None,
) -> Iterator[FrameDetections]:
    """
    Read a worker's results for the tracker, and give the frames to the recorder and the display.

    Arguments:
    worker: (tuple[Process, Queue]) output of start_worker
    video: (str) "a" or "b"
    clock_shift: (float) seconds to add to this video's times to get A's clock
    recorder: (FrameRecorder) saves the frames for the replay
    display: (Display | None) the window, if there is one

    Return:
    (Iterator[FrameDetections]) the detections of every frame, on the video's own clock
    """

    for time_seconds, detections, image in read_results(*worker):
        time_in_a = time_seconds + clock_shift
        pixel = confident_pixel(detections)
        recorder.add(time_in_a, pixel, image)
        if display is not None:
            display.add_frame(video, time_in_a, pixel, image)
        yield FrameDetections(time_seconds, detections)


def save_results(
    output_folder: Path,
    video_paths: dict[str, Path],
    offset_seconds: float,
    tracking_sizes: dict[str, tuple[int, int]],
    rows: list[BallRow],
    recorders: dict[str, FrameRecorder],
) -> None:
    """
    Write ball.json, with everything, ball_xyz.json, with only the 3D positions, and the small
    frames for the replay.

    Arguments:
    output_folder: (Path) folder to write to
    video_paths: (dict) "a" and "b" -> video file
    offset_seconds: (float) time of a sound in B minus its time in A
    tracking_sizes: (dict) "a" and "b" -> width and height of the tracked frames
    rows: (list[BallRow]) output of track_ball
    recorders: (dict) "a" and "b" -> the FrameRecorder that track_ball has filled
    """

    results = {
        "videos": {video: str(path) for video, path in video_paths.items()},
        "offset_seconds": offset_seconds,
        "tracking_size": tracking_sizes,
        "rows": [
            {
                "t": row.time_seconds,
                "xyz_m": row.position_m,
                "pixel_a": row.pixel_a,
                "pixel_b": row.pixel_b,
                "status": row.status,
            }
            for row in rows
        ],
        "frames": {video: recorder.frames for video, recorder in recorders.items()},
    }
    positions = []
    for row in rows:
        if row.position_m is not None:
            x, y, z = row.position_m
            positions.append({"t": row.time_seconds, "x": x, "y": y, "z": z})

    output_folder.mkdir(parents=True, exist_ok=True)
    # In this order, a failure never loses the rows or leaves them with the frames of another run
    for video in recorders:
        frames_path(output_folder, video).unlink(missing_ok=True)
    save_json(output_folder / "ball.json", results)
    save_json(output_folder / "ball_xyz.json", positions)
    for video, recorder in recorders.items():
        shutil.move(recorder.path, frames_path(output_folder, video))
    print(
        f"Wrote {output_folder}: {len(rows)} frames, {len(positions)} with a 3D position"
    )


if __name__ == "__main__":
    main()
