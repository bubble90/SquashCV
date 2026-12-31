# SquashCV

SquashCV tracks a squash ball in 3D. You record the same court with two fixed cameras. The program
finds the ball in both videos and works out where it was on the court, in metres.

It works on saved recordings, not on a live camera feed.

## Main features

- **3D ball position** from two videos.
- **Automatic sync.** The two recordings are lined up by their sound, so you do not need a clap.
- **Camera calibration by clicking** known court points in a window. A saved calibration can be
  reused.
- **Gap filling.** Gaps of up to 1 second are estimated and marked as `interpolated`.
- **Live view (optional):** a 3D court next to both videos.
- **Replay** of an earlier run, with pause, a slider and frame stepping.
- **Tools** to label the ball by hand and score the ball models against those labels.

## Prerequisites

| Need | Notes |
| --- | --- |
| macOS | Developed and tested on an Apple Silicon Mac. See [Other systems](#other-systems). |
| [uv](https://docs.astral.sh/uv/) | Installs the Python packages. |
| Python 3.14 or newer | `uv` can install it for you. |
| [FFmpeg](https://ffmpeg.org/) | Both `ffmpeg` and `ffprobe` must be on your `PATH`. Tested with 9.0.2. |
| [Git LFS](https://git-lfs.com/) | The model files are stored with it. |
| A desktop session | The calibration, display, replay and labelling tools open windows. |

With [Homebrew](https://brew.sh/):

```sh
brew install uv ffmpeg git-lfs
git lfs install
```

## Installation

```sh
git clone https://github.com/bubble90/SquashCV.git
cd SquashCV
git lfs pull
uv sync --locked
```

`git lfs pull` downloads the models. To download only the model that tracking and the tests use:

```sh
git lfs pull --include "squashkit/ball-v2*"
```

The evaluation tool needs all the models.

## Record your videos

No recordings come with the repository, so you need two of your own.

- Use two cameras that do not move, placed well apart.
- Both should see the floor lines and the front wall.
- Keep audio on in both. It is required, even if you set the time offset yourself.
- Start both within about a minute of each other.
- Do not move a camera after filming. The calibration depends on its position.
- Avoid ultra-wide lenses. Lens distortion is not corrected.

## Run it

Camera A is the first video and camera B is the second.

```sh
uv run main.py a.mov b.mov --display
```

The program:

1. Finds the time offset between the videos from their sound.
2. Asks you to click the court points for each camera (see [Calibration](#calibration)).
3. Tracks the ball. With `--display`, press **Q** to stop early and save. **Ctrl+C** also works.
4. Saves the results to `out/a_b/` (named after the two video files).

To reuse the calibration on a later run, as long as neither camera has moved:

```sh
uv run main.py a.mov b.mov --calibration out/a_b/calibration.json
```

To replay an earlier run without tracking again (use the same two file names):

```sh
uv run main.py a.mov b.mov --replay
```

Replay keys: **Space** pauses, **left/right arrows** move 1 second, **A/D** move 1 frame and **Q**
quits.

## Configuration

There is no configuration file, and no environment variables or API keys are needed.

| Option | What it does |
| --- | --- |
| `--display` | Show the tracking while it runs. Off by default. |
| `--calibration FILE` | Reuse a saved calibration instead of clicking the points again. |
| `--offset SECONDS` | Seconds that B started recording before A (negative if A started first). Skips finding it from the sound. |
| `--replay` | Replay the last run of these two videos. |

Detection thresholds and other limits are named constants near the top of the files in
[`ball_tracking/`](ball_tracking/).

### Calibration

For each camera, a window asks for 17 points: the T, then 8 on each side of the court. **Left and
right are as seen by a player facing the front wall.**

- **Click** to mark a point. A magnifier and a court diagram help you.
- **S** skips a point that is out of view. **U** undoes. **Q** cancels.
- **Enter** accepts when all points are done.

Label points on both the floor and the front wall. If the result does not fit your clicks, the
program stops with an error. Check the `calibration_a.jpg` or `calibration_b.jpg` image saved next
to the calibration file.

You can also calibrate on its own. This is how to change the tin height (default 0.48 m, 0.43 m on
pro courts) or choose a moment other than the first frame:

```sh
uv run camera_setup/calibrate_cameras.py a.mov b.mov --tin-height 0.43 --time 5 \
    --out out/calibration.json
uv run main.py a.mov b.mov --calibration out/calibration.json
```

### Time offset

To check the offset without tracking:

```sh
uv run camera_setup/clap_offset.py a.mov b.mov
```

## Output

| File in `out/<a>_<b>/` | Contents |
| --- | --- |
| `ball_xyz.json` | `t`, `x`, `y`, `z` for every frame that has a position. |
| `ball.json` | Video paths, offset, and every frame: time, 3D position, pixel in each video and status (`measured`, `interpolated` or `null`). |
| `frames_a.mp4`, `frames_b.mp4` | Small copies of the frames, used by replay. |
| `calibration.json`, `calibration_a.jpg`, `calibration_b.jpg` | Written when the run does its own calibration. |

- `t` is in seconds, on camera A's clock (counted from the start of its audio).
- `x`, `y`, `z` are in metres from the back-left floor corner. `x` points to the right wall, `y` to
  the front wall and `z` up.
- Pixel positions refer to a frame whose longer side is 1920 pixels.

Running the same two files again replaces the earlier results.

## Test it

```sh
uv run pytest
```

The GitHub workflow ([`checks.yml`](.github/workflows/checks.yml)) runs these on macOS:

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest
```

## Label and score the ball (optional)

Label the ball by hand in sampled frames of one segment:

```sh
uv run python -m ball_tracking.label_ball recordings/clip.mov --start 10 --seconds 52
```

Then score the models on the same segment:

```sh
uv run python -m ball_tracking.evaluate_ball recordings/clip.mov --start 10 --seconds 52
```

Labels are saved in `ball_tracking/data/<video name>/`. Decoded frames and predictions are cached in
`out/ball_eval/`.

## Project layout

```
SquashCV/
├── main.py                     # The program you run
├── ball_tracking/
│   ├── timed_frames.py         # Reads video frames with their real timestamps
│   ├── detector.py             # Finds the ball in each frame
│   ├── detections.py           # What the detector reports for a frame
│   ├── worker.py               # Tracks one video in its own process
│   ├── geometry.py             # Camera maths and triangulation
│   ├── matcher.py              # Pairs detections from the two videos
│   ├── tracker.py              # Chooses the ball's path and fills gaps
│   ├── path_filling.py         # Maths for filling a gap
│   ├── display.py              # Live view window
│   ├── replay.py               # Saves and replays a run
│   ├── label_ball.py           # Tool to label the ball by hand
│   ├── evaluate_ball.py        # Tool to score the models on the labels
│   ├── evaluation.py           # Scoring helpers
│   ├── frames.py               # Frame loading for the labelling and scoring tools
│   └── data/                   # Hand-made ball labels
├── camera_setup/
│   ├── calibrate_cameras.py    # Camera calibration from clicked court points
│   └── clap_offset.py          # Time offset between videos, from their sound
├── squashkit/                  # Third-party models and code (do not edit)
├── tests/                      # Tests
├── .github/workflows/
│   └── checks.yml              # Lint, format, type and test checks
├── pyproject.toml              # Python packages and tool settings
├── uv.lock                     # Exact package versions
└── LICENSE                     # MIT licence
```

Running the programs also creates `out/` for results. The `recordings/` folder used in the examples
is for your own videos. Git ignores both.

## Limits

- **3D accuracy has not been measured.** There is no recording with known ball positions to compare
  against.
- The tracking limits were chosen using one recording and may not suit every court or camera setup.
- Recordings above 30 fps are reduced to about 30 fps, the rate the ball model was made for.
- Processing is not guaranteed to keep up with real time.

## Other systems

Linux has not been tested. The code falls back to ONNX Runtime and CPU video decoding when Core ML
or the Mac's video chip cannot be used, which is slower. Windows is unlikely to work, because frame
reading relies on `/dev/fd`.

## Licence

The code in this project is released under the [MIT licence](LICENSE). This does not cover
`squashkit/`, which has its own licence.

## Third-party code

The [`squashkit/`](squashkit/) folder is SquashKit by The RallyIQ Authors, under the
[Apache 2.0 licence](squashkit/LICENSE). See its [NOTICE](squashkit/NOTICE).
