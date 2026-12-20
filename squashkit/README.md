---
license: apache-2.0
pipeline_tag: keypoint-detection
library_name: onnx
tags:
  - squash
  - sports
  - computer-vision
  - ball-tracking
  - player-tracking
  - coreml
  - onnx
  - safetensors
  - rallyiq
  - squashkit
base_model:
  - skahessay/squash-court-keypoint-s
  - skahessay/squash-ball-s
  - timm/mobilenetv4_conv_medium.e500_r256_in1k
  - Xenova/RTMO-t
---

# SquashKit

**Who spent more time closer to the T?** One camera behind the back wall is enough to start measuring it. SquashKit finds the court, places each Player on the floor in metres and tracks the ball in image pixels.

SquashKit is the open-source vision toolkit behind RallyIQ. Version 0.2.0 adds `analyze.py`, one command that works on club courts, phone recordings and professional broadcasts on glass courts, with a black or a white ball. On eleven sources held out from all model fitting it finds 137 of 153 labelled balls where v0.1.1 found 64, reports none in the wrong place, and places 363 of 417 Players where v0.1.1 placed 273. On professional glass courts the ball goes from 0 of 63 to 62 of 63. The Replay runner from v0.1.1 and its seven networks are unchanged and still here.

## New in v0.2.0: one command for any court

```sh
python analyze.py match.mp4 --start 25 --seconds 8 --out rally.json
python summary.py rally.json
```

There are no modes to choose and no background frame to supply. For each clip the runner does the following.

- It splits the clip at camera cuts and calibrates every rear view separately. Close phone views with the back corners out of frame are fitted from the floor lines, and a panning phone is recalibrated frame by frame. As a last resort for a fixed view it takes the court network's own fit, if a plausible camera position explains it.
- It finds both Players with the [RTMO-t](https://huggingface.co/Xenova/RTMO-t) pose model and decides their identities over the whole shot from movement and clothing colour.
- It finds a black or a white ball. The two existing ball networks run on each frame and on its colour-inverted copy, where a white ball on dark glass looks like a dark ball on a light wall. A small learned ranker scores the candidates and the best path is linked through each continuous view.
- A video that is not landscape 16:9, or a clip where no court is found in any view, gets ball positions only. In a clip where some views have a court, the views without one are left empty.

The output has the same Player and ball fields as Replay, so `summary.py` and `replay.html` read it. Choose 0.2 to 120 seconds per run.

### Measured on footage not used to fit any model

Eleven sources were collected after the first design was frozen: three professional glass courts, three club courts with fixed cameras and five phone recordings, three of them portrait. One frame per second was labelled by eye without running any model. No model or threshold was fitted to this set. v0.1.1 ran as its card describes, with `from_video.py`, a background from the 22 seconds before each excerpt, and `--ball-only` where Court Lock failed. It cannot read portrait video, so the 16 labelled balls in the two portrait clips count as missed for it.

| Ball within 15 px at 1920 px width | v0.1.1 Replay | v0.2.0 |
| --- | ---: | ---: |
| Professional glass courts: El Gouna, Doha, New York | 0 / 63 | 62 / 63 |
| Club cameras: Bermuda, Rotterdam, Whyalla | 42 / 47 | 42 / 47 |
| Phones: two landscape and two portrait recordings | 22 / 43 | 33 / 43 |
| All labelled balls | 64 / 153 | 137 / 153 |
| Wrong position reported | 7 | 0 |
| Ball reported on 32 frames labelled as having none | 3 | 1 |

| Players with the right identity within 60 px | v0.1.1 Replay | v0.2.0 |
| --- | ---: | ---: |
| Professional glass courts: Doha, New York | 72 / 123 | 116 / 123 |
| Club cameras: Bermuda, Rotterdam | 89 / 93 | 90 / 93 |
| Phone on a tripod, both Players in white shirts and black shorts | 56 / 64 | 57 / 64 |
| Handheld phone (Katowice) and wide-angle club camera (Whyalla), last-resort court fit | 56 / 107 | 100 / 107 |
| El Gouna, where neither version found a court | 0 / 30 | 0 / 30 |
| All labelled Player positions | 273 / 417 | 363 / 417 |

v0.2.0 finds more than twice as many balls as v0.1.1 and reports none in the wrong place. The gain is largest on professional glass courts, where v0.1.1 found no white balls and placed Players on 72 of 123 labels. v0.2.0 finds 62 of 63 balls there and places 116 of 123 Players. On club cameras, where v0.1.1 already worked, v0.2.0 matches it at this tolerance. On phones it finds half as many balls again and reads portrait video, which v0.1.1 cannot.

How the scores were made:

- Labels cover frames where a careful viewer could place the ball or the Player: one frame per second from 18 rallies and four stretches between rallies.
- v0.2.0 is the third version scored on this set. The first found 137 of 153 balls and 259 of 417 Player positions. The changes since then fixed courts that were not found and identities that swapped. Each was designed and checked on separate development footage. The last-resort court fit was added for the Katowice and Whyalla views, and that row is where it shows. The rule for accepting it was written down before scoring.
- At 5 px, the tolerance of the v0.1 tables below, the totals are 64 and 131 of 153, and v0.1.1 leads on club cameras, 42 against 38 of 47.
- Player scores test image positions. Court fits in metres are covered under Limits.

### Limits

- **Last-resort court fits are approximate.** `shots[].method` says how each view was calibrated. Most methods confirm the fit against the painted lines. `court-lock` is the court network's own fit, kept when a plausible camera position explains it, and it is not checked against the lines. On the test set it supplied the court for the handheld phone (Katowice) and the wide-angle club camera above the back wall (Whyalla). Its worst line was 46 px off the paint at 1280 px width (3.6%), in a corner of the wide-angle view. A separate AI model rated 15 sampled overlays, shuffled with four development controls, and called all 15 roughly right. No person checked them and the error in metres was not measured.
- **No court on some views.** El Gouna, a professional glass court filmed at night, got none from either version. Across 76 development views the calibration was right on 65, slightly off on three, one of them a `court-lock` fit, found nothing on eight and was never plainly wrong. Dark glass floors with strong reflections, stadium wide shots, floor-level or fisheye cameras and side views are the usual failures.
- **Ball between rallies.** In three stretches between rallies with no ball in view, 80 of 900 frames had a ball position.
- **Matching kit.** With both Players in white shirts and black shorts, three labelled pairs were swapped.
- **Phones.** v0.2.0 finds 33 of 43 balls on phone recordings, against 62 of 63 on broadcasts. Portrait video gets ball positions only.
- **Speed.** The eleven sources took three to five times their length on an Apple-silicon laptop, depending on what else it was running, where ONNX Runtime uses Core ML for the ball networks. Other machines use the CPU and are slower.
- Ball scores rank candidates. They are not probabilities.

## Reproduce the demo in seconds

Download [demo.json](demo.json) and [summary.py](summary.py) into one folder. The example contains ten seconds of model output, with no video or personal identifiers. Only Python is needed for this step.

```sh
python3 summary.py demo.json --gap-cm 0
```

In this excerpt, both Players were measured on 264 of 300 frames. Each was closer to the T for **132 frames, or 4.4 seconds**. The clocks pause when either position is missing. The clocks compare distances. They do not determine who won the Rally. Run without the flag to group gaps of 20 cm or less separately. Download [replay.html](replay.html), open it locally and select **Open Replay JSON** to explore the same measurements.

## Pick a workflow

| Goal | What to use |
| --- | --- |
| Analyze any Recording locally, club or broadcast | **`analyze.py`**, new in v0.2.0. It needs no background and handles camera cuts, glass courts and white balls. |
| Reproduce the v0.1.1 measurements on a fixed club camera | **SquashKit Replay** combines all seven ONNX networks, a learned decision rule and motion on both sides of a frame. Use `from_video.py` below. |
| Build a live overlay | **SquashKit Live** in the RallyIQ Web preview uses `court.onnx` with [court-config.json](court-config.json), `player.onnx` and optionally `ball-v01.onnx`. It estimates positions from the current frame and an earlier background. The ball detector needs a three-frame window. The browser skips frames under load. |
| Build a native client | Use the matching Core ML packages or [the zipped Court Lock package](CourtKeypointModel.mlpackage.zip). |
| Experiment with training | The `pytorch` folder contains definitions and safetensors for the Player anchor and five-frame ball network. |

The browser preview shows Player positions, T-Distance, an overhead court and Coverage. Analysis stays on the device. The measurements under “What changed in v0.1” apply to the offline Replay pipeline. The lighter Live path has separate performance and accuracy characteristics.

## Try a Recording

Use a landscape view from behind the court with two Players and visible floor markings. Install FFmpeg separately for the video commands. The example uses Python 3.12 and a POSIX shell.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install huggingface_hub
hf download skahessay/squashkit --revision v0.2.0 --local-dir squashkit
cd squashkit
python -m pip install -r requirements.txt
python analyze.py ../match.mov --start 25 --seconds 8 --out rally.json
python summary.py rally.json
```

`analyze.py` writes a new file and will not replace an existing one. To run the earlier Replay pipeline instead, use `python from_video.py ../match.mov --start 25 --seconds 8 --out replay.json`. The notes below apply to Replay.

Open [replay.html](replay.html) from the downloaded folder in a browser. Try the two built-in examples or choose **Open Replay JSON** and select `rally.json`. The viewer charts Player movement. For ball measurements, read the JSON directly.

- For Replay, choose a segment between 0.2 and 60 seconds with at least three seconds of the same view beforehand. For best results allow 22 seconds. The runner builds a median background from earlier frames and resamples the chosen segment to 30 fps at a width of 1920 pixels.
- For a solo drill, use `--ball-only`. This also works if Court Lock fails. On a camera cut, start a new segment with its own background.
- Already have frames? Run `python replay.py frames --background earlier.png --fps 30 --out rally.json`. Supply at least five equal-size landscape JPEGs or PNGs in chronological filename order. Use a background from the same view.
- After downloading the files and installing dependencies, inference and the viewer run offline. The examples contain coordinate sequences only. The release includes no Recordings, photographs or personal identifiers.

## Read the output

```python
import json
from pathlib import Path

rally = json.loads(Path("rally.json").read_text())
for frame in rally["frames"]:
    t = frame.get("source_time_s", frame["time_s"])
    distances = {p["slot"]: round(p["distance_to_t_m"], 2) for p in frame["players"]}
    ball = frame["ball"]
    print(t, distances, ball["pixel"] if ball else None)
```

| Output | Meaning |
| --- | --- |
| `court_to_pixel` | A 3 × 3 projective transform from floor metres to image pixels. The court origin is the front-left corner looking at the front wall. The T is at (3.2, 5.465) metres. |
| `shots` | From `analyze.py` only. One entry per continuous camera view with its first and last frame, its own `court_to_pixel` and the `method` that calibrated it. A `court-lock` fit was not checked against the painted lines. In a panning view, frames where the court is lost have no ball and no Players. The top-level transform is null when a clip has more than one view. A panning phone has a transform on each frame instead. |
| `frames[].players` | Zero to two measurements. Each has a clip-local slot, foot position in pixels, floor point in metres, confidence and T-Distance. Assign You once when the Players are separated. |
| `frames[].ball` | An image point and decision score, or null. From `analyze.py`, a position marked `filled` with score 0 was interpolated across a short gap in the linked path, not detected. The origin is the upper left of the decoded frame. The width and height in the JSON describe that frame. A ball in flight cannot be mapped to 3D using the floor transform. |

The first and last two frames of each view lack a complete ball window. Missing measurements remain gaps. Scores are uncalibrated. By default the summary reports differences of 20 cm or less separately.

## What changed in v0.1

The original [three-frame ball model](https://huggingface.co/skahessay/squash-ball-s) can lose a ball rolling along the floor. Replay also checks five frames, inspects local pixels against an earlier background and tests whether neighbouring measurements support each candidate. [Court Lock](https://huggingface.co/skahessay/squash-court-keypoint-s) turns foot positions into metres. Two Player detectors combine torso and foot evidence with background differences. Motion and clothing help maintain the two slots through crossings.

### Ball localization

A hit is within five pixels at 1080p-equivalent scale. Each row uses the same labelled frames for both systems. The baseline is the published three-frame model at a peak threshold of 0.5. Replay uses the full pipeline.

| Development check | Original ball v0.1 | Replay |
| --- | ---: | ---: |
| Four slow rolls across three courts | 29 / 101 | 101 / 101 |
| Wall rebound | 16 / 16 | 16 / 16 |
| Visible ball on a court excluded from ball training | 30 / 42 | 40 / 42 |
| False detections on that court, absent or obscured ball | 5 / 67 | 3 / 67 |
| Visible ball on familiar courts | 47 / 50 | 48 / 50 |
| False detections on familiar courts | 1 / 24 | 1 / 24 |

The four rolls include two from the same court, with 0/48 hits for the original model and 48/48 for Replay. Consecutive frames are correlated. The 183-frame benchmark uses independent windows, with prior tracking state reset. The roll and rebound checks use continuous windows. These results informed model selection, including the comparison on the excluded court. On a separate solo drill, the original model found 38 of 47 visible centres and Replay found 39. Most errors occurred near hand release or racquet contact.

### Player positions

A frame passes only if **both** Players are within 0.5 m of their reference positions with correct identities. Missing positions fail. One separated pair maps the anonymous slots to reference identities for scoring. The tracker receives no reference Player positions. This comparison uses a fixed court projection and an earlier background for each sequence.

| Check | Earlier Player tracker | Replay |
| --- | ---: | ---: |
| Six development sequences | 882 / 1,112 | 996 / 1,112 |
| Additional court A | 12 / 22 | 14 / 22 |
| Additional court B | 8 / 10 | 8 / 10 |

The additional checks are small, visually labelled samples. Glass hardware and signs make some stances impossible to judge. On the six development sequences, Replay correctly identified the closer Player on 953 of 960 frames where both positions were measured and the reference T-Distances differed by more than 20 cm. This conditional comparison excludes missing pairs.

## Models and code

Each name below has an ONNX file and a matching Core ML package. Use the preprocessing and decoding in the reference code. A single heatmap model will not reproduce the complete Replay scores.

| Component | Input and role | Reference |
| --- | --- | --- |
| `court` | 480 × 480 RGB, ten landmark heatmaps plus floor-line refinement | [Court Lock](predict.py) |
| `player` | 320 × 192 RGB and background difference, footpoint heatmap | [Player detectors](player_inference.py) |
| `player-anchor` | 512 × 288 RGB, torso and shoe localization, offsets and box sizes | [Association](combined_replay.py) |
| `ball-v01`, `ball-proposals` | Three 960 × 544 RGB frames per window, fast and slow candidates | [Ball runner](ball_replay.py) |
| `ball-v2` | Five 960 × 544 RGB frames, heatmaps for the middle three frames | [Motion network](pytorch/ball-v2/ball_net_v2.py) |
| `ball-verifier` | Four 24 × 24 grayscale patches from three adjacent frames and a background | [Decision rule](ball_decision.py) and [coefficients](decision.json) |

The v0.2.0 pipeline in the [pipeline](pipeline) folder reuses `court`, `ball-v01` and `ball-v2` and adds two files. `rtmo-t.onnx` is the unmodified RTMO-t pose model from MMPose, ONNX only. `pipeline/fusion-ball.npz` holds the candidate ranker, 96 small decision trees stored as plain arrays.

[Tensor specifications](tensors.json) list ONNX graph inputs and outputs. Core ML may expose individual image inputs. Inspect the package input descriptions before connecting an app. For PyTorch, install `torch`, `timm` and `safetensors`, then run this from the download directory.

```python
import sys
from safetensors.torch import load_file

sys.path[:0] = ["pytorch/ball-v2", "pytorch/player-anchor"]
import ball_net_v2, player_net

motion = ball_net_v2.build_model().eval()
motion.load_state_dict(load_file("pytorch/ball-v2/model.safetensors"))
anchor = player_net.build_model(pretrained=False).eval()
anchor.load_state_dict(load_file("pytorch/player-anchor/model.safetensors"))
```

## Training and limits

- The motion network uses simulated ball motion and reviewed real windows. Its training pool includes backgrounds from 13 permitted Recordings. Nine supplied mined proposals. Fitting the final candidate classifier used 54 reviewed training frames, with 54 positive and 631 negative candidates.
- The Player anchor fine-tunes the [timm MobileNetV4 Conv Medium backbone](https://huggingface.co/timm/mobilenetv4_conv_medium.e500_r256_in1k) with new squash-specific heads. Short training sequences have pose-derived targets, with simulated glass seams, hardware and occlusion. A separate background-aware footpoint detector uses manually labelled positions. Slot assignment is local to a sequence and uses movement and clothing. No facial identification is performed.
- The v0.2.0 candidate ranker was fitted on 112 reviewed five-frame windows from seven court groups: four from the author's own phone Recordings at club courts, which also supplied training data for the v0.1 ball networks, and three from public professional broadcasts, with 50 black and 38 white ball centres against 10,370 other candidates. The linking, calibration checks and Player identity rules were designed on separate development footage with held-out courts, then scored on the independent set above, as described there. RTMO-t was not retrained.
- A camera shift, people outside the court, reflections, hidden feet or a third Player can cause missed positions, false detections or identity switches. Use footage you have permission to process. Inspect the measurements before making coaching decisions.
- On a Mac, the ONNX ball runner matched the research implementation’s detection decisions on 300 scored frames. A 40-frame comparison of the Player anchor found 75 decoded points in both ONNX and Core ML, with a maximum nearest-point difference of 0.27 px. Sustained iPhone performance and end-to-end Core ML accuracy have not been measured.

The software and model files are distributed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for attribution and [SHA256SUMS](SHA256SUMS) for integrity checks.
