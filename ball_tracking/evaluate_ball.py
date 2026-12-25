"""Score the single ball networks against the full SquashKit pipeline on hand labels.

uv run python -m ball_tracking.evaluate_ball recordings/clip.mov --start 10 --seconds 52

Model outputs are computed once over the whole segment, so path linking has the
same context it has in `analyze.py`, and cached for later scoring runs. Without
labels this only fills the cache.
"""

import argparse
import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2 as cv

from ball_tracking.evaluation import Label, above, save_json, score
from ball_tracking.frames import PROJECT, evaluation_folder, load_frames

# Published thresholds: ball_net.THRESHOLD, ball-v2 config.json and fusion-ball.npz.
METHODS = {"ball-v01 alone": 0.5, "ball-v2 alone": 0.5, "ranker top guess": 0.25}
LINKED = "full pipeline"
TOLERANCES = (5, 15)
SWEEP = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def predict(files: list[Path]) -> dict[str, list]:
    """One pass of the SquashKit ball pipeline, keeping what each stage saw.

    The single-network results come from the same forward passes the pipeline
    uses, on the normal (not colour-inverted) frames.
    """
    from pipeline.camera import shots
    from pipeline.fusion import Fusion
    from pipeline.trajectory import link

    detector = Fusion()
    run_networks = detector.net
    seen: dict[str, Any] = {}

    def recording_networks(window: list[Any]) -> Any:
        seen["maps"] = run_networks(window)
        return seen["maps"]

    # Replaces a method of SquashKit, to see what it gives
    detector.net = recording_networks  # ty: ignore[invalid-assignment]
    result: dict[str, list] = {name: [None] * len(files) for name in (*METHODS, LINKED)}
    for first, end, _, _ in shots(files, ball_only=True):
        window, centres, sequence = [], [], []
        for i in range(first, end):
            window = [*window[-4:], cv.imread(str(files[i]))]
            if len(window) < 5:
                continue
            centre = i - 2
            candidates = detector.ranked(window)
            normal = seen["maps"][0]
            result["ball-v01 alone"][centre] = normal.fast[0] if normal.fast else None
            result["ball-v2 alone"][centre] = normal.now[0] if normal.now else None
            if candidates:
                best = candidates[0]
                result["ranker top guess"][centre] = [*best.pixel, best.score]
            centres.append(centre)
            sequence.append(candidates)
            if len(centres) % 200 == 0:
                print(f"  {centre} of {len(files)} frames", flush=True)
        if centres:
            for centre, ball in zip(centres, link(sequence), strict=True):
                result[LINKED][centre] = ball and ball["pixel"]
    return result


def report(predictions: Mapping[str, list], labels: Mapping[str, Label]) -> None:
    """Print accuracy at each tolerance, at published and best-case thresholds."""
    for tolerance in TOLERANCES:
        print(f"\nWithin {tolerance} px at 1920 px width")
        print(f"{'method':<32}{'found':>12}{'wrong':>7}{'missed':>8}{'false':>10}")
        rows = [
            (name, above(predictions[name], threshold))
            for name, threshold in METHODS.items()
        ]
        # Also pick each single method's threshold on these same labels, so the
        # pipeline is not flattered by a poor default. "Best" means the most
        # hits minus wrong and false positions, not the most balls found.
        for name, default_threshold in METHODS.items():

            def net_hits(
                threshold: float, name: str = name, tolerance: float = tolerance
            ) -> int:
                counts = score(labels, above(predictions[name], threshold), tolerance)
                return counts["hit"] - counts["wrong"] - counts["false"]

            best = max((default_threshold, *SWEEP), key=net_hits)
            rows.append((f"{name} (best: {best})", above(predictions[name], best)))
        rows.append((LINKED, predictions[LINKED]))
        for name, positions in rows:
            c = score(labels, positions, tolerance)
            found = f"{c['hit']}/{c['visible']}"
            false = f"{c['false']}/{c['empty']}"
            print(f"{name:<32}{found:>12}{c['wrong']:>7}{c['missed']:>8}{false:>10}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, required=True)
    args = parser.parse_args()
    segment = {"start_s": args.start, "seconds": args.seconds}
    # Check the labels first: a wrong segment must not cost a model run.
    labels_path = evaluation_folder(args.video) / "labels.json"
    labelled = json.loads(labels_path.read_text()) if labels_path.exists() else None
    if labelled and labelled["segment"] != segment:
        parser.error(f"Labels are for {labelled['segment']}, not {segment}")
    cache = PROJECT / "out" / "ball_eval" / f"{args.video.stem}_predictions.json"
    cached = json.loads(cache.read_text()) if cache.exists() else None
    if cached is None or cached["segment"] != segment:
        files = load_frames(args.video, args.start, args.seconds)
        began = time.perf_counter()
        cached = {"segment": segment, "methods": predict(files)}
        print(f"Ran {len(files)} frames in {time.perf_counter() - began:.0f} s")
        save_json(cache, cached)
    if labelled is None:
        print(f"Predictions cached. Label frames first: no {labels_path}")
        return
    report(cached["methods"], labelled["labels"])


if __name__ == "__main__":
    main()
