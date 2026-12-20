"""Offline two-detector Player measurements. Requires an earlier background and a Court Lock."""

import json
import math
from itertools import permutations
from pathlib import Path

import numpy as np
from PIL import Image

from player_inference import PlayerDetectors, describe_clothing, resize

HERE = Path(__file__).resolve().parent


def project(h, point):
    xyw = h @ [*point, 1.0]
    return xyw[:2] / xyw[2]


def candidates(detections, inverse):
    """Pair overlapping response peaks before spending either of the two Player slots."""
    anchor = [p for p in detections["anchor"] if p[2] >= 0.20]
    feet = detections["feet"]
    anchor_m = [project(inverse, p[:2]) for p in anchor]
    feet_m = [project(inverse, p[:2]) for p in feet]
    pairs = sorted(
        (math.dist(a, f), i, j)
        for i, a in enumerate(anchor_m)
        for j, f in enumerate(feet_m)
    )
    matched_anchor = set()
    matched_feet = set()
    result = []
    for distance, i, j in pairs:
        if i in matched_anchor or j in matched_feet or distance > 0.85:
            continue
        matched_anchor.add(i)
        matched_feet.add(j)
        a, f = anchor[i], feet[j]
        # Footpoint peaks sharpen the body-to-floor regression when the shoes are visible.
        # A weak peak contributes less. Distant peaks have already been excluded.
        w = np.clip((f[2] - 0.2) / 0.5, 0.0, 1.0) * 0.7
        if a[2] < 0.45:
            w = max(w, 0.7)
        point = np.asarray(a[:2]) * (1 - w) + np.asarray(f[:2]) * w
        confidence = max(a[2], f[2]) + 0.2 * min(a[2], f[2])
        result.append((point.tolist(), confidence, True))
    for i, observation in enumerate(anchor):
        if i not in matched_anchor:
            result.append((observation[:2], observation[2], False))
    for i, observation in enumerate(feet):
        if i not in matched_feet and observation[2] >= 0.40:
            result.append((observation[:2], observation[2], False))
    return [
        (point, project(inverse, point), confidence, paired)
        for point, confidence, paired in result
    ]


def combine(raw, matrix, fps):
    """Confirm competing hypotheses against motion on both sides of each frame."""
    inverse = np.linalg.inv(matrix)
    frames = [candidates(detection, inverse) for detection in raw.values()]
    points = {}
    gate = 0.15 + 3.5 / fps
    for t, filename in enumerate(raw):
        scores = []
        for point, floor, confidence, paired in frames[t]:
            support = 0.0
            for j in (t - 1, t + 1):
                if 0 <= j < len(frames) and frames[j]:
                    d = min(math.dist(floor, neighbor[1]) for neighbor in frames[j])
                    support += math.exp(-0.5 * (d / gate) ** 2)
            if not paired and confidence < 0.4 and support < 0.5:
                continue
            scores.append((confidence + 0.2 * support, point, floor, confidence))
        picked = []
        for _, point, floor, confidence in sorted(
            scores, key=lambda entry: entry[0], reverse=True
        ):
            if any(math.dist(floor, p[1]) < 0.35 for p in picked):
                continue
            picked.append(([*point, min(1.0, confidence)], floor))
            if len(picked) == 2:
                break
        points[filename] = [p[0] for p in picked]
    return points


def clothing_observations(files, points, matrix, background):
    """Use the existing Replay clothing descriptor on the same normalized pixel grid."""
    inverse = np.linalg.inv(matrix)
    frames = []
    with Image.open(files[0]) as first:
        scale = 1920 / first.width
        size = (960, round(first.height * scale / 2))
    earlier = resize(background, size)
    for path in files:
        with Image.open(path) as original:
            image = np.asarray(
                original.convert("RGB").resize(size, Image.Resampling.BILINEAR)
            )
        observations = []
        for x, y, conf in points[path.name]:
            floor = project(inverse, (x, y))
            left = project(matrix, floor - [0.25, 0])
            right = project(matrix, floor + [0.25, 0])
            pixels_per_metre = 2 * math.dist(left, right) * scale
            descriptor = describe_clothing(
                image, earlier, x * scale, y * scale, pixels_per_metre
            )
            observations.append(
                dict(floor=floor, pixel=[x, y], confidence=conf, appearance=descriptor)
            )
        frames.append(sorted(observations, key=lambda p: p["floor"][0]))
    return frames


def separation(observations):
    if len(observations) != 2:
        return 0.0
    return math.dist(observations[0]["floor"], observations[1]["floor"])


def associate(frames, fps):
    """Choose a consistent path through crossings using Replay motion and clothing evidence."""
    key = next((i for i, obs in enumerate(frames) if separation(obs) > 0.85), None)
    if key is None:
        key = next((i for i, obs in enumerate(frames) if len(obs) == 2), None)
    if key is None:
        return [tuple(range(len(obs))) for obs in frames]

    def solve(sequence, prototypes=None):
        # Keep each path as a linked list. Only the final winning hypothesis is decoded.
        hypotheses = [(0.0, None, (None, None), ())]
        for step, observations in enumerate(sequence):
            distance = separation(observations)
            orders = (
                [(0, 1)]
                if step == 0
                else list(permutations(range(2), len(observations)))
            )
            candidates = []
            for cost, path, state, recent in hypotheses:
                for order in orders:
                    score = cost
                    updated = list(state)
                    for observation, slot in zip(observations, order):
                        position = observation["floor"]
                        clothing = observation["appearance"]
                        if state[slot] is None:
                            velocity = np.zeros(2)
                            average = clothing
                        else:
                            last, seen, velocity, average = state[slot]
                            dt = (step - seen) / fps
                            predicted = last + velocity * min(0.38, dt) * math.exp(
                                -max(0, dt - 0.18)
                            )
                            score += min(
                                4.0, math.dist(position, predicted) / (0.38 + 1.7 * dt)
                            )
                            # Dense 30fps observations are highly correlated. Motion should win
                            # during an overlap, clothing after both Players separate again.
                            evidence = min(1.0, 8 / fps)
                            score += (
                                4.2 * evidence * np.mean(np.abs(average - clothing))
                            )
                            if prototypes is not None:
                                proto, weights = prototypes
                                margin = np.abs(clothing - proto[slot]) - np.abs(
                                    clothing - proto[1 - slot]
                                )
                                agreement = np.clip(
                                    np.mean(margin * weights), -2.0, 2.0
                                )
                                score += (
                                    evidence
                                    * min(
                                        1.0, distance if len(observations) == 2 else 0.5
                                    )
                                    * agreement
                                )
                            speed = (position - last) / dt
                            velocity = 0.45 * velocity + 0.55 * speed * min(
                                1.0, 5 / max(0.001, np.linalg.norm(speed))
                            )
                            if distance > 1.15:
                                average = average * 0.95 + clothing * 0.05
                        updated[slot] = (position, step, velocity, average)
                    history = (*recent[-3:], order)
                    candidates.append((score, (order, path), updated, history))
            hypotheses = []
            seen = set()
            for hypothesis in sorted(candidates, key=lambda entry: entry[0]):
                if hypothesis[3] not in seen:
                    hypotheses.append(hypothesis)
                    seen.add(hypothesis[3])
                if len(hypotheses) == 12:
                    break
        path = hypotheses[0][1]
        best = []
        while path is not None:
            order, path = path
            best.append(order)
        return list(reversed(best))

    # Estimate stable appearance from early, separated observations, then replay in both directions.
    initial = frames[key : key + max(8, round(3 * fps))]
    warm = solve(initial)
    samples = [[], []]
    for observations, order in zip(initial, warm):
        if separation(observations) < 0.9:
            continue
        for observation, slot in zip(observations, order):
            samples[slot].append(observation["appearance"])
    prototypes = None
    if min(map(len, samples)) >= 2:
        proto = np.array([np.median(group, axis=0) for group in samples])
        variability = np.mean(
            [np.median(np.abs(group - p), axis=0) for group, p in zip(samples, proto)],
            axis=0,
        )
        weights = np.clip(
            np.abs(proto[0] - proto[1]) / (variability + 0.035) ** 2, 0.0, 42.0
        )
        prototypes = proto, weights
    forward = solve(frames[key:], prototypes)
    backward = solve(frames[key::-1], prototypes) if key else []
    return list(reversed(backward[1:])) + forward


def retain_consistent_measurements(rows, fps):
    """Keep the highest-confidence physically plausible path, leaving gaps unfilled."""
    selected = set()
    for slot in ("player1", "player2"):
        measurements = [
            (i, p)
            for i, row in enumerate(rows)
            for p in row["players"]
            if p["slot"] == slot
        ]
        if not measurements:
            continue
        scores, parents, prefix_best = [], [], []
        # Accepted transitions allow 6.5 m/s plus a localization tolerance.
        # After half a second away, recover the identity from clothing.
        for i, (t, p) in enumerate(measurements):
            best_score = 0.0
            parent = None
            for j in range(i - 1, -1, -1):
                u, q = measurements[j]
                dt = (t - u) / fps
                if dt >= 0.5:
                    # Older trajectories no longer need a spatial gate. The prefix winner
                    # makes this search bounded even for a full-length Recording.
                    earlier = prefix_best[j]
                    if scores[earlier] > best_score:
                        best_score, parent = scores[earlier], earlier
                    break
                if (
                    scores[j] > best_score
                    and math.dist(p["floor"], q["floor"]) <= 0.24 + 6.5 * dt
                ):
                    best_score, parent = scores[j], j
            scores.append(best_score + p["confidence"])
            parents.append(parent)
            previous = prefix_best[-1] if prefix_best else i
            prefix_best.append(i if scores[i] > scores[previous] else previous)
        current = prefix_best[-1]
        while current is not None:
            selected.add((measurements[current][0], slot))
            current = parents[current]
    return [
        dict(row, players=[p for p in row["players"] if (i, p["slot"]) in selected])
        for i, row in enumerate(rows)
    ]


def replay(files, matrix, background, fps, *, detectors=None, raw=None):
    """Predict Replay rows from ordered RGB file paths and a metres-to-image Court Lock."""
    if not files:
        return []
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    if len({f.name for f in files}) != len(files):
        raise ValueError("Replay frames need distinct file names")
    if raw is None:
        detectors = detectors or PlayerDetectors()
        raw = detectors.predict_files(files, background, matrix)
    points = combine({f.name: raw[f.name] for f in files}, matrix, fps)
    frames = clothing_observations(files, points, matrix, background)
    orders = associate(frames, fps)
    rows = []
    for f, observations, order in zip(files, frames, orders):
        players = [
            dict(
                slot=f"player{slot + 1}",
                pixel=obs["pixel"],
                floor=obs["floor"].tolist(),
                confidence=obs["confidence"],
                coasting=False,
            )
            for obs, slot in zip(observations, order)
        ]
        rows.append(dict(file=f.name, players=players))
    return retain_consistent_measurements(rows, fps)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument(
        "--models", type=Path, help="Directory with player.onnx and player-anchor.onnx"
    )
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(
        f
        for f in args.clip.iterdir()
        if f.is_file()
        and f.suffix.lower() in (".jpg", ".jpeg", ".png")
        and f.resolve() != args.background.resolve()
        and not f.name.startswith(".")
    )
    if not files:
        parser.error("No frames found in clip")
    matrix = np.asarray(json.loads((args.lock or args.clip / "lock.json").read_text()))
    background = np.asarray(Image.open(args.background).convert("RGB"))
    rows = replay(
        files, matrix, background, args.fps, detectors=PlayerDetectors(args.models)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows))
    print(f"Saved {len(rows)} frames to {args.out}")


if __name__ == "__main__":
    main()
