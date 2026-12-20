"""Offline ball association for one uninterrupted 30 Hz view at 1920 px long side."""

from dataclasses import dataclass
from math import dist

MIN_CONTEXT = 15  # half a second at 30 Hz
REST_RADIUS = 15  # pixels at 1920, the scoring tolerance


@dataclass(slots=True)
class _Path:
    value: float
    index: int
    point: list
    score: float
    velocity: tuple | None
    previous: "_Path | None"


def _velocity(a, b, steps):
    return ((b[0] - a[0]) / steps, (b[1] - a[1]) / steps)


def link(sequence):
    """Link (pixel, score, moving) triples, suppressing isolated fixed tracks.

    In a brief view there is too little context to distinguish a resting
    ball from scenery. Otherwise require travel somewhere on the same
    path, so a ball rolling to a stop keeps its stationary tail.
    """
    result, tracks = _associate(sequence)
    if len(sequence) >= MIN_CONTEXT:
        for start, end, travel in tracks:
            if travel <= REST_RADIUS:
                result[start:end] = [None] * (end - start)
    return result


def _associate(sequence):
    """Return the original linked positions and the extent of each DP path.

    Each candidate retains the best history for each incoming edge, so the
    next step can penalize acceleration. A capped cost allows real impacts.
    Starting again after a blank frame forgets velocity and pays a track
    start cost greater than any single observation's reward.
    """
    result = [None] * len(sequence)
    history = []
    best = None
    blank = None
    for i, choices in enumerate(sequence):
        current = []
        for point, score, moving in choices:
            if score < 0.03:
                continue
            reward = score - (0.18 if moving else 0.38)
            start = _Path(
                (blank.value if blank else 0) + reward - 0.9,
                i,
                point,
                score,
                None,
                blank,
            )
            paths = [start]
            for gap, earlier in enumerate(reversed(history[-3:]), 1):
                for group in earlier:
                    v = _velocity(group[0].point, point, gap)
                    speed = dist(v, (0, 0))
                    if speed > 300:
                        continue
                    cost = 0.14 * (gap - 1) + 0.28 * (speed / 180) ** 2
                    value = start.value
                    parent = None
                    for prior in group:
                        bend = (
                            0
                            if prior.velocity is None
                            else min(0.45, dist(v, prior.velocity) / 150)
                        )
                        total = prior.value + reward - cost - bend
                        if total > value:
                            value, parent = total, prior
                    if parent:
                        paths.append(_Path(value, i, point, score, v, parent))
            current.append(paths)
        history.append(current)
        blank = best
        for group in current:
            for path in group:
                if path.value > (best.value if best else 0):
                    best = path

    # Prefer faint, nearby observations to interpolation (broadcasts
    # sometimes repeat a frame). Require support from both outer velocities
    # before inventing any position, especially near a possible bounce.
    tracks = []
    following = None
    while best:
        i = best.index
        # A restart has no incoming velocity. Measure from the last real
        # observation, ignoring interpolation and weak gap replacements.
        if following is None or following.velocity is None:
            last = best
            travel = 0.0
        travel = max(travel, dist(best.point, last.point))
        if best.velocity is None:
            tracks.append((i, last.index + 1, travel))
        result[i] = {"pixel": best.point, "score": best.score}
        prev = best.previous
        if prev and best.velocity and i - prev.index > 1:
            smooth = (
                prev.velocity
                and following
                and following.velocity
                and max(
                    dist(v, best.velocity) for v in (prev.velocity, following.velocity)
                )
                <= 20
            )
            for j in range(prev.index + 1, i):
                expected = [
                    x + (j - prev.index) * v for x, v in zip(prev.point, best.velocity)
                ]
                near = [
                    (p, s)
                    for p, s, _ in sequence[j]
                    if s >= 0.03 and dist(p, expected) <= 25
                ]
                if near:
                    p, s = min(near, key=lambda item: dist(item[0], expected))
                    result[j] = {"pixel": p, "score": s}
                elif smooth:
                    result[j] = {"pixel": expected, "score": 0.0, "filled": True}
        following, best = best, prev
    return result, tracks
