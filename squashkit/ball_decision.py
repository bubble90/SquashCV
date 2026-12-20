"""A small candidate classifier with explicit motion checks for squash ball tracks."""

import math
from decoding import final_decide


def distance(p, q, scale):
    return math.dist(p[:2], q[:2]) * scale


def nearby(point, peaks, scale, radius=6.0):
    return max(
        (p[2] for p in peaks if distance(p, point, scale) <= radius), default=0.0
    )


def continuity(point, earlier, later, scale):
    """Support from two neighbouring positions with plausible velocity and acceleration."""
    score = 0.0
    for a in earlier:
        for b in later:
            speed = max(distance(point, a, scale), distance(point, b, scale))
            if speed > 190:
                continue
            error = (
                math.hypot(a[0] + b[0] - 2 * point[0], a[1] + b[1] - 2 * point[1])
                * scale
            )
            residual = error / (4.0 + 0.22 * speed)
            value = math.sqrt(a[2] * b[2]) / (1.0 + residual**2)
            score = max(score, value)
    return score


def features(point, obs):
    before, centre, after = obs["context"]
    early, now, late = obs["peaks"]
    scale = obs["scale"]
    slow = nearby(point, centre[0], scale)
    fast = nearby(point, [centre[1]], scale)
    motion = nearby(point, now, scale)
    support = max(
        continuity(point, early, late, scale),
        continuity(point, [before[1]], [after[1]], scale),
        continuity(point, before[0], after[0], scale),
    )
    return [
        fast,
        slow,
        motion,
        support,
        min(1.0, max(0, point[4] / 60)),
        min(1.0, max(0, point[5] / 60)),
        min(1.0, max(0, point[6] / 60)),
        min(1.0, point[7] / 60),
    ]


def candidates(obs):
    """Treat peaks within one heatmap cell as corroboration of one location."""
    slow, fast = obs["context"][1]
    points = [fast, *obs["peaks"][1], *slow]
    unique = []
    for p in sorted(points, key=lambda p: -p[2]):
        if p[2] < 0.04 or any(distance(p, q, obs["scale"]) < 4 for q in unique):
            continue
        unique.append(p)
    return unique


def probability(x, decision):
    logit = decision["intercept"] + sum(a * b for a, b in zip(x, decision["weights"]))
    return 1 / (1 + math.exp(-logit))


def rank(obs, decision):
    scored = []
    for p in candidates(obs):
        x = features(p, obs)
        scored.append((probability(x, decision), p, x))
    return sorted(scored, key=lambda v: -v[0])


def rolling_candidate(obs):
    """Look for a small moving dark spot even if the patch verifier is uncertain."""
    scale = obs["scale"]
    before, centre, after = obs["context"]

    def dynamic(row):
        return [p for p in row[0] if p[2] >= 0.07 and min(p[4], p[5]) >= 30]

    best = None
    for a in dynamic(before):
        for b in dynamic(after):
            travel = distance(a, b, scale)
            if not 3 <= travel <= 26:
                continue
            for p in dynamic(centre):
                # A line can cut through one patch. Reject edges that persist across the roll.
                if (
                    sum(
                        row[6] > 12 and row[7] < min(row[4], row[5])
                        for row in (a, p, b)
                    )
                    < 2
                ):
                    continue
                error = (
                    math.hypot(a[0] + b[0] - 2 * p[0], a[1] + b[1] - 2 * p[1]) * scale
                )
                if (
                    error > 4.0
                    or max(distance(a, p, scale), distance(b, p, scale)) > 15
                ):
                    continue
                strength = (a[2] * p[2] * b[2]) ** (1 / 3)
                if strength < 0.12:
                    continue
                if best is None or strength > best[2]:
                    best = [*p[:2], strength]
    return best


def decide(obs, decision, previous=None):
    """Prefer confirmed measurements. A preceding position can support a weaker roll."""
    context, scale = obs["context"], obs["scale"]
    existing = final_decide(context, scale)[:3]
    fast = context[1][1]
    candidates_now = obs["peaks"][1]
    # A weak slow proposal should not displace a strong, independently confirmed drive.
    if (
        fast[2] >= 0.75
        and nearby(fast, candidates_now, scale) >= 0.50
        and fast[5] >= 10
        and fast[7] < 40
        and (fast[6] > 0 or fast[3] >= 0.5)
    ):
        return fast[:3]
    if existing[2] >= 0.50:
        source = min([fast, *context[1][0]], key=lambda p: distance(p, existing, scale))
        fresh = source[5] >= 10 or source[3] >= 0.50
        confirmed = (
            source[2] >= 0.50
            or follows(source, previous, scale)
            or (
                nearby(source, candidates_now, scale) >= 0.35
                and source[2] >= 0.20
                and source[7] < 30
            )
        )
        if fresh and confirmed:
            return existing
    for prob, point, x in rank(obs, decision):
        fast_conf, slow, motion, support, dark, novelty, compact, activity = x
        if (
            prob >= decision["threshold"]
            and motion >= 0.50
            and support >= 0.15
            and (novelty >= 0.20 or point[3] >= 0.50)
            and activity < 0.75
            and (point[3] >= 0.5 or motion >= 0.70)
        ):
            return [*point[:2], prob]
    roll = rolling_candidate(obs)
    if roll is not None and follows(roll, previous, scale):
        return [*roll[:2], max(0.50, roll[2])]
    return [0.0, 0.0, 0.0]


def follows(point, previous, scale):
    return (
        previous is not None
        and previous[2] >= 0.50
        and distance(point, previous, scale) <= 15
    )


def replay(measured, decision):
    """Use only the previous emitted centre. Do not create positions in gaps."""
    previous = None
    out = {}
    for index in sorted(measured, key=int):
        previous = decide(measured[index], decision, previous)
        out[str(index)] = previous
    return out
