"""Shot-local two-person association using motion and anchored kit colours."""

import math
from dataclasses import dataclass
from itertools import pairwise, permutations

import cv2 as cv
import numpy as np


@dataclass
class Person:
    pixel: np.ndarray
    floor: np.ndarray
    outfit: np.ndarray
    confidence: float
    parts: np.ndarray = None
    height: float = 0.0
    box: np.ndarray = None

    def output(self, slot):
        return {
            "pixel": self.pixel.tolist(),
            "floor": self.floor.tolist(),
            "confidence": self.confidence,
            "distance_to_t_m": math.dist(self.floor, [3.2, 5.465]),
            "slot": f"player{slot + 1}",
            "coasting": False,
        }


def _person(image, pose, inverse, parts=False):
    k = np.asarray(pose)
    confidence = float(k[15:17, 2].mean())
    if confidence < 0.4:
        return None
    shoulder, hip, knee, ankle = [k[i : i + 2, :2].mean(0) for i in (5, 11, 13, 15)]
    height = np.linalg.norm(ankle - shoulder)
    if height < 45:
        return None
    pixel = ankle + [0, min(16, 0.065 * height)]
    a, b, w = inverse @ [*pixel, 1]
    if abs(w) < 1e-7:
        return None
    floor = np.array([a / w, b / w])
    if not (-0.2 < floor[0] < 6.6 and -0.2 < floor[1] < 10):
        return None

    def color(*points, size=0.065):
        r = int(np.clip(size * height, 5 if size > 0.04 else 3, 18))
        pixels = []
        for point in points:
            x, y = np.rint(point).astype(int)
            patch = image[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            pixels.append(patch.reshape(-1, 3))
        pixels = np.concatenate(pixels)
        return np.median(pixels, axis=0) if len(pixels) else np.zeros(3)

    shirt = color(0.65 * shoulder + 0.35 * hip)
    shorts = color(0.72 * hip + 0.28 * knee)
    person = Person(pixel, floor, np.r_[shirt, shorts], confidence)
    if parts:
        # Colour samples of every body part that can differ between two
        # players in the same club kit, as CIE Lab so brightness is one axis.
        # Sample each leg separately: the mean ankle often falls between them.
        legs = k[15:17, :2], k[13:15, :2]
        sock = color(*(0.9 * legs[0] + 0.1 * legs[1]), size=0.03)
        shoe = color(*(legs[0] + [0, 0.025 * height]), size=0.03)
        face = k[0:5, 2] > 0.3
        top = k[0:5, :2][face].mean(0) if face.any() else shoulder - [0, height / 4]
        head = color(top - [0, 0.06 * height], size=0.04)
        bgr = np.array([[shirt, shorts, sock, shoe, head]], np.float32) / 255
        person.parts = cv.cvtColor(bgr, cv.COLOR_BGR2Lab)[0]
        person.height = float(height)
        seen = k[k[:, 2] > 0.3, :2]
        person.box = (
            np.r_[seen.min(0), seen.max(0)] if len(seen) else np.r_[pixel, pixel]
        )
    return person


def candidates(image, poses, inverse):
    """Every plausible person on the floor, not only the two most confident.

    The pose model sometimes returns one person twice with almost the same
    skeleton; those copies are dropped, keeping the more confident one.
    """
    found, skeletons = [], []
    for pose in poses:
        person = _person(image, pose, inverse, parts=True)
        if person is None:
            continue
        k = np.asarray(pose)[:, :2]
        if any(
            np.median(np.linalg.norm(k - other, axis=1)) < 0.1 * person.height
            for other in skeletons
        ):
            continue
        found.append(person)
        skeletons.append(k)
    return found


# Shot-level identities. A whole camera shot is decided at once: detections are
# chained into short tracklets wherever the chaining is clear, and each tracklet
# is then labelled player A, player B or neither by a dynamic program that
# keeps both players' motion continuous and, when it is measurably reliable in
# this shot, agrees with their colours. Lengths are in person heights
# (shoulder to ankle in pixels), so one setting serves near and far players.

# Chaining gate per frame of gap, and the margin a pairing of tracklets to
# detections must win by (in squared gate units) over any other pairing and
# over starting new tracklets.
GATE = 0.3
MARGIN = 0.5
# Motion prediction error allowed across a gap of g frames: a + b * g heights.
MOTION = (0.1, 0.04)
# Cost per frame of leaving a detection to neither player (spectator, copy).
SKIP = 1.6
# Colours are only read from people whose box, grown by this, overlaps no one.
CLEAN = 0.1
# A run of colour comparisons counts fully from this many frames.
EVIDENCE = 12
# Separation (d') of the two colour groups over which the kits are taken to
# be distinct, from at least SEPARATED[2] clean frames: noise alone reaches
# about 4 at 50 frames, kits that differ at a glance 9 or more.
SEPARATED = (5.0, 9.0, 40)
# States kept by the labelling dynamic program.
BEAM = 300
# Frames by which a player's next tracklet may overlap the previous one (a
# broadcast dissolve shows both); the later tracklet wins those frames.
OVERLAP = 2
# A link is refused when its detections' shirt and shorts are this much
# closer (summed Lab distance) to some other live tracklet's recent colours.
VETO = 20


@dataclass
class Tracklet:
    frames: list
    people: list

    def at(self, end):
        """Fitted position, velocity (px/frame) and height at the last or first frames."""
        part = slice(-6, None) if end else slice(0, 6)
        return _fit(self.frames[part], self.people[part], -1 if end else 0)

    def colors(self):
        """Median shirt and shorts Lab over the last frames."""
        return np.median([q.parts[:2] for q in self.people[-6:]], axis=0)


def _fit(frames, people, edge):
    """Constant-velocity fit of a few frames: position at an edge, velocity, height.

    Velocity is zero, meaning unknown, with fewer than three frames.
    """
    f = np.array(frames, float)
    p = np.array([q.pixel for q in people])
    height = float(np.median([q.height for q in people]))
    if len(f) < 3:
        return p[edge], np.zeros(2), height
    slope, intercept = np.polyfit(f, p, 1)
    return slope * f[edge] + intercept, slope, height


def chain(detections):
    """Link detections frame to frame only where the match is clear.

    Each tracklet predicts its next foot point from its recent velocity. A
    group of tracklets and detections that fall in each other's gates is
    linked only when it has as many detections as tracklets, one pairing
    beats every other by MARGIN and also beats starting afresh (a cost of one
    per tracklet, the gate's edge) by MARGIN, and no other live tracklet's
    shirt and shorts fit the detections better by VETO. Merges, splits and
    close calls end the tracklets involved and are left to the identity
    labelling.
    """
    done, active, ghosts = [], [], []
    for i, people in enumerate(detections):
        if not people:
            continue
        done += [t for t in active if i - t.frames[-1] > 8]
        active = [t for t in active if i - t.frames[-1] <= 8]
        ghosts = [t for t in ghosts if i - t.frames[-1] <= 8]
        rows = active + ghosts
        cost = np.full((len(rows), len(people)), np.inf)
        for r, t in enumerate(rows):
            position, velocity, height = t.at(True)
            gap = i - t.frames[-1]
            predicted = position + velocity * min(gap, 3)
            gate = height * GATE * (1 + 0.5 * (gap - 1))
            for c, p in enumerate(people):
                d = np.linalg.norm(p.pixel - predicted) / gate
                if d <= 1:
                    cost[r, c] = d * d
        linked, ended, retired = {}, set(), set()
        for group, cols in _groups(np.isfinite(cost)):
            # A tracklet that just ended unresolved may be hidden behind a
            # lone detection, so that detection is not linked to anyone.
            # Once two or more people show up again those tracklets retire.
            real = [r for r in group if r < len(active)]
            if len(cols) > 1:
                retired.update(r for r in group if r >= len(active))
            elif len(real) < len(group):
                ended.update(real)
                continue
            if len(real) != len(cols) or len(real) > 3:
                ended.update(real)
                continue
            options = sorted(
                (sum(cost[r, c] for r, c in zip(real, order)), order)
                for order in permutations(cols)
            )
            if (
                options[0][0] > len(real) - MARGIN
                or len(options) > 1
                and options[1][0] - options[0][0] < MARGIN
                or _miscolored(active, real, [people[c] for c in options[0][1]])
            ):
                ended.update(real)
            else:
                linked.update(zip(real, options[0][1]))
        for r, c in linked.items():
            active[r].frames.append(i)
            active[r].people.append(people[c])
        done += [active[r] for r in ended]
        ghosts = [t for r, t in enumerate(ghosts, len(active)) if r not in retired]
        ghosts += [active[r] for r in ended]
        used = set(linked.values())
        active = [t for r, t in enumerate(active) if r not in ended] + [
            Tracklet([i], [p]) for c, p in enumerate(people) if c not in used
        ]
    return sorted(done + active, key=lambda t: t.frames[0])


def _miscolored(active, rows, people):
    """Whether some other assignment to live tracklets fits the colours by VETO."""
    if people[0].parts is None:
        return False
    colors = [t.colors() for t in active]
    cost = np.array(
        [
            [np.linalg.norm(c - p.parts[:2], axis=1).sum() for p in people]
            for c in colors
        ]
    )
    chosen = sum(cost[r, k] for k, r in enumerate(rows))
    best = min(
        sum(cost[r, k] for k, r in enumerate(order))
        for order in permutations(range(len(active)), len(people))
    )
    return chosen - best > VETO


def _groups(adjacent):
    """Connected (rows, columns) groups of a boolean gate matrix."""
    rows = adjacent.shape[0]
    parent = list(range(rows + adjacent.shape[1]))

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x

    edges = list(zip(*np.nonzero(adjacent)))
    for r, c in edges:
        parent[root(int(r))] = root(rows + int(c))
    groups = {}
    for r, c in edges:
        group = groups.setdefault(root(int(r)), (set(), set()))
        group[0].add(int(r))
        group[1].add(int(c))
    return [(sorted(r), sorted(c)) for r, c in groups.values()]


def link(s, t):
    """Motion cost of t continuing s as the same player."""
    return motion(s.frames[-1], s.at(True), t)


def motion(last, fitted, t):
    """Motion cost of t continuing a path that was last seen in frame last.

    fitted is the path's (position, velocity, height) there. Each side that
    has a velocity is extrapolated across the gap to the other; a side with
    fewer than three frames has none and is only extrapolated onto.
    """
    gap = max(1, t.frames[0] - last)
    end, v_end, h_end = fitted
    start, v_start, h_start = t.at(False)
    steps = min(gap, 10)
    errors = [
        np.linalg.norm(a + v * sign * steps - b)
        for a, v, b, sign in ((end, v_end, start, 1), (start, v_start, end, -1))
        if v.any()
    ] or [np.linalg.norm(start - end)]
    scale = (h_end + h_start) / 2 * (MOTION[0] + MOTION[1] * gap)
    return min(8.0, 0.5 * (np.mean(errors) / scale) ** 2)


def clean(detections):
    """Per frame, the detections whose colours cannot mix with anyone else's.

    A person is clean when their skeleton box, grown by CLEAN of their
    height, overlaps no other detection's box. A lone detection is never
    clean: it may be both players merged into one.
    """
    result = []
    for people in detections:
        flags = []
        for p in people:
            grow = CLEAN * p.height
            low, high = p.box[:2] - grow, p.box[2:] + grow
            flags.append(
                len(people) > 1
                and not any(
                    np.all(q.box[:2] < high) and np.all(q.box[2:] > low)
                    for q in people
                    if q is not p
                )
            )
        result.append(flags)
    return result


def appearance(tracklets, detections):
    """Log-likelihood ratio, player A over player B, from the players' colours.

    Only frames with exactly two people standing clear of each other are
    used, and only the difference between the two, which cancels light and
    camera exposure shared by both. These differences are split into two
    groups (a two-means in which every pair puts one person in each group),
    with each colour channel weighted by how well it separates the players
    in this shot. A run of such frames between the same two tracklets is one
    call. How far calls can be trusted is measured, not assumed: consecutive
    runs whose relation motion is sure of (a shared tracklet, or one way of
    linking them far cheaper than the other) must get matching calls. The
    agreement rate, shrunk towards a prior when there are few such checks,
    sets the weight. The prior is chance for look-alike kits and near
    certainty when the two colour groups are far apart. Identical kits agree
    about half the time: no evidence.
    """
    evidence = np.zeros(len(tracklets))
    owner = {id(p): n for n, t in enumerate(tracklets) for p in t.people}
    runs, pairs, alone = {}, [], []
    for people, ok in zip(detections, clean(detections)):
        if len(people) == 2 and all(ok):
            a, b = sorted(people, key=lambda p: owner[id(p)])
            runs.setdefault((owner[id(a)], owner[id(b)]), []).append(
                a.parts.ravel() - b.parts.ravel()
            )
            pairs.append(a.parts.ravel() + b.parts.ravel())
        else:
            alone += people
    if sum(map(len, runs.values())) < 10:
        return evidence
    d = np.concatenate([np.array(v) for v in runs.values()])
    weights = np.linalg.svd(d, full_matrices=False)[2][0]
    for _ in range(8):
        oriented = d * np.where(d @ weights >= 0, 1.0, -1.0)[:, None]
        gap = oriented.mean(0)
        # Per-channel spread of one person (half the difference variance),
        # floored at 2 Lab units.
        weights = gap / ((oriented - gap).var(0) / 2 + 4.0)
    calls = {
        key: float(np.mean(np.sign(np.array(v) @ weights))) for key, v in runs.items()
    }
    # Prior trust from how far apart the two groups are: half-and-half for
    # look-alike kits, up to 0.95 for clearly different ones.
    z = np.abs(d @ weights)
    low, high, frames = SEPARATED
    separation = 2 * z.mean() / max(z.std(), 1e-9) if len(d) >= frames else 0.0
    prior = 0.5 + 0.45 * np.clip((separation - low) / (high - low), 0, 1)
    order = sorted(calls, key=lambda key: max(tracklets[k].frames[0] for k in key))
    agree = total = 0
    for (m1, n1), (m2, n2) in pairwise(order):
        if {m1, n1} & {m2, n2}:
            keep = m1 == m2 or n1 == n2
        else:
            if max(tracklets[m1].frames[-1], tracklets[n1].frames[-1]) >= min(
                tracklets[m2].frames[0], tracklets[n2].frames[0]
            ):
                continue
            same = link(tracklets[m1], tracklets[m2]) + link(
                tracklets[n1], tracklets[n2]
            )
            cross = link(tracklets[m1], tracklets[n2]) + link(
                tracklets[n1], tracklets[m2]
            )
            if abs(same - cross) < 2:
                continue
            keep = same < cross
        total += 1
        agree += (calls[m1, n1] * calls[m2, n2] > 0) == keep
    p = (agree + 4 * prior) / (total + 4)
    if p <= 0.65:
        return evidence
    strength = np.log(p / (1 - p))
    for (m, n), call in calls.items():
        weight = min(len(runs[m, n]), EVIDENCE) / EVIDENCE
        evidence[m] += strength * call * weight / 2
        evidence[n] -= strength * call * weight / 2
    if prior > 0.65:
        # Kits this far apart can also be told from one person's colours,
        # on the side of the players' midpoint they fall, in the other frames.
        middle = np.median(np.array(pairs) @ weights) / 2
        strength = np.log(prior / (1 - prior)) / EVIDENCE / 2
        for q in alone:
            evidence[owner[id(q)]] += strength * np.sign(
                q.parts.ravel() @ weights - middle
            )
    return evidence


def assign(tracklets, evidence):
    """Label each tracklet 0 (player A), 1 (player B) or None, at least cost.

    The state is the last tracklet given to each player; a tracklet can only
    follow one that ended before it started. Costs: motion discontinuity
    along each player's path, judged from the path's last few frames across
    tracklets, appearance evidence, and a per-frame cost for leaving a
    detection unassigned. A state keeps the path ends of its best history.
    """
    states = {(-1, -1): (0.0, (None, None))}
    history = []
    for n, t in enumerate(tracklets):
        options = {}
        for key, (value, ends) in states.items():
            moves = [(key, value + SKIP * len(t.frames), ends, None)]
            for label in (0, 1):
                end = ends[label]
                if end is None:
                    c = 0.0
                elif end[0][-1] >= t.frames[0] + OVERLAP:
                    continue
                else:
                    c = motion(end[0][-1], _fit(*end, -1), t)
                if end is None:
                    tail = t.frames, t.people
                else:
                    keep = sum(f < t.frames[0] for f in end[0])
                    tail = (
                        (end[0][:keep] + t.frames)[-6:],
                        (end[1][:keep] + t.people)[-6:],
                    )
                moved = (n, key[1]) if label == 0 else (key[0], n)
                grown = (tail, ends[1]) if label == 0 else (ends[0], tail)
                sign = -1 if label == 0 else 1
                moves.append((moved, value + c + sign * evidence[n], grown, label))
            for moved, total, grown, label in moves:
                if moved not in options or total < options[moved][0]:
                    options[moved] = (total, grown, key, label)
        best = sorted(options.items(), key=lambda kv: kv[1][0])[:BEAM]
        states = {k: v[:2] for k, v in best}
        history.append({k: v[2:] for k, v in best})
    key = min(states, key=lambda k: states[k][0])
    labels = [None] * len(tracklets)
    for n in range(len(tracklets) - 1, -1, -1):
        key, labels[n] = history[n][key]
    return labels


class Shot:
    """Collect a shot's detections, then decide both identities at the end."""

    def __init__(self):
        self.found = {}

    def step(self, i, people):
        self.found[i] = people
        return []

    def finish(self):
        if not self.found:
            return {}
        first = min(self.found)
        detections = [self.found.get(i, []) for i in range(first, max(self.found) + 1)]
        tracklets = chain(detections)
        labels = assign(tracklets, appearance(tracklets, detections))
        players = {}
        for t, label in zip(tracklets, labels):
            if label is not None:
                for f, p in zip(t.frames, t.people):
                    players.setdefault(f, {})[label] = p
        # Shot-local names: player1 wears the brighter shirt, as before.
        shirt = [[], []]
        for found in players.values():
            for label, p in found.items():
                shirt[label].append(p.outfit[:3].mean())
        flip = int(np.mean(shirt[0] or [0]) < np.mean(shirt[1] or [0]))
        return {
            first + f: [p.output(label ^ flip) for label, p in sorted(found.items())]
            for f, found in players.items()
        }
