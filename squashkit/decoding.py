"""Pixel and temporal decoding shared by the preview and the reference CLI."""

import math
import numpy as np
from PIL import Image
import ball_net


def peaks(h, w, hgt):
    a = h.copy()
    out = []
    for _ in range(12):
        v, u = np.unravel_index(a.argmax(), a.shape)
        if a[v, u] < 0.015:
            break
        # Decode the original peak with the published subpixel rule.
        v0 = max(v - 1, 0)
        u0 = max(u - 1, 0)
        px, py, conf = ball_net.decode_heatmap(h[v0 : v + 2, u0 : u + 2])
        x, y = ball_net.to_display_xy((px + u0 * 2, py + v0 * 2), w, hgt)
        out.append([float(x), float(y), float(conf)])
        a[max(0, v - 3) : v + 4, max(0, u - 3) : u + 4] = 0
    return out


def patch(im, x, y, r):
    xx = np.clip(np.arange(round(x) - r, round(x) + r), 0, im.shape[1] - 1)
    yy = np.clip(np.arange(round(y) - r, round(y) + r), 0, im.shape[0] - 1)
    return np.array(
        Image.fromarray(im[yy[:, None], xx])
        .convert("L")
        .resize((24, 24), Image.Resampling.BILINEAR)
    )


def crop(frames, bg, x, y):
    h, w = frames[1].shape[:2]
    ratio = max(h, w) / 1920
    channels = [patch(im, x, y, max(1, round(12 * ratio))) for im in frames]
    channels.append(patch(bg, x * bg.shape[1] / w, y * bg.shape[0] / h, 12))
    return np.stack(channels)


def decide(seq, scale):
    # A slow detection must be confirmed independently on adjacent timesteps.
    # Zero displacement is allowed when a ball is distinct from the earlier floor.
    (before, _), (cent, base), (after, _) = seq
    accepted = []
    for p in cent:
        a = [
            q for q in before if math.dist(q[:2], p[:2]) * scale <= 14 and q[2] >= 0.09
        ]
        b = [q for q in after if math.dist(q[:2], p[:2]) * scale <= 14 and q[2] >= 0.09]
        if not a or not b or p[2] < 0.13 or p[3] < 0.86 or p[4] < 12 or p[5] < 12:
            continue
        for u in a:
            for w in b:
                if (
                    math.hypot(u[0] + w[0] - 2 * p[0], u[1] + w[1] - 2 * p[1]) * scale
                    > 6
                ):
                    continue
                score = (p[2] * u[2] * w[2]) ** (1 / 3) * np.median([u[3], p[3], w[3]])
                if score >= 0.18:
                    accepted.append((score, p))
    if accepted:
        s, p = max(accepted, key=lambda z: z[0])
        if base[2] < 0.5 or s > 0.38 or math.dist(base[:2], p[:2]) * scale < 5:
            return [*p[:2], max(0.5, float(s))]
    return base


def final_decide(seq, scale):
    (bp, b), (cp, c), (ap, a) = seq
    slow = decide(seq, scale)
    if slow != c:
        return slow
    if c[2] < 0.5:
        return c
    # Cross-check a marginal full-frame peak on moving clothing or racquet edges.
    # Either adjacent peaks agree with local flight, or the independent patch verifier agrees.
    adjacent = (
        a[2] >= 0.28
        and b[2] >= 0.28
        and math.hypot(a[0] + b[0] - 2 * c[0], a[1] + b[1] - 2 * c[1]) * scale <= 35
        and max(math.dist(c[:2], z[:2]) * scale for z in (a, b)) <= 180
    )
    patch = any(math.dist(p[:2], c[:2]) * scale < 5 and p[3] >= 0.6 for p in cp)
    if adjacent or patch or c[2] >= 0.86:
        return c
    return [*c[:2], 0.0]
