"""Motion network. Stack five RGB frames along channels to make a
(1, 15, 544, 960) tensor in [0, 1]. Outputs are stride-two heatmaps for
the middle three frames. See ball_replay.py for full tracking and decoding.
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CONTRACT = "ball-heatmap-v2"
INPUT_W, INPUT_H = 960, 544
FRAMES = 5
OUT_FRAMES = 3
STRIDE = 2
HEATMAP_W, HEATMAP_H = INPUT_W // STRIDE, INPUT_H // STRIDE
PAD_VALUE = 114
SIGMA = 1.15
THRESHOLD = 0.5


def canvas_geometry(width, height):
    rotate = height > width
    if rotate:
        width, height = height, width
    scale = min(INPUT_W / width, INPUT_H / height)
    return rotate, scale, (INPUT_W - width * scale) / 2, (INPUT_H - height * scale) / 2


def to_canvas_xy(xy, width, height):
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = xy
    if rotate:
        x, y = height - y, x
    return x * scale + pad_x, y * scale + pad_y


def to_display_xy(xy, width, height):
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = (xy[0] - pad_x) / scale, (xy[1] - pad_y) / scale
    if rotate:
        x, y = y, height - x
    return x, y


def to_canvas(frame):
    """Display frame [H, W, 3] uint8 -> canvas [3, INPUT_H, INPUT_W] uint8."""
    from PIL import Image

    height, width = frame.shape[:2]
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    img = Image.fromarray(frame)
    if rotate:
        img = img.transpose(Image.Transpose.ROTATE_270)
    img = img.resize(
        (round(img.width * scale), round(img.height * scale)), Image.BILINEAR
    )
    canvas = Image.new("RGB", (INPUT_W, INPUT_H), (PAD_VALUE,) * 3)
    canvas.paste(img, (round(pad_x), round(pad_y)))
    return np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1)


def _refine_axis(left, centre, right):
    a = np.log(max(float(left), 1e-6))
    b = np.log(max(float(centre), 1e-6))
    c = np.log(max(float(right), 1e-6))
    k = a - 2.0 * b + c
    if k >= -1e-9:
        return 0.0
    return float(np.clip(0.5 * (a - c) / k, -1.0, 1.0))


def decode_heatmap(heatmap, stride=STRIDE):
    """Heatmap [H, W] -> (x_canvas, y_canvas, confidence)."""
    m = np.asarray(heatmap, dtype=np.float32)
    r, c = divmod(int(m.argmax()), m.shape[1])
    u = c + (
        _refine_axis(m[r, c - 1], m[r, c], m[r, c + 1])
        if 0 < c < m.shape[1] - 1
        else 0.0
    )
    v = r + (
        _refine_axis(m[r - 1, c], m[r, c], m[r + 1, c])
        if 0 < r < m.shape[0] - 1
        else 0.0
    )
    return (u + 0.5) * stride, (v + 0.5) * stride, float(m[r, c])


def decode_top_k(heatmap, k=4, min_conf=0.08, nms_radius=5, stride=STRIDE):
    """Decode top-k distinct peaks [(x_canvas, y_canvas, conf), ...] for multi-hypothesis tracking."""
    m = np.asarray(heatmap, dtype=np.float32).copy()
    orig = np.asarray(heatmap, dtype=np.float32)
    h, w = m.shape
    out = []
    for _ in range(k):
        r, c = divmod(int(m.argmax()), w)
        conf = float(m[r, c])
        if conf < min_conf:
            break
        u = c + (
            _refine_axis(orig[r, c - 1], orig[r, c], orig[r, c + 1])
            if 0 < c < w - 1
            else 0.0
        )
        v = r + (
            _refine_axis(orig[r - 1, c], orig[r, c], orig[r + 1, c])
            if 0 < r < h - 1
            else 0.0
        )
        out.append(((u + 0.5) * stride, (v + 0.5) * stride, conf))
        m[
            max(0, r - nms_radius) : min(h, r + nms_radius + 1),
            max(0, c - nms_radius) : min(w, c + nms_radius + 1),
        ] = 0.0
    return out


def _conv(c_in, c_out, kernel=3, stride=1, groups=1, act=True):
    layers = [
        nn.Conv2d(c_in, c_out, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
    ]
    if act:
        layers.append(nn.SiLU(inplace=True))
    return nn.Sequential(*layers)


class SEBlock(nn.Module):
    def __init__(self, c, ratio=4):
        super().__init__()
        mid = max(8, c // ratio)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class MBConv(nn.Module):
    def __init__(self, c_in, c_out, stride=1, expand=3, se=True):
        super().__init__()
        mid = c_in * expand
        self.skip = stride == 1 and c_in == c_out
        layers = [
            _conv(c_in, mid, 1),
            _conv(mid, mid, 3, stride, groups=mid),
        ]
        if se:
            layers.append(SEBlock(mid))
        layers.append(_conv(mid, c_out, 1, act=False))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.body(x) if self.skip else self.body(x)


class MotionAttentionStem(nn.Module):
    """TrackNetV4-inspired multi-scale motion attention from explicit temporal differences.

    Takes 21 explicit temporal difference channels (4 adjacent diffs + 2 wide diffs +
    1 center-vs-outer background diff) and emits spatial attention maps at strides 2, 4, 8
    plus a stride-2 motion feature embedding.
    """

    def __init__(self, c2, c4, c8):
        super().__init__()
        self.m2 = nn.Sequential(
            _conv(21, c2, 3, 2), _conv(c2, c2, 3, groups=c2), _conv(c2, c2, 1)
        )
        self.g2 = nn.Sequential(nn.Conv2d(c2, c2, 1), nn.Sigmoid())
        self.m4 = nn.Sequential(
            _conv(c2, c4, 3, 2), _conv(c4, c4, 3, groups=c4), _conv(c4, c4, 1)
        )
        self.g4 = nn.Sequential(nn.Conv2d(c4, c4, 1), nn.Sigmoid())
        self.m8 = nn.Sequential(
            _conv(c4, c8, 3, 2), _conv(c8, c8, 3, groups=c8), _conv(c8, c8, 1)
        )
        self.g8 = nn.Sequential(nn.Conv2d(c8, c8, 1), nn.Sigmoid())

    def forward(self, diffs):
        f2 = self.m2(diffs)
        f4 = self.m4(f2)
        f8 = self.m8(f4)
        return f2, self.g2(f2), self.g4(f4), self.g8(f8)


class BallNetV2(nn.Module):
    def __init__(self, width=1.0):
        super().__init__()

        def ch(n):
            return max(16, int(round(n * width / 8)) * 8)

        c2, c4, c8, c16, c32 = ch(24), ch(48), ch(80), ch(128), ch(192)
        # Appearance + motion joint stem (15 RGB + 21 diff = 36 ch)
        self.motion_branch = MotionAttentionStem(c2, c4, c8)
        self.stem = nn.Sequential(
            _conv(36, c2, 3, 2), MBConv(c2, c2, expand=2, se=False)
        )
        self.s4 = nn.Sequential(
            _conv(c2, c4, 3, 2), MBConv(c4, c4, expand=2), MBConv(c4, c4, expand=2)
        )
        self.s8 = nn.Sequential(
            MBConv(c4, c8, stride=2, expand=3),
            MBConv(c8, c8, expand=3),
            MBConv(c8, c8, expand=3),
        )
        self.s16 = nn.Sequential(
            MBConv(c8, c16, stride=2, expand=3),
            MBConv(c16, c16, expand=3),
            MBConv(c16, c16, expand=3),
        )
        self.s32 = nn.Sequential(
            MBConv(c16, c32, stride=2, expand=3), MBConv(c32, c32, expand=3)
        )

        # High-resolution FPN decoder back to stride 2
        self.l32 = _conv(c32, c8, 1)
        self.l16 = _conv(c16, c8, 1)
        self.l8 = _conv(c8, c8, 1)
        self.d16 = MBConv(c8, c8, expand=2)
        self.d8 = MBConv(c8, c8, expand=2)
        self.up4 = _conv(c8, c4, 1)
        self.d4 = MBConv(c4, c4, expand=2)
        self.up2 = _conv(c4, c2, 1)
        self.d2 = MBConv(c2, c2, expand=2, se=False)
        self.head = nn.Sequential(
            _conv(c2, c2, 3, groups=c2),
            _conv(c2, c2, 1),
            nn.Conv2d(c2, OUT_FRAMES, 1),
        )
        nn.init.constant_(self.head[-1].bias, -6.0)

    def _compute_diffs(self, x):
        # x: [N, 15, H, W] -> 5 RGB frames
        f0, f1, f2, f3, f4 = x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:12], x[:, 12:15]
        # Adjacent diffs (4 * 3 = 12) + wide diffs (2 * 3 = 6) + center-vs-outer (3) = 21 ch
        return torch.cat(
            [
                f1 - f0,
                f2 - f1,
                f3 - f2,
                f4 - f3,
                f2 - f0,
                f4 - f2,
                f2 - 0.5 * (f0 + f4),
            ],
            dim=1,
        )

    def forward_logits(self, x):
        diffs = self._compute_diffs(x)
        mf2, g2, g4, g8 = self.motion_branch(diffs)
        joint = torch.cat([x, diffs], dim=1)

        f2 = self.stem(joint)
        f2 = f2 * (1.0 + g2) + 0.5 * mf2
        f4 = self.s4(f2) * (1.0 + g4)
        f8 = self.s8(f4) * (1.0 + g8)
        f16 = self.s16(f8)
        f32 = self.s32(f16)

        p = self.d16(
            self.l16(f16)
            + F.interpolate(self.l32(f32), scale_factor=2.0, mode="nearest")
        )
        p = self.d8(self.l8(f8) + F.interpolate(p, scale_factor=2.0, mode="nearest"))
        p = self.d4(f4 + F.interpolate(self.up4(p), scale_factor=2.0, mode="nearest"))
        p = self.d2(f2 + F.interpolate(self.up2(p), scale_factor=2.0, mode="nearest"))
        return self.head(p)

    def forward(self, x):
        return torch.sigmoid(self.forward_logits(x))


def build_model(width=1.0):
    return BallNetV2(width=width)
