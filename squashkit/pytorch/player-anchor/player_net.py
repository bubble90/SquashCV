"""Player anchor network. The checkpoint includes fine-tuned MobileNetV4 weights.
Supply an RGB tensor in [0, 1] of shape (1, 3, 288, 512). The five outputs
are body heatmap, foot heatmap, torso-to-floor offset, box size and features.
Use the four localization outputs in player_inference.py for Replay.
"""

import numpy as np
import timm
import torch
from torch import nn
import torch.nn.functional as F

CONTRACT = "player-anchor-v1"
INPUT_W, INPUT_H = 512, 288
STRIDE = 4
HM_W, HM_H = INPUT_W // STRIDE, INPUT_H // STRIDE  # 128 x 72
PAD_VALUE = 114
REID_DIM = 64


def canvas_geometry(width, height):
    rotate = height > width
    if rotate:
        width, height = height, width
    scale = min(INPUT_W / width, INPUT_H / height)
    return (
        rotate,
        scale,
        (INPUT_W - width * scale) / 2.0,
        (INPUT_H - height * scale) / 2.0,
    )


def to_canvas_xy(xy, width, height):
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = float(xy[0]), float(xy[1])
    if rotate:
        x, y = height - y, x
    return x * scale + pad_x, y * scale + pad_y


def to_display_xy(xy, width, height):
    rotate, scale, pad_x, pad_y = canvas_geometry(width, height)
    x, y = (float(xy[0]) - pad_x) / scale, (float(xy[1]) - pad_y) / scale
    if rotate:
        x, y = y, height - x
    return x, y


def to_canvas_box(box, width, height):
    """[x1, y1, x2, y2] display -> [cx, cy, bw, bh] canvas."""
    p1 = to_canvas_xy((box[0], box[1]), width, height)
    p2 = to_canvas_xy((box[2], box[3]), width, height)
    x1, x2 = min(p1[0], p2[0]), max(p1[0], p2[0])
    y1, y2 = min(p1[1], p2[1]), max(p1[1], p2[1])
    return 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(1.0, x2 - x1), max(1.0, y2 - y1)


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


def _conv_bn_act(c_in, c_out, k=3, s=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, s, k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


class SepBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            _conv_bn_act(c, c, 3, 1, groups=c),
            _conv_bn_act(c, c, 1, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class SquashPlayerNet(nn.Module):
    def __init__(
        self,
        backbone_name="mobilenetv4_conv_medium.e500_r256_in1k",
        pretrained=False,
        fpn_dim=128,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.fpn_dim = fpn_dim
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        chs = (
            self.backbone.feature_info.channels()
        )  # e.g. [48, 80, 160, 960] for mobilenetv4_conv_medium

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

        # Top-down FPN fusion back to stride 4 (72 x 128)
        self.lat5 = _conv_bn_act(chs[3], fpn_dim, 1)
        self.lat4 = _conv_bn_act(chs[2], fpn_dim, 1)
        self.lat3 = _conv_bn_act(chs[1], fpn_dim, 1)
        self.lat2 = _conv_bn_act(chs[0], fpn_dim, 1)

        self.fuse4 = SepBlock(fpn_dim)
        self.fuse3 = SepBlock(fpn_dim)
        self.fuse2 = nn.Sequential(SepBlock(fpn_dim), SepBlock(fpn_dim))

        # Task heads
        self.body_head = nn.Sequential(
            _conv_bn_act(fpn_dim, 64, 3), nn.Conv2d(64, 1, 1)
        )
        self.foot_head = nn.Sequential(
            _conv_bn_act(fpn_dim, 64, 3), nn.Conv2d(64, 1, 1)
        )
        self.offset_head = nn.Sequential(
            _conv_bn_act(fpn_dim, 64, 3), nn.Conv2d(64, 2, 1)
        )
        self.wh_head = nn.Sequential(_conv_bn_act(fpn_dim, 64, 3), nn.Conv2d(64, 2, 1))
        # Clothing/body Re-ID head (uses lower-stride appearance + context)
        self.reid_head = nn.Sequential(
            _conv_bn_act(fpn_dim, 128, 3),
            SepBlock(128),
            nn.Conv2d(128, REID_DIM, 1),
        )

        nn.init.constant_(self.body_head[-1].bias, -4.5)
        nn.init.constant_(self.foot_head[-1].bias, -4.5)

    def forward_raw(self, x):
        xn = (x - self.mean) / self.std
        c2, c3, c4, c5 = self.backbone(xn)
        p5 = self.lat5(c5)
        p4 = self.fuse4(
            self.lat4(c4)
            + F.interpolate(
                p5, size=c4.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p3 = self.fuse3(
            self.lat3(c3)
            + F.interpolate(
                p4, size=c3.shape[-2:], mode="bilinear", align_corners=False
            )
        )
        p2 = self.fuse2(
            self.lat2(c2)
            + F.interpolate(
                p3, size=c2.shape[-2:], mode="bilinear", align_corners=False
            )
        )

        body_logits = self.body_head(p2)
        foot_logits = self.foot_head(p2)
        body_to_foot = self.offset_head(p2)
        raw_wh = self.wh_head(p2)
        box_wh = (
            torch.relu(raw_wh) + torch.log1p(torch.exp(-torch.abs(raw_wh)))
            if not self.training
            else F.softplus(raw_wh)
        )
        reid = F.normalize(self.reid_head(p2), p=2, dim=1, eps=1e-6)
        return body_logits, foot_logits, body_to_foot, box_wh, reid

    def forward(self, x):
        body_logits, foot_logits, body_to_foot, box_wh, reid = self.forward_raw(x)
        return (
            torch.sigmoid(body_logits),
            torch.sigmoid(foot_logits),
            body_to_foot,
            box_wh,
            reid,
        )


def _refine(m, r, c):
    h, w = m.shape

    def axis(a, b, d):
        la, lb, lc = (
            np.log(max(float(a), 1e-6)),
            np.log(max(float(b), 1e-6)),
            np.log(max(float(d), 1e-6)),
        )
        k = la - 2.0 * lb + lc
        return 0.0 if k >= -1e-9 else float(np.clip(0.5 * (la - lc) / k, -1.0, 1.0))

    u = c + (axis(m[r, c - 1], m[r, c], m[r, c + 1]) if 0 < c < w - 1 else 0.0)
    v = r + (axis(m[r - 1, c], m[r, c], m[r + 1, c]) if 0 < r < h - 1 else 0.0)
    return (u + 0.5) * STRIDE, (v + 0.5) * STRIDE


def decode_players(
    body_hm,
    foot_hm,
    body_to_foot,
    box_wh,
    reid_map,
    width,
    height,
    lock_inv=None,
    body_thr=0.30,
    foot_snap_thr=0.25,
    max_players=2,
):
    """Dual-anchor decoder fusing body-center detection + snapped floor footpoint + Re-ID embedding.

    1. Detect on-court Player bodies from body_hm (immune to foot occlusion!).
    2. Regress each Player's floor footpoint via body_to_foot.
    3. Snap to the nearest strong foot_hm peak within a local radius (sub-pixel shoe precision!).
    4. Filter strictly to court floor via Court Lock (if provided) and deduplicate.
    5. Extract the 64-D non-biometric clothing Re-ID embedding pooled over torso/shorts cells!
    """
    bhm = np.asarray(body_hm, dtype=np.float32).copy()
    bhm_orig = np.asarray(body_hm, dtype=np.float32)
    fhm = np.asarray(foot_hm, dtype=np.float32)
    off = np.asarray(body_to_foot, dtype=np.float32)
    wh = np.asarray(box_wh, dtype=np.float32)
    reid = np.asarray(reid_map, dtype=np.float32)  # [64, H, W]
    H, W = bhm.shape

    # Collect top-6 body candidates (allowing Court Lock to drop bystanders if any survive)
    raw = []
    for _ in range(6):
        r, c = divmod(int(bhm.argmax()), W)
        conf = float(bhm[r, c])
        if conf < body_thr:
            break
        bx, by = _refine(bhm_orig, r, c)
        # Regressed footpoint in canvas coords
        dx, dy = float(off[0, r, c]) * INPUT_W, float(off[1, r, c]) * INPUT_H
        fx_reg, fy_reg = bx + dx, by + dy
        bw, bh = float(wh[0, r, c]) * INPUT_W, float(wh[1, r, c]) * INPUT_H

        # Local snap to foot_hm peak around regressed footpoint
        fc_est = int(np.clip(round(fx_reg / STRIDE - 0.5), 0, W - 1))
        fr_est = int(np.clip(round(fy_reg / STRIDE - 0.5), 0, H - 1))
        rad_x = max(3, int(round(0.22 * bw / STRIDE)))
        rad_y = max(3, int(round(0.18 * bh / STRIDE)))
        r0, r1 = max(0, fr_est - rad_y), min(H, fr_est + rad_y + 1)
        c0, c1 = max(0, fc_est - rad_x), min(W, fc_est + rad_x + 1)
        win = fhm[r0:r1, c0:c1]
        if win.size > 0 and float(win.max()) >= foot_snap_thr:
            wr, wc = divmod(int(win.argmax()), win.shape[1])
            fr_best, fc_best = r0 + wr, c0 + wc
            fx_snap, fy_snap = _refine(fhm, fr_best, fc_best)
            # Blend heavily toward snapped foot peak when confident
            alpha = min(1.0, (float(win[wr, wc]) - foot_snap_thr) / 0.30)
            fx = alpha * fx_snap + (1.0 - alpha) * fx_reg
            fy = alpha * fy_snap + (1.0 - alpha) * fy_reg
            foot_conf = float(win[wr, wc])
        else:
            fx, fy = fx_reg, fy_reg
            foot_conf = 0.0

        # Non-biometric clothing embedding: pool 3x3 around torso center (strictly below head/neck!)
        emb = reid[
            :, max(0, r - 1) : min(H, r + 2), max(0, c - 1) : min(W, c + 2)
        ].mean(axis=(1, 2))
        emb = emb / max(1e-6, float(np.linalg.norm(emb)))

        foot_disp = to_display_xy((fx, fy), width, height)
        body_disp = to_display_xy((bx, by), width, height)

        floor_m = None
        if lock_inv is not None:
            p = lock_inv @ np.array([foot_disp[0], foot_disp[1], 1.0])
            floor_m = (p[:2] / p[2]).tolist()
            # Strictly reject off-court bystanders & side-wall mirror reflections
            if not (-0.35 <= floor_m[0] <= 6.75 and -0.35 <= floor_m[1] <= 9.95):
                bhm[max(0, r - 3) : min(H, r + 4), max(0, c - 3) : min(W, c + 4)] = 0.0
                continue

        raw.append(
            {
                "foot": [float(foot_disp[0]), float(foot_disp[1])],
                "body": [float(body_disp[0]), float(body_disp[1])],
                "floor": floor_m,
                "box_canvas": [
                    float(bx - bw / 2),
                    float(by - bh / 2),
                    float(bx + bw / 2),
                    float(by + bh / 2),
                ],
                "conf": conf,
                "foot_conf": foot_conf,
                "emb": emb.tolist(),
            }
        )
        # Suppress NMS around body center (tight enough to allow two crossing players!)
        bhm[max(0, r - 2) : min(H, r + 3), max(0, c - 2) : min(W, c + 3)] = 0.0

    # Deduplicate detections whose floor points & bodies are identical
    kept = []
    for d in raw:
        dup = False
        for k in kept:
            body_dist = np.hypot(
                d["body"][0] - k["body"][0], d["body"][1] - k["body"][1]
            )
            if body_dist < 0.025 * max(width, height):
                dup = True
                break
            if d["floor"] is not None and k["floor"] is not None:
                if (
                    np.hypot(
                        d["floor"][0] - k["floor"][0], d["floor"][1] - k["floor"][1]
                    )
                    < 0.22
                ):
                    dup = True
                    break
        if not dup:
            kept.append(d)
        if len(kept) >= max_players:
            break
    return kept


def build_model(
    backbone="mobilenetv4_conv_medium.e500_r256_in1k", pretrained=False, fpn_dim=128
):
    return SquashPlayerNet(
        backbone_name=backbone, pretrained=pretrained, fpn_dim=fpn_dim
    )
