"""Sim dog camera (tests only): a pinhole render of the sim world from the dog's pose, so camera-driven code (go2agent
search) has frames that change as the dog moves and turns. Sky + floor + every box as a solid block, far to near;
a box with "color": [r, g, b] (e.g. an orange ball stand-in) renders in that colour, others grey.

Camera model (same numbers go2agent/detector.py assumes for the real Go2; the real values are UNVERIFIED):
640 x 360, HFOV 70 deg, square pixels, centred, no pitch, CAM_H above the floor, CAM_FWD ahead of the body origin.
"""
from __future__ import annotations

import io
import math

W, H = 640, 360
HFOV = math.radians(70)
FX = (W / 2) / math.tan(HFOV / 2)
CAM_H = 0.35
CAM_FWD = 0.30
NEAR = 0.05
SKY, FLOOR = (150, 180, 215), (120, 112, 100)


def _faces(b):
    x0, x1 = b["x"] - b["w"] / 2, b["x"] + b["w"] / 2
    y0, y1 = b["y"] - b["h"] / 2, b["y"] + b["h"] / 2
    z1 = float(b.get("height", 0.6))
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    faces = [[(*c[i], 0.0), (*c[(i + 1) % 4], 0.0), (*c[(i + 1) % 4], z1), (*c[i], z1)] for i in range(4)]
    faces.append([(*p, z1) for p in c])
    return faces


def _clip_near(poly):
    """Clip a camera-frame polygon [(fwd, left, up)] to fwd >= NEAR (Sutherland-Hodgman, one plane)."""
    out = []
    for i, p in enumerate(poly):
        q = poly[(i + 1) % len(poly)]
        pin, qin = p[0] >= NEAR, q[0] >= NEAR
        if pin:
            out.append(p)
        if pin != qin:
            t = (NEAR - p[0]) / (q[0] - p[0])
            out.append(tuple(p[k] + (q[k] - p[k]) * t for k in range(3)))
    return out


def render(pose, boxes, quality=80) -> bytes:
    """JPEG of the view from pose (x, y, yaw) in the world frame."""
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (W, H), SKY)
    d = ImageDraw.Draw(im)
    d.rectangle([0, H // 2, W, H], fill=FLOOR)
    x, y, yaw = pose
    cx, cy = x + CAM_FWD * math.cos(yaw), y + CAM_FWD * math.sin(yaw)
    c, s = math.cos(yaw), math.sin(yaw)

    def cam(p):
        dx, dy = p[0] - cx, p[1] - cy
        return (dx * c + dy * s, -dx * s + dy * c, p[2] - CAM_H)  # forward, left, up

    def pix(q):
        return (W / 2 - FX * q[1] / q[0], H / 2 - FX * q[2] / q[0])

    items = []
    for b in boxes:
        col = tuple(int(v) for v in b.get("color", (95, 95, 100)))
        dist = math.hypot(b["x"] - cx, b["y"] - cy)
        for f in _faces(b):
            poly = _clip_near([cam(p) for p in f])
            if len(poly) >= 3:
                depth = sum(q[0] for q in poly) / len(poly)
                shade = 1.0 if all(p[2] > 0 for p in f) else 0.85  # top face a little brighter
                items.append((dist, depth, [pix(q) for q in poly], tuple(int(v * shade) for v in col)))
    for _, _, pts, col in sorted(items, key=lambda i: (-i[0], -i[1])):
        d.polygon(pts, fill=col)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=quality)
    return b.getvalue()
