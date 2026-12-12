"""Local fast detector (no API call): HSV colour blobs for simple colour words ("orange ball", "red box").

`target_from_text("find the orange ball ...")` -> Target(colour="orange", shape="ball") or None when no simple
colour is named (then the caller says "use camera_frames": Claude looks itself).
`detect(jpeg, target)` -> list of Hit (best first): bbox, centre, area fraction, fill, a score, and a bearing / range
estimate from the camera model below.

Sanity checks per blob: area 0.03 %..30 % of the frame, fill (blob px / bbox px) >= 0.35, aspect 0.25..4; "ball"
wants aspect 0.55..1.8 and fill >= 0.5 (a disc fills 0.785). Score = fill x saturation x size term.

Camera model (real Go2 front camera, all UNVERIFIED; the sim camera go2hub/simcam.py uses the same): HFOV 70 deg on
the full width, centred, no pitch, CAM_H 0.35 m above the floor, CAM_FWD 0.30 m ahead of the body origin.
Range: ground-plane from the blob's bottom row (needs the object to sit on the floor below the horizon), else from
the object's assumed size (ball 0.20 m, box 0.30 m, other 0.30 m). Both are rough: +-30 % or worse; Claude confirms
on the frame and the approach stops 1 m short anyway.
"""
from __future__ import annotations

import io
import math
import re
from dataclasses import asdict, dataclass

import numpy as np

HFOV = math.radians(70)
CAM_H = 0.35
CAM_FWD = 0.30
WORK_W = 160  # detection runs on a 160 px wide copy

# hue in degrees [lo, hi) (wraps when lo > hi), min saturation, min value (0..1)
COLOURS = {
    "red": ((345, 12), 0.45, 0.25),
    "orange": ((12, 38), 0.5, 0.35),
    "yellow": ((40, 68), 0.45, 0.35),
    "green": ((75, 165), 0.35, 0.2),
    "cyan": ((165, 200), 0.35, 0.25),
    "blue": ((200, 255), 0.4, 0.2),
    "purple": ((255, 300), 0.3, 0.2),
    "pink": ((300, 345), 0.3, 0.4),
}
ALIASES = {"violet": "purple", "magenta": "pink", "teal": "cyan", "gold": "yellow", "lime": "green"}
SIZES = {"ball": 0.20, "box": 0.30, "cone": 0.30, "bottle": 0.25, "toy": 0.20}


@dataclass
class Target:
    colour: str
    shape: str | None = None  # "ball", "box", ...
    text: str = ""

    def label(self) -> str:
        return f"{self.colour} {self.shape or 'object'}"


@dataclass
class Hit:
    colour: str
    bbox: tuple  # x0, y0, x1, y1 in frame pixels
    cx: float
    cy: float
    area_frac: float
    fill: float
    score: float
    bearing_deg: float  # + = left of the camera axis
    range_m: float | None
    range_src: str  # "ground" | "size" | "none"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = [int(v) for v in self.bbox]
        for k in ("cx", "cy", "area_frac", "fill", "score", "bearing_deg"):
            d[k] = round(float(d[k]), 4 if k in ("area_frac",) else 2)
        d["range_m"] = None if self.range_m is None else round(self.range_m, 2)
        return d


def target_from_text(text: str) -> Target | None:
    words = re.findall(r"[a-z]+", (text or "").lower())
    colour = None
    for w in words:
        w = ALIASES.get(w, w)
        if w in COLOURS:
            colour = w
            break
    if colour is None:
        return None
    shape = next((w.rstrip("s") for w in words if w.rstrip("s") in SIZES), None)
    return Target(colour, shape, text)


def _hsv(rgb: np.ndarray):
    """rgb uint8 (h, w, 3) -> hue degrees, saturation 0..1, value 0..1."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx, mn = f.max(-1), f.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    h = np.zeros_like(mx)
    dd = np.maximum(d, 1e-6)
    h = np.where(mx == r, (60 * (g - b) / dd) % 360, h)
    h = np.where(mx == g, 60 * (b - r) / dd + 120, h)
    h = np.where(mx == b, 60 * (r - g) / dd + 240, h)
    h = np.where(d < 1e-6, 0, h)
    return h, s, mx


def colour_mask(rgb: np.ndarray, colour: str) -> np.ndarray:
    (lo, hi), smin, vmin = COLOURS[colour]
    h, s, v = _hsv(rgb)
    hue = (h >= lo) & (h < hi) if lo < hi else (h >= lo) | (h < hi)
    return hue & (s >= smin) & (v >= vmin)


def _components(mask: np.ndarray):
    """4-connected components of a small bool mask -> list of (ys, xs) index arrays."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    out = []
    ys0, xs0 = np.nonzero(mask)
    n = 0
    for y0, x0 in zip(ys0.tolist(), xs0.tolist()):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        py, px = [], []
        while stack:
            y, x = stack.pop()
            py.append(y)
            px.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = n
                    stack.append((ny, nx))
        out.append((np.array(py), np.array(px)))
    return out


def _range(target: Target | None, x0, y1, x1, W, H):
    fx = (W / 2) / math.tan(HFOV / 2)
    below = (y1 - H / 2) / fx  # tan of the angle below the horizon of the blob's bottom edge
    if below > math.tan(math.radians(2)):
        r = CAM_H / below
        if 0.2 <= r <= 12:
            return r, "ground"
    size = SIZES.get(target.shape if target else None, 0.30)
    wpx = max(1.0, x1 - x0)
    r = size * fx / wpx
    if 0.2 <= r <= 12:
        return r, "size"
    return None, "none"


def detect(jpeg_or_rgb, target: Target, max_hits: int = 3) -> list[Hit]:
    from PIL import Image

    if isinstance(jpeg_or_rgb, (bytes, bytearray)):
        im = Image.open(io.BytesIO(jpeg_or_rgb)).convert("RGB")
    elif isinstance(jpeg_or_rgb, Image.Image):
        im = jpeg_or_rgb.convert("RGB")
    else:
        im = Image.fromarray(np.asarray(jpeg_or_rgb, np.uint8))
    W, H = im.size
    sc = WORK_W / W
    small = np.asarray(im.resize((WORK_W, max(1, round(H * sc))), Image.BILINEAR))
    mask = colour_mask(small, target.colour)
    sh, sw = mask.shape
    total = float(sh * sw)
    _, s_img, _ = _hsv(small)
    hits = []
    for ys, xs in _components(mask):
        area = len(ys) / total
        if not (0.0003 <= area <= 0.30) or len(ys) < 3:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        bw, bh = x1 - x0, y1 - y0
        fill = len(ys) / float(bw * bh)
        aspect = bw / float(bh)
        if fill < 0.35 or not (0.25 <= aspect <= 4.0):
            continue
        if target.shape == "ball" and (fill < 0.5 or not (0.55 <= aspect <= 1.8)):
            continue
        sat = float(s_img[ys, xs].mean())
        score = fill * sat * min(1.0, math.sqrt(area / 0.002))
        X0, X1, Y0, Y1 = x0 / sc, x1 / sc, y0 / sc, y1 / sc
        cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
        fx = (W / 2) / math.tan(HFOV / 2)
        bearing = math.degrees(math.atan2(W / 2 - cx, fx))
        r, src = _range(target, X0, Y1, X1, W, H)
        if r is not None and src == "ground":
            r /= math.cos(math.radians(bearing))  # forward distance -> distance along the bearing
        hits.append(Hit(target.colour, (X0, Y0, X1, Y1), cx, cy, area, fill, score, bearing, r, src))
    hits.sort(key=lambda h: -h.score)
    return hits[:max_hits]


def world_xy(pose: dict, hit: Hit) -> tuple[float, float] | None:
    """Odom (x, y) of a hit seen from dog pose {x, y, yaw} (None without a range)."""
    if hit.range_m is None:
        return None
    yaw = float(pose.get("yaw", 0.0))
    cx = float(pose["x"]) + CAM_FWD * math.cos(yaw)
    cy = float(pose["y"]) + CAM_FWD * math.sin(yaw)
    a = yaw + math.radians(hit.bearing_deg)
    return cx + hit.range_m * math.cos(a), cy + hit.range_m * math.sin(a)
