"""Top-down map PNG that Claude reasons on (tool `map_image`). Odom frame, metres.

Layers, bottom to top: unknown (mid grey) / known floor (white) from the hub's merged map cloud and the brake grid;
camera coverage ("seen" by memory) as a light green tint; obstacles (black); the metre grid with labels on every
edge (every 1 m, 2 m or 5 m depending on the extent); DimOS's current path (blue); tagged places (blue dots + name);
memory search hits (purple, numbered h1..); viewpoints already visited (orange, numbered) and planned (orange ring);
detector / found target (red star); the dog (red arrow = heading).
A legend strip at the bottom says what each colour is and the frame. +x right, +y up.
"""
from __future__ import annotations

import base64
import io
import math

import numpy as np

PX_MAX = 1150  # longest side of the map area (the API scales images to 1568 px max: stays sharp)
MARGIN = 34
LEGEND_H = 52
MIN_SPAN = 8.0  # m
MAX_SPAN = 40.0


def _font(size):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def cloud_to_odom(cloud: dict | None) -> np.ndarray | None:
    """/map/cloud json -> (n, 3) float32 points in odom (None if absent / no T_M_odom)."""
    if not cloud or not cloud.get("count") or not cloud.get("T_M_odom"):
        return None
    try:
        pts = np.frombuffer(base64.b64decode(cloud["data"]), dtype="<f2").astype(np.float32).reshape(-1, 3)
    except (ValueError, KeyError):
        return None
    T = cloud["T_M_odom"]
    c, s = math.cos(T["yaw"]), math.sin(T["yaw"])
    d = pts[:, :2] - [T["x"], T["y"]]
    xy = np.c_[d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c]
    return np.c_[xy, pts[:, 2] - T.get("z", 0.0)].astype(np.float32)


def grid_cells(grid: dict | None):
    """hub `grid` msg -> (state[h, w] rows = y, res, ox, oy) or None. 0 unknown, 1 free, 2 occupied."""
    if not grid or grid.get("enc") != "u8-b64":
        return None
    a = np.frombuffer(base64.b64decode(grid["data"]), np.uint8).reshape(grid["h"], grid["w"])
    return a, float(grid["res"]), float(grid["origin"][0]), float(grid["origin"][1])


def coverage_cells(cov: dict | None):
    """/memory/coverage json -> (seen[h, w] rows = y, res, ox, oy) or None (layout as the grid msg). Frame: the
    brief says "same grid frame/extent as the map cloud" = M unless the json says "frame": "odom"."""
    if not cov or "b64" not in cov:
        return None
    try:
        a = np.frombuffer(base64.b64decode(cov["b64"]), np.uint8).reshape(cov["h"], cov["w"])
    except (ValueError, KeyError):
        return None
    return a > 0, float(cov["res"]), float(cov["origin"][0]), float(cov["origin"][1])


def _local_ground(pts: np.ndarray, cell: float = 0.25, win: int = 4) -> np.ndarray:
    """Per point, the ground height around it: the lowest point within about win * cell metres (a yard slopes,
    and the map's ground is not one number)."""
    ij = np.floor(pts[:, :2] / cell).astype(np.int64)
    ij -= ij.min(0)
    h, w = int(ij[:, 1].max()) + 1, int(ij[:, 0].max()) + 1
    # each cell's median height (a stray low return does not drag the ground down), then the lowest median nearby
    key = ij[:, 1] * w + ij[:, 0]
    o = np.lexsort((pts[:, 2], key))
    ks, zs = key[o], pts[o, 2]
    starts = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    ends = np.r_[starts[1:], len(ks)]
    zmin = np.full((h, w), np.inf)
    zmin.flat[ks[starts]] = zs[(starts + ends) // 2]
    g = zmin.copy()
    for _ in range(win):  # grow the minimum outward: a min filter of (2 win + 1) cells
        p = np.pad(g, 1, constant_values=np.inf)
        g = np.minimum.reduce([p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    return g[ij[:, 1], ij[:, 0]]


def render(pose: dict | None, *, grid=None, cloud=None, coverage=None, places=(), hits=(), viewpoints=(),
           planned=(), path=(), target=None, ground_z: float | None = None, title: str = "",
           cameras=(), walls=()) -> tuple[bytes, dict]:
    """PNG bytes + meta {x0, y0, x1, y1, px_per_m} of the drawn extent. cameras: extcams.placed() dicts (odom):
    each with a pos gets an icon + view cone, each with a footprint its ground polygon, labelled."""
    from PIL import Image, ImageDraw

    pts = cloud_to_odom(cloud)
    g = grid_cells(grid)
    cv = coverage_cells(coverage)
    cov_T = None
    if cv is not None and str((coverage or {}).get("frame", "M")).upper() == "M":
        cov_T = (cloud or {}).get("T_M_odom") or (coverage or {}).get("T_M_odom")
        if cov_T is None:
            cv = None  # cannot place an M grid without T_M_odom: leave coverage out rather than draw it wrong
    # extent: everything we know + everything we draw
    xs, ys = [], []
    if pose:
        xs.append(pose["x"]), ys.append(pose["y"])
    for seq in (places, hits, viewpoints, planned):
        for p in seq:
            xs.append(float(p["x"])), ys.append(float(p["y"]))
    for c in cameras:
        for p in ([c["pos"]] if c.get("pos") else []) + list(c.get("footprint") or []):
            xs.append(float(p["x"])), ys.append(float(p["y"]))
    if target:
        xs.append(target["x"]), ys.append(target["y"])
    if pts is not None and len(pts):
        lo, hi = np.percentile(pts[:, :2], [1, 99], axis=0)
        xs += [lo[0], hi[0]]
        ys += [lo[1], hi[1]]
    for c in (g, cv if cov_T is None else None):  # an M-frame coverage grid does not set the odom extent
        if c is not None:
            a, res, ox, oy = c
            jj, ii = np.nonzero(a)
            if len(ii):
                xs += [ox + ii.min() * res, ox + (ii.max() + 1) * res]
                ys += [oy + jj.min() * res, oy + (jj.max() + 1) * res]
    if not xs:
        xs, ys = [0.0], [0.0]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    sx = min(MAX_SPAN, max(MIN_SPAN, max(xs) - min(xs) + 2.0))
    sy = min(MAX_SPAN, max(MIN_SPAN, max(ys) - min(ys) + 2.0))
    if pose and (abs(pose["x"] - cx) > sx / 2 - 1 or abs(pose["y"] - cy) > sy / 2 - 1):
        cx, cy = pose["x"], pose["y"]  # extent capped: keep the dog in view
    x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
    ppm = PX_MAX / max(sx, sy)
    W, H = int(sx * ppm), int(sy * ppm)

    def P(x, y):
        return (MARGIN + (x - x0) * ppm, MARGIN + (y1 - y) * ppm)

    base = np.full((H, W, 3), 150, np.uint8)  # unknown
    jj, ii = np.mgrid[0:H, 0:W]
    wx = x0 + (ii + 0.5) / ppm
    wy = y1 - (jj + 0.5) / ppm

    def sample(c, T=None):
        a, res, ox, oy = c
        px, py = wx, wy
        if T is not None:  # grid in M: M = Rz(yaw) * odom + t
            cs, sn = math.cos(T["yaw"]), math.sin(T["yaw"])
            px, py = cs * wx - sn * wy + T["x"], sn * wx + cs * wy + T["y"]
        i = np.floor((px - ox) / res).astype(int)
        j = np.floor((py - oy) / res).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < a.shape[1]) & (j < a.shape[0])
        out = np.zeros((H, W), a.dtype)
        out[ok] = a[j[ok], i[ok]]
        return out

    occ = np.zeros((H, W), bool)
    known = np.zeros((H, W), bool)
    if pts is not None and len(pts):
        cell = max(1, int(round(0.1 * ppm)))
        i = ((pts[:, 0] - x0) * ppm).astype(int)
        j = ((y1 - pts[:, 1]) * ppm).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < W) & (j < H)
        hgt = pts[:, 2] - _local_ground(pts)  # 12-18: one ground level for a sloped yard made the floor "obstacle"
        for sel, arr in ((ok, known), (ok & (hgt > 0.1) & (hgt < 1.6), occ)):
            for di in range(cell):
                for dj in range(cell):
                    ii2, jj2 = np.clip(i[sel] + di, 0, W - 1), np.clip(j[sel] + dj, 0, H - 1)
                    arr[jj2, ii2] = True
    if g is not None:
        st = sample(g)
        known |= st > 0
        occ |= st == 2
    base[known] = 255
    if cv is not None:
        # 12-18: a green tint over everything the camera saw covered the whole yard by mid-run and hid floor vs
        # wall. Now the floor the cameras have NOT looked at yet stands out (pale yellow); looked-at floor is white.
        seen = sample(cv, cov_T).astype(bool)
        base[known & ~seen & ~occ] = (255, 236, 160)
    base[occ] = (20, 20, 20)

    im = Image.new("RGB", (W + 2 * MARGIN, H + 2 * MARGIN + LEGEND_H), (255, 255, 255))
    im.paste(Image.fromarray(base), (MARGIN, MARGIN))
    d = ImageDraw.Draw(im)
    f, fs, fb = _font(15), _font(13), _font(17)
    # grid
    step = 1 if max(sx, sy) <= 14 else 2 if max(sx, sy) <= 30 else 5
    for gx in range(math.ceil(x0), math.floor(x1) + 1):
        X, _ = P(gx, 0)
        major = gx % step == 0
        d.line([(X, MARGIN), (X, MARGIN + H)], fill=(110, 110, 230) if gx == 0 else (205, 205, 225) if major else (232, 232, 240), width=1)
        if major:
            d.text((X, MARGIN - 4), f"{gx}", fill=(40, 40, 120), font=fs, anchor="ms")
            d.text((X, MARGIN + H + 4), f"{gx}", fill=(40, 40, 120), font=fs, anchor="mt")
    for gy in range(math.ceil(y0), math.floor(y1) + 1):
        _, Y = P(0, gy)
        major = gy % step == 0
        d.line([(MARGIN, Y), (MARGIN + W, Y)], fill=(110, 110, 230) if gy == 0 else (205, 205, 225) if major else (232, 232, 240), width=1)
        if major:
            d.text((MARGIN - 4, Y), f"{gy}", fill=(40, 40, 120), font=fs, anchor="rm")
            d.text((MARGIN + W + 4, Y), f"{gy}", fill=(40, 40, 120), font=fs, anchor="lm")
    d.rectangle([MARGIN, MARGIN, MARGIN + W, MARGIN + H], outline=(60, 60, 60))
    # path
    if path and len(path) >= 2:
        d.line([P(float(a), float(b)) for a, b in path], fill=(30, 110, 255), width=3)
    # fixed external cameras: footprint (tinted), view cone, icon, name
    if cameras:
        ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        for c in cameras:
            if c.get("footprint"):
                od.polygon([P(p["x"], p["y"]) for p in c["footprint"]], fill=(0, 170, 200, 45))
        im.paste(Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"))
        d = ImageDraw.Draw(im)
        for c in cameras:
            if c.get("footprint"):
                fp = [P(p["x"], p["y"]) for p in c["footprint"]]
                d.line(fp + [fp[0]], fill=(0, 130, 160), width=2)
            pos = c.get("pos")
            if not pos:
                X, Y = P(sum(p["x"] for p in c["footprint"]) / len(c["footprint"]),
                         sum(p["y"] for p in c["footprint"]) / len(c["footprint"]))
                d.text((X, Y), str(c.get("name") or c.get("id"))[:24], fill=(0, 100, 130), font=f, anchor="mm",
                       stroke_width=2, stroke_fill=(255, 255, 255))
                continue
            X, Y = P(pos["x"], pos["y"])
            if c.get("heading_deg") is not None:
                a = math.radians(c["heading_deg"])
                half = math.radians((c.get("hfov_deg") or 70) / 2)
                reach = max([math.hypot(p["x"] - pos["x"], p["y"] - pos["y"]) for p in c.get("footprint") or []] or [5.0])
                r = min(reach, 25.0) * ppm
                for e in (a - half, a + half):
                    d.line([(X, Y), (X + r * math.cos(e), Y - r * math.sin(e))], fill=(0, 130, 160), width=1)
            d.rectangle([X - 6, Y - 5, X + 6, Y + 5], fill=(0, 130, 160), outline=(255, 255, 255))
            d.text((X + 9, Y - 9), str(c.get("name") or c.get("id"))[:24], fill=(0, 100, 130), font=f, anchor="lm",
                   stroke_width=2, stroke_fill=(255, 255, 255))
    # places
    for p in places:
        X, Y = P(float(p["x"]), float(p["y"]))
        d.ellipse([X - 6, Y - 6, X + 6, Y + 6], fill=(30, 90, 220), outline=(255, 255, 255))
        d.text((X + 9, Y), str(p.get("name", ""))[:24], fill=(20, 50, 160), font=f, anchor="lm",
               stroke_width=2, stroke_fill=(255, 255, 255))
    # memory hits
    for k, h in enumerate(hits, 1):
        X, Y = P(float(h["x"]), float(h["y"]))
        d.rectangle([X - 5, Y - 5, X + 5, Y + 5], fill=(150, 60, 200), outline=(255, 255, 255))
        d.text((X + 8, Y - 8), f"h{k}", fill=(110, 30, 160), font=fs, anchor="lm", stroke_width=2, stroke_fill=(255, 255, 255))
    # viewpoints
    for p in planned:
        X, Y = P(float(p["x"]), float(p["y"]))
        d.ellipse([X - 9, Y - 9, X + 9, Y + 9], outline=(240, 130, 0), width=2)
        if p.get("n") is not None:
            d.text((X, Y), str(p["n"]), fill=(200, 100, 0), font=fs, anchor="mm")
    vps = list(viewpoints)
    for k, p in list(enumerate(vps, 1))[-5:]:  # the last few only: a trail of 20 numbered dots buried the map
        X, Y = P(float(p["x"]), float(p["y"]))
        d.ellipse([X - 7, Y - 7, X + 7, Y + 7], fill=(245, 140, 20), outline=(255, 255, 255))
        d.text((X, Y), str(p.get("n", k)), fill=(255, 255, 255), font=fs, anchor="mm")
    # things standing at walls (the harness's list): ring + "#id", line-up spots as arrows that face the way to look
    wcol = {"pending": (220, 0, 120), "judging": (200, 120, 0), "done": (0, 150, 60), "blocked": (110, 110, 110),
            "unfinished": (110, 110, 110)}
    for w in walls:
        col = wcol.get(w.get("status"), (220, 0, 120))
        X, Y = P(float(w["x"]), float(w["y"]))
        r = max(8.0, 0.5 * float(w.get("len") or 0.5) * ppm)
        d.ellipse([X - r, Y - r, X + r, Y + r], outline=col, width=3)
        lab = f"#{w['id']}" + (" ok" if w.get("status") == "done" else "")
        d.text((X + r + 3, Y - r), lab, fill=col, font=fb, anchor="lm", stroke_width=3, stroke_fill=(255, 255, 255))
        for e in w.get("lineups") or []:
            sx, sy = P(float(e["go_to"][0]), float(e["go_to"][1]))
            a = math.radians(float(e["face_yaw_deg"]))
            tip = (sx + 18 * math.cos(a), sy - 18 * math.sin(a))
            d.line([(sx, sy), tip], fill=col, width=3)
            d.polygon([tip, (tip[0] - 8 * math.cos(a - 0.5), tip[1] + 8 * math.sin(a - 0.5)),
                       (tip[0] - 8 * math.cos(a + 0.5), tip[1] + 8 * math.sin(a + 0.5))], fill=col)
            d.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=col, outline=(255, 255, 255))
    # target
    if target:
        X, Y = P(float(target["x"]), float(target["y"]))
        star = [(X + r * math.cos(a), Y - r * math.sin(a)) for k in range(10)
                for a, r in [(math.pi / 2 + k * math.pi / 5, 11 if k % 2 == 0 else 5)]]
        d.polygon(star, fill=(230, 20, 20), outline=(255, 255, 255))
        d.text((X + 12, Y), target.get("label", "target"), fill=(200, 0, 0), font=f, anchor="lm",
               stroke_width=2, stroke_fill=(255, 255, 255))
    # dog
    if pose:
        X, Y = P(pose["x"], pose["y"])
        a = float(pose.get("yaw", 0.0))
        tip = (X + 16 * math.cos(a), Y - 16 * math.sin(a))
        l = (X + 9 * math.cos(a + 2.5), Y - 9 * math.sin(a + 2.5))
        r = (X + 9 * math.cos(a - 2.5), Y - 9 * math.sin(a - 2.5))
        d.polygon([tip, l, (X, Y), r], fill=(230, 30, 30), outline=(120, 0, 0))
        d.text((X, Y + 14), "dog", fill=(170, 0, 0), font=fs, anchor="mt", stroke_width=2, stroke_fill=(255, 255, 255))
    # legend
    ly = MARGIN + H + 22
    items = [((255, 255, 255), "floor"), ((255, 236, 160), "floor no camera has looked at"),
             ((150, 150, 150), "unknown"), ((20, 20, 20), "wall / obstacle"), ((230, 30, 30), "dog")] \
        + ([((220, 0, 120), "#n thing at a wall, arrow = line-up spot + way to face"), ((0, 150, 60), "done")]
           if walls else []) + ([((30, 90, 220), "place / note")] if places else []) \
        + ([((0, 130, 160), "fixed camera + view")] if cameras else [])
    lx = MARGIN
    for col, name in items:
        d.rectangle([lx, ly, lx + 12, ly + 12], fill=col, outline=(80, 80, 80))
        d.text((lx + 16, ly + 6), name, fill=(30, 30, 30), font=fs, anchor="lm")
        lx += 22 + int(d.textlength(name, font=fs))
    d.text((MARGIN, ly + 22), f"metres, +x right, +y up, grid {step} m. Point at a pixel to go there."[:140],
           fill=(30, 30, 30), font=fs)
    if not (pts is not None and len(pts)) and g is None:
        d.text((MARGIN + 8, MARGIN + 8), "no map yet: the dog has not scanned anything", fill=(0, 0, 0), font=fb)
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue(), {"x0": round(x0, 2), "y0": round(y0, 2), "x1": round(x1, 2), "y1": round(y1, 2),
                            "px_per_m": round(ppm, 1)}
