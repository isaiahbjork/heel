"""Where is the object Claude points at? (tool `locate`, and `report(found=...)`).

Claude gives a frame id it was shown and a pixel in that frame (`px: [u, v]` = where the object meets the floor, or
its centre). The agent knows the pose the frame was taken from (stored with every frame), so:

1. bearing: pinhole camera, HFOV 70 deg on the full width, centred, no pitch, CAM_FWD 0.30 m ahead of the body
   origin, CAM_H 0.35 m above the floor (go2agent/detector.py; all UNVERIFIED on the real Go2);
2. LiDAR: cast that bearing from the camera over the merged map (hub /map/cloud, points 0.10-1.60 m above the
   floor, 5 cm cells) plus the brake grid's occupied cells: the first occupied cell = the object (or what is in
   front of it);
3. camera ground plane: if `v` is below the horizon, range = CAM_H / tan(angle below the horizon);
4. pick: LiDAR hit, unless the ground-plane range is clearly shorter (> GROUND_SHORTER m): then the object is low or
   thin and not in the LiDAR map, and the ray would have run on to the wall behind it -> ground plane. Neither ->
   Claude's own (x, y) labelled "rough", or nothing.

All in odom. `src` says which one was used: "lidar" | "ground" | "rough".
"""
from __future__ import annotations

import math

import numpy as np

from .detector import CAM_FWD, CAM_H, HFOV
from .mapimg import cloud_to_odom, grid_cells

RES = 0.05
MIN_R = 0.20  # ignore cells this close to the camera (the dog's own legs / noise)
MAX_R = 8.0
H_LO, H_HI = 0.10, 1.60
GROUND_SHORTER = 0.5


class Occ:
    """2D occupancy in odom: bool[h, w] rows = y, cell (0, 0) corner at (ox, oy)."""

    def __init__(self, occ: np.ndarray, res: float, ox: float, oy: float):
        self.occ, self.res, self.ox, self.oy = occ, res, ox, oy

    def at(self, x: float, y: float) -> bool:
        i, j = int(math.floor((x - self.ox) / self.res)), int(math.floor((y - self.oy) / self.res))
        return 0 <= j < self.occ.shape[0] and 0 <= i < self.occ.shape[1] and bool(self.occ[j, i])

    def cast(self, x: float, y: float, a: float, max_r: float = MAX_R) -> float | None:
        """Distance from (x, y) along heading a to the first occupied cell (None: no hit within max_r)."""
        step = self.res / 2
        c, s = math.cos(a), math.sin(a)
        r = MIN_R
        while r <= max_r:
            if self.at(x + r * c, y + r * s):
                return r
            r += step
        return None


def occupancy(cloud: dict | None, grid: dict | None = None) -> Occ | None:
    """From the hub's /map/cloud json (M, placed with T_M_odom) and the hub `grid` message (odom)."""
    pts = cloud_to_odom(cloud)
    g = grid_cells(grid)
    sel = None
    if pts is not None and len(pts):
        gz = (cloud or {}).get("ground_z")
        if gz is not None:
            gz = float(gz) - float(((cloud or {}).get("T_M_odom") or {}).get("z", 0.0))  # ground_z is in M
        else:
            gz = float(np.percentile(pts[:, 2], 5))
        h = pts[:, 2] - gz
        sel = pts[(h > H_LO) & (h < H_HI), :2]
    xs, ys = [], []
    if sel is not None and len(sel):
        xs += [float(sel[:, 0].min()), float(sel[:, 0].max())]
        ys += [float(sel[:, 1].min()), float(sel[:, 1].max())]
    if g is not None:
        a, res, gx, gy = g
        xs += [gx, gx + a.shape[1] * res]
        ys += [gy, gy + a.shape[0] * res]
    if not xs:
        return None
    ox, oy = min(xs) - 1.0, min(ys) - 1.0
    w = int(math.ceil((max(xs) + 1.0 - ox) / RES))
    h = int(math.ceil((max(ys) + 1.0 - oy) / RES))
    if w <= 0 or h <= 0 or w * h > 4000 * 4000:
        return None
    occ = np.zeros((h, w), bool)
    if sel is not None and len(sel):
        i = np.floor((sel[:, 0] - ox) / RES).astype(int)
        j = np.floor((sel[:, 1] - oy) / RES).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < w) & (j < h)
        occ[j[ok], i[ok]] = True
    if g is not None:
        a, res, gx, gy = g
        jj, ii = np.nonzero(a == 2)
        cx, cy = gx + (ii + 0.5) * res, gy + (jj + 0.5) * res
        i = np.floor((cx - ox) / RES).astype(int)
        j = np.floor((cy - oy) / RES).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < w) & (j < h)
        occ[j[ok], i[ok]] = True
    return Occ(occ, RES, ox, oy)


def bearing(u: float, W: int) -> float:
    """Radians, + = left of the optical axis (pixel u from the left edge)."""
    fx = (W / 2) / math.tan(HFOV / 2)
    return math.atan2(W / 2 - u, fx)


def ground_range(u: float, v: float, W: int, H: int) -> float | None:
    """Distance from the camera along the bearing to a floor point at pixel (u, v); None above / at the horizon."""
    fx = (W / 2) / math.tan(HFOV / 2)
    below = (v - H / 2) / fx
    if below <= math.tan(math.radians(2)):
        return None
    fwd = CAM_H / below
    r = fwd / math.cos(bearing(u, W))
    return r if 0.2 <= r <= 12 else None


def locate(pose: dict, u: float, v: float | None, W: int, H: int, occ: Occ | None,
           rough: tuple | None = None) -> dict | None:
    """Odom position of the object at pixel (u, v) of a frame taken from `pose` {x, y, yaw}.
    -> {x, y, src, range_m, bearing_deg, cam: [x, y], lidar_m, ground_m} or None (no estimate at all)."""
    yaw = float(pose["yaw"])
    cx, cy = float(pose["x"]) + CAM_FWD * math.cos(yaw), float(pose["y"]) + CAM_FWD * math.sin(yaw)
    b = bearing(float(u), W)
    a = yaw + b
    r_l = occ.cast(cx, cy, a) if occ is not None else None
    r_g = ground_range(float(u), float(v), W, H) if v is not None else None
    if r_l is not None and (r_g is None or r_g >= r_l - GROUND_SHORTER):
        r, src = r_l + occ.res / 2, "lidar"  # the cell's centre, not its near edge
    elif r_g is not None:
        r, src = r_g, "ground"
    elif rough is not None:
        x, y = float(rough[0]), float(rough[1])
        return {"x": round(x, 2), "y": round(y, 2), "src": "rough", "range_m": round(math.hypot(x - cx, y - cy), 2),
                "bearing_deg": round(math.degrees(b), 1), "cam": [round(cx, 2), round(cy, 2)], "lidar_m": None,
                "ground_m": None}
    else:
        return None
    return {"x": round(cx + r * math.cos(a), 2), "y": round(cy + r * math.sin(a), 2), "src": src,
            "range_m": round(r, 2), "bearing_deg": round(math.degrees(b), 1), "cam": [round(cx, 2), round(cy, 2)],
            "lidar_m": None if r_l is None else round(r_l, 2), "ground_m": None if r_g is None else round(r_g, 2)}


def floor_known(cloud: dict | None, res: float = 0.1):
    """Known-floor cells (points within 0.10 m of the floor) as a set of (i, j) at `res`, odom. None without a cloud."""
    pts = cloud_to_odom(cloud)
    if pts is None or not len(pts):
        return None
    gz = (cloud or {}).get("ground_z")
    gz = float(gz) - float(((cloud or {}).get("T_M_odom") or {}).get("z", 0.0)) if gz is not None else \
        float(np.percentile(pts[:, 2], 5))
    f = pts[np.abs(pts[:, 2] - gz) < H_LO, :2]
    return {(int(a), int(b)) for a, b in np.floor(f / res).astype(int)}


def reachable_near(target, dog, occ: Occ | None, floor, clear: float = 0.40, step: float = 0.25):
    """A point on known floor, >= `clear` from obstacles, on the line from `target` back toward `dog` (then rings
    around the target): a goal DimOS can likely plan to. None if nothing fits."""
    if occ is None and floor is None:
        return None
    tx, ty = float(target[0]), float(target[1])

    def ok(x, y):
        if floor is not None and (int(math.floor(x / 0.1)), int(math.floor(y / 0.1))) not in floor:
            return False
        if occ is not None:
            for k in range(12):
                a = k * math.pi / 6
                for r in (0.0, clear / 2, clear):
                    if occ.at(x + r * math.cos(a), y + r * math.sin(a)):
                        return False
        return True

    d = math.hypot(dog[0] - tx, dog[1] - ty)
    cands = [(tx + (dog[0] - tx) * s / d, ty + (dog[1] - ty) * s / d) for s in np.arange(step, d, step)] if d > step else []
    for r in (0.5, 1.0, 1.5):
        cands += [(tx + r * math.cos(k * math.pi / 4), ty + r * math.sin(k * math.pi / 4)) for k in range(8)]
    for x, y in cands:
        if ok(x, y):
            return round(x, 2), round(y, 2)
    return None


WANT_CLEAR = 1.0  # viewpoints / goals >= 1 m from anything the LiDAR recorded, mid open space
CLEAR_CAP = 1.2  # beyond this, more clearance is not worth moving further from the asked point
MIN_CLEAR = 0.30  # a candidate closer than this to an obstacle is never chosen (DimOS body half-width ~0.23)


def _crosses(occ: Occ, x0, y0, x1, y1) -> bool:
    d = math.hypot(x1 - x0, y1 - y0)
    n = int(d / (occ.res / 2))
    return any(occ.at(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)) if n else False


def snap_goal(goal, occ: Occ | None, floor, radius: float = 1.0, step: float = 0.1, target=None,
              min_target_d: float = 0.0, dog=None) -> dict | None:
    """Move a goal to the most open point within `radius` (clearance = distance to the nearest occupied cell of the
    merged map + brake grid), on known floor. Score = min(clear, CLEAR_CAP) - 0.15 * moved, so it goes to >= 1 m
    clearance when there is room and stays near the asked point otherwise. `target` + `min_target_d` (approach
    goals): keep at least that far from the target and on the dog's side of it.
    -> {x, y, clear_m, asked_clear_m, moved_m, ok_1m} or None (no map / no candidate)."""
    if occ is None:
        return None
    gx, gy = float(goal[0]), float(goal[1])
    reach = radius + CLEAR_CAP + 0.1
    i0 = max(0, int(math.floor((gx - reach - occ.ox) / occ.res)))
    i1 = min(occ.occ.shape[1], int(math.ceil((gx + reach - occ.ox) / occ.res)) + 1)
    j0 = max(0, int(math.floor((gy - reach - occ.oy) / occ.res)))
    j1 = min(occ.occ.shape[0], int(math.ceil((gy + reach - occ.oy) / occ.res)) + 1)
    jj, ii = np.nonzero(occ.occ[j0:j1, i0:i1]) if i1 > i0 and j1 > j0 else (np.empty(0, int), np.empty(0, int))
    pts = np.column_stack((occ.ox + (ii + i0 + 0.5) * occ.res, occ.oy + (jj + j0 + 0.5) * occ.res))
    r = np.arange(-radius, radius + 1e-6, step)
    cx, cy = np.meshgrid(r, r)
    m = np.hypot(cx, cy) <= radius + 1e-6
    cand = np.column_stack((gx + cx[m], gy + cy[m]))

    def clear_of(c):
        if not len(pts):
            return np.full(len(c), CLEAR_CAP + 1.0)
        d = np.hypot(c[:, None, 0] - pts[None, :, 0], c[:, None, 1] - pts[None, :, 1])
        return d.min(axis=1)
    asked = float(clear_of(np.array([[gx, gy]]))[0])
    keep = np.ones(len(cand), bool)
    if floor is not None:
        keep &= np.array([(int(math.floor(x / 0.1)), int(math.floor(y / 0.1))) in floor for x, y in cand])
    if target is not None:
        tx, ty = float(target[0]), float(target[1])
        keep &= np.hypot(cand[:, 0] - tx, cand[:, 1] - ty) >= min_target_d - 1e-6
        if dog is not None:  # the dog's side of the target: never on or past it
            keep &= (cand[:, 0] - tx) * (dog[0] - tx) + (cand[:, 1] - ty) * (dog[1] - ty) > 0
    cand = cand[keep]
    if not len(cand):
        return None
    # same side of every wall as the asked point: no straight line through a recorded obstacle (never snap a goal
    # through a hallway wall into the next room)
    vis = np.array([not _crosses(occ, gx, gy, float(x), float(y)) for x, y in cand])
    cand = cand[vis]
    if not len(cand):
        return None
    cl = clear_of(cand)
    ok = cl >= MIN_CLEAR
    if not ok.any():
        return None
    cand, cl = cand[ok], cl[ok]
    moved = np.hypot(cand[:, 0] - gx, cand[:, 1] - gy)
    k = int(np.argmax(np.minimum(cl, CLEAR_CAP) - 0.15 * moved))
    c = min(float(cl[k]), 9.99)
    return {"x": round(float(cand[k, 0]), 2), "y": round(float(cand[k, 1]), 2), "clear_m": round(c, 2),
            "asked_clear_m": round(min(asked, 9.99), 2), "moved_m": round(float(moved[k]), 2), "ok_1m": c >= WANT_CLEAR}
