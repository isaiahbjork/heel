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
WALL_LO = 0.30  # "walls": map points this high above the floor (fences, walls, doors). Lower ones include grass,
# gravel and slope noise in the yard (12-12 live map: with 0.10 every ray from the dog hit something within 0.2-0.3 m;
# with 0.30 the fence west of the gate-side spot shows at 0.7-0.8 m and open directions are clear)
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


def occupancy(cloud: dict | None, grid: dict | None = None, h_lo: float | None = None) -> Occ | None:
    """From the hub's /map/cloud json (M, placed with T_M_odom) and the hub `grid` message (odom). h_lo: lowest
    obstacle height above the floor (default H_LO; WALL_LO + no grid = walls only)."""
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
        sel = pts[(h > (H_LO if h_lo is None else h_lo)) & (h < H_HI), :2]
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


def wall_between(walls: Occ | None, a, b, skip: float = 0.35) -> float | None:
    """Distance from a along the straight line a -> b to the first wall cell (None: clear, or no map). The first
    `skip` m are ignored (the dog's own body / legs)."""
    if walls is None:
        return None
    x0, y0, x1, y1 = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    d = math.hypot(x1 - x0, y1 - y0)
    if d <= skip:
        return None
    ang = math.atan2(y1 - y0, x1 - x0)
    r = skip
    while r <= d:
        if walls.at(x0 + r * math.cos(ang), y0 + r * math.sin(ang)):
            return round(r, 2)
        r += walls.res / 2
    return None


def _crosses(occ: Occ, x0, y0, x1, y1) -> bool:
    d = math.hypot(x1 - x0, y1 - y0)
    n = int(d / (occ.res / 2))
    return any(occ.at(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(1, n + 1)) if n else False


def snap_goal(goal, occ: Occ | None, floor, radius: float = 1.0, step: float = 0.1, target=None,
              min_target_d: float = 0.0, dog=None, walls: Occ | None = None) -> dict | None:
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
    if target is None and dog is not None and walls is not None and asked < MIN_CLEAR:
        # the asked point sits ON an obstacle (12-12 11:37: a memory frame's pose right at a fence, 0.15 m clear):
        # "same side as the asked point" means nothing there; take the dog's side (no wall between dog and goal)
        near = np.array([not _crosses(walls, dog[0], dog[1], float(x), float(y)) for x, y in cand])
        if near.any():
            cand = cand[near]
    else:
        # same side of every wall as the asked point: no straight line through a recorded obstacle (never snap a
        # goal through a hallway wall into the next room)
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


# route check + legs (go_to) ------------------------------------------------------------------------------------------
LEG_M = 4.0  # longest leg between check stops
LEG_MIN_M = 1.5  # no stop closer than this to the start of a leg
CORNER_DEG = 35.0  # a turn this sharp in the simplified path ends a leg
SUSPECT_DETOUR = 1.8  # planned path / straight line
SUSPECT_MIN_M = 6.0  # ... on a path at least this long
SUSPECT_UNKNOWN = 0.35  # share of the path over never-seen floor (DimOS's A* plans unknown space as free)


def _plen(p) -> float:
    return float(sum(math.hypot(p[k + 1][0] - p[k][0], p[k + 1][1] - p[k][1]) for k in range(len(p) - 1)))


def _rdp(p, eps):
    """Ramer-Douglas-Peucker on [(x, y)] -> indices kept."""
    if len(p) < 3:
        return list(range(len(p)))
    a, b = np.asarray(p[0], float), np.asarray(p[-1], float)
    ab = b - a
    n = float(np.hypot(*ab))
    pts = np.asarray(p[1:-1], float)
    if n < 1e-9:
        d = np.hypot(pts[:, 0] - a[0], pts[:, 1] - a[1])
    else:
        d = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    k = int(np.argmax(d))
    if d[k] <= eps:
        return [0, len(p) - 1]
    k += 1
    left, right = _rdp(p[:k + 1], eps), _rdp(p[k:], eps)
    return left[:-1] + [k + i for i in right]


def _known(floor, x, y) -> bool:
    if floor is None:
        return True
    i, j = int(math.floor(x / 0.1)), int(math.floor(y / 0.1))
    return any((i + di, j + dj) in floor for di in (-1, 0, 1) for dj in (-1, 0, 1))


def route_check(path, goal, occ: Occ | None, floor) -> dict | None:
    """Judge DimOS's planned path (list of [x, y], dog first) to `goal` and cut it into legs. occ: walls (WALL_LO).
    -> {path_m, straight_m, detour, unknown_frac, straight_blocked, suspect: str | None,
        legs: [{x, y, i, along_m, why: "corner" | "max" | "unknown edge" | "goal"}]} (the last leg ends at the path end)
    None for an empty path."""
    p = [(float(q[0]), float(q[1])) for q in path or [] if len(q) >= 2]
    if len(p) < 2:
        return None
    gx, gy = float(goal[0]), float(goal[1])
    # resample at 0.1 m so the unknown share and leg ends do not depend on DimOS's point spacing
    rs = [p[0]]
    for k in range(len(p) - 1):
        (x0, y0), (x1, y1) = p[k], p[k + 1]
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.1))
        rs += [(x0 + (x1 - x0) * m / n, y0 + (y1 - y0) * m / n) for m in range(1, n + 1)]
    cum = [0.0]
    for k in range(1, len(rs)):
        cum.append(cum[-1] + math.hypot(rs[k][0] - rs[k - 1][0], rs[k][1] - rs[k - 1][1]))
    path_m = cum[-1]
    straight = math.hypot(gx - p[0][0], gy - p[0][1])
    known = [_known(floor, x, y) for x, y in rs]
    unknown_frac = 1.0 - sum(known) / len(known)
    blocked = wall_between(occ, p[0], (gx, gy)) is not None
    detour = path_m / straight if straight > 0.3 else 1.0
    why = []
    if blocked and path_m - straight >= 2.0 and detour >= 1.5 and not (path_m >= SUSPECT_MIN_M and detour >= SUSPECT_DETOUR):
        why.append(f"the goal is across a wall or fence from the dog: {straight:.1f} m straight, {path_m:.1f} m planned "
                   "around it")
    if path_m >= SUSPECT_MIN_M and detour >= SUSPECT_DETOUR:
        why.append(f"detour: the planned path is {path_m:.1f} m for {straight:.1f} m straight ({detour:.1f}x)"
                   + ("; the straight way crosses recorded obstacles (wall, closed door or gate?)" if blocked else ""))
    if path_m >= 3.0 and unknown_frac >= SUSPECT_UNKNOWN and detour >= 1.4:  # straight into unseen space is normal
        why.append(f"{unknown_frac:.0%} of the path runs over floor the LiDAR never saw (the planner treats unknown "
                   "as free: a real wall there would block it)")
    # corners of the simplified path (indices into rs)
    keep = _rdp(rs, 0.25)
    corner = set()
    for a, b, c in zip(keep, keep[1:], keep[2:]):
        h1 = math.atan2(rs[b][1] - rs[a][1], rs[b][0] - rs[a][0])
        h2 = math.atan2(rs[c][1] - rs[b][1], rs[c][0] - rs[b][0])
        if abs((h2 - h1 + math.pi) % (2 * math.pi) - math.pi) >= math.radians(CORNER_DEG):
            corner.add(b)
    legs, start = [], 0
    last = len(rs) - 1
    while start < last:
        end, kind = last, "goal"
        for k in range(start + 1, last):
            along = cum[k] - cum[start]
            if along < LEG_MIN_M:
                continue
            if k in corner:
                end, kind = k, "corner"
                break
            if known[k] and k + 10 <= last and sum(known[k + 1:k + 11]) <= 2:
                end, kind = k, "unknown edge"  # last seen floor before >= ~1 m of never-seen floor
                break
            if along >= LEG_M:
                end, kind = k, "max"
                break
        if last - end <= 0 or cum[last] - cum[end] < 1.0:  # a stub under 1 m: run on to the goal
            end, kind = last, "goal"
        legs.append({"x": round(rs[end][0], 2), "y": round(rs[end][1], 2), "i": end, "along_m": round(cum[end], 1),
                     "why": kind})
        start = end
    return {"path_m": round(path_m, 1), "straight_m": round(straight, 1), "detour": round(detour, 2),
            "unknown_frac": round(unknown_frac, 2), "straight_blocked": blocked,
            "suspect": "; ".join(why) or None, "legs": legs, "_pts": rs}
