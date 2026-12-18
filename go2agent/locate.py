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


def walls_near(occ: Occ | None, x: float, y: float, r_in: float = 0.45, r_out: float = 1.8,
               max_off: float = 1.1) -> list[dict]:
    """Straight walls / fences next to an object at (x, y), from the occupancy grid: up to two lines (a corner).
    Each: {"ux","uy"} unit vector along the wall, {"nx","ny"} unit normal pointing from the wall to the object,
    "off" = the object's distance from the wall line. Cells within r_in of the object are the object itself.
    Found by RANSAC on the occupied cells in the ring r_in..r_out; a line needs >= 14 cells over >= 0.9 m."""
    if occ is None:
        return []
    res = occ.res
    i0, i1 = int((x - r_out - occ.ox) / res), int((x + r_out - occ.ox) / res) + 1
    j0, j1 = int((y - r_out - occ.oy) / res), int((y + r_out - occ.oy) / res) + 1
    i0, j0 = max(i0, 0), max(j0, 0)
    sub = occ.occ[j0:j1, i0:i1]
    jj, ii = np.nonzero(sub)
    if not len(ii):
        return []
    px = occ.ox + (ii + i0 + 0.5) * res
    py = occ.oy + (jj + j0 + 0.5) * res
    d = np.hypot(px - x, py - y)
    keep = (d >= r_in) & (d <= r_out)
    pts = np.stack([px[keep], py[keep]], 1)
    out: list[dict] = []
    rng = np.random.default_rng(0)
    for _ in range(2):
        if len(pts) < 14:
            break
        best, best_in = None, None
        for _k in range(150):
            a, b = pts[rng.integers(len(pts))], pts[rng.integers(len(pts))]
            v = b - a
            nv = float(np.hypot(*v))
            if nv < 0.3:
                continue
            u = v / nv
            n = np.array([-u[1], u[0]])
            inl = np.abs((pts - a) @ n) <= 0.07
            if best_in is None or inl.sum() > best_in.sum():
                best, best_in = (a, u, n), inl
        if best is None or best_in.sum() < 14:
            break
        a, u, n = best
        q = pts[best_in]
        # refit through the inliers
        c = q.mean(0)
        w, vecs = np.linalg.eigh(np.cov((q - c).T))
        u = vecs[:, 1] / np.linalg.norm(vecs[:, 1])
        n = np.array([-u[1], u[0]])
        along = (q - c) @ u
        if along.max() - along.min() < 0.9:
            pts = pts[~best_in]
            continue
        off = float((np.array([x, y]) - c) @ n)
        if off < 0:
            n, off = -n, -off
        if off <= max_off and not any(abs(float(u @ np.array([o["ux"], o["uy"]]))) > 0.8 for o in out):
            out.append({"ux": float(u[0]), "uy": float(u[1]), "nx": float(n[0]), "ny": float(n[1]),
                        "off": round(off, 2), "cx": float(c[0]), "cy": float(c[1])})
        pts = pts[~best_in]
    return out


def bearing(u: float, W: int, hfov: float | None = None) -> float:
    """Radians, + = left of the optical axis (pixel u from the left edge). hfov (radians): another lens than the dog's."""
    fx = (W / 2) / math.tan((hfov or HFOV) / 2)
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
           rough: tuple | None = None, hfov: float | None = None) -> dict | None:
    """Odom position of the object at pixel (u, v) of a frame taken from `pose` {x, y, yaw}.
    -> {x, y, src, range_m, bearing_deg, cam: [x, y], lidar_m, ground_m} or None (no estimate at all)."""
    yaw = float(pose["yaw"])
    cx, cy = float(pose["x"]) + CAM_FWD * math.cos(yaw), float(pose["y"]) + CAM_FWD * math.sin(yaw)
    b = bearing(float(u), W, hfov)
    a = yaw + b
    r_l = occ.cast(cx, cy, a) if occ is not None else None
    # another lens (the rider phone): only the bearing is modelled, so the LiDAR hit along it is the position
    r_g = ground_range(float(u), float(v), W, H) if v is not None and hfov is None else None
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
              min_target_d: float = 0.0, dog=None, walls: Occ | None = None, explore: bool = False) -> dict | None:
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
    if (explore and floor is not None and target is None and dog is not None and walls is not None
            and (int(math.floor(gx / 0.1)), int(math.floor(gy / 0.1))) not in floor and asked >= MIN_CLEAR
            and not _crosses(walls, dog[0], dog[1], gx, gy)):
        # exploring (heelbench 12-14: 14 drives in 3 min, each frontier pulled back onto seen floor, 0.4-1 m short):
        # a goal out in never-seen floor with no known wall on the straight line stays where it was asked; DimOS
        # replans as the LiDAR fills in and the brake still stops for anything real
        return {"x": round(gx, 2), "y": round(gy, 2), "clear_m": round(asked, 2), "asked_clear_m": round(asked, 2),
                "moved_m": 0.0, "ok_1m": asked >= 1.0, "unseen": True}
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


# gap check (tool gap_check) ------------------------------------------------------------------------------------------
# 12-12 16:19 (chat 59956b5b): DimOS gave up at (-8.0, 4.4) "the way is at most 0.40 m wide here, the planner needs
# 0.50 m (Tight mode plans for 0.40 m)"; the agent reported "too narrow" and stopped. The user: "Keep going you can make
# it through the gap" and it did, with go_to + nudge. The Go2 body is ~0.31 m wide (Unitree spec, standing
# 0.70 x 0.31 x 0.40 m); the hub brake in Tight mode keeps 3 cm per side.
GO2_BODY_W = 0.31
TIGHT_SIDE_M = 0.03
PLAN_NORMAL_M = 0.50  # DimOS gives up below this (normal width 0.45 m + margin)
PLAN_TIGHT_M = 0.40  # ... and below this in Tight mode (0.36 m + margin)
GAP_OPEN_M = 1.2  # a chord at least this long = open floor, not a gap


def _cast0(occ: Occ, x: float, y: float, a: float, max_r: float) -> float:
    """Distance from (x, y) along a to the first occupied cell, from 0 (no MIN_R skip); max_r when none."""
    step = occ.res / 2
    c, s = math.cos(a), math.sin(a)
    r = 0.0
    while r <= max_r:
        if occ.at(x + r * c, y + r * s):
            return r
        r += step
    return max_r


def gap_check(dog, target, occ: Occ | None, max_r: float = 1.5) -> dict | None:
    """The narrowest passage on the straight line dog -> target. At every 5 cm along the line (from 0.3 m), the
    shortest chord through that point over directions within 60 deg of the line's normal = the local free width.
    -> {width_m, at, center, edges, heading_deg (square through the gap, toward the target), blocked_at_m (the line
    runs into an obstacle: the gap, if any, is off the line), fits_normal / fits_tight / fits_body, approach, exit}.
    None without a map."""
    if occ is None:
        return None
    x0, y0, x1, y1 = float(dog[0]), float(dog[1]), float(target[0]), float(target[1])
    d = math.hypot(x1 - x0, y1 - y0)
    if d < 0.35:
        return None
    a = math.atan2(y1 - y0, x1 - x0)
    best = None
    blocked = None
    r = 0.3
    while r <= d:
        px, py = x0 + r * math.cos(a), y0 + r * math.sin(a)
        if occ.at(px, py):
            blocked = round(r, 2)
            break
        for k in range(-6, 7):
            th = a + math.pi / 2 + math.radians(10 * k)
            l1, l2 = _cast0(occ, px, py, th, max_r), _cast0(occ, px, py, th + math.pi, max_r)
            w = l1 + l2
            if best is None or w < best[0]:
                best = (w, r, px, py, th, l1, l2)
        r += 0.05
    if best is None:
        return {"width_m": 0.0, "blocked_at_m": blocked, "line_m": round(d, 2)}
    w, r, px, py, th, l1, l2 = best
    e1 = (px + l1 * math.cos(th), py + l1 * math.sin(th))
    e2 = (px - l2 * math.cos(th), py - l2 * math.sin(th))
    cx, cy = (e1[0] + e2[0]) / 2, (e1[1] + e2[1]) / 2
    h = th - math.pi / 2  # perpendicular to the chord; pick the one pointing toward the target
    if math.cos(h - a) < 0:
        h += math.pi
    h = math.atan2(math.sin(h), math.cos(h))
    open_ = w >= GAP_OPEN_M - 1e-6
    out = {"width_m": round(w, 2), "open": open_, "at_m": round(r, 2), "at": [round(px, 2), round(py, 2)],
           "center": [round(cx, 2), round(cy, 2)], "edges": [[round(e1[0], 2), round(e1[1], 2)],
                                                             [round(e2[0], 2), round(e2[1], 2)]],
           "heading_deg": round(math.degrees(h)), "line_m": round(d, 2), "blocked_at_m": blocked,
           "fits_normal": w >= PLAN_NORMAL_M, "fits_tight": w >= PLAN_TIGHT_M,
           "fits_body": w >= GO2_BODY_W + 2 * TIGHT_SIDE_M,
           "approach": [round(cx - 0.7 * math.cos(h), 2), round(cy - 0.7 * math.sin(h), 2)],
           "exit": [round(cx + 0.6 * math.cos(h), 2), round(cy + 0.6 * math.sin(h), 2)]}
    return out


# perimeter sweep (tool perimeter) ------------------------------------------------------------------------------------
# 12-12 16:05-16:16 (chat 3d3476af): "a note somewhere else in the backyard": the agent went to the middle of the yard,
# the patio, the north wall, and found the note in the palm trunk in the NW corner only after 3 follow-ups. Lesson: a
# search sweeps the perimeter (walls, fences, the edge of the known map) first, then the interior.
PER_RES = 0.2
PER_STANDOFF = (0.8, 1.5)  # viewpoints this far from the boundary
PER_SEE_M = 3.0  # a viewpoint covers boundary cells within this (small things: post-its, a ball; ~4 m max)
PER_CLEAR_M = 0.45  # viewpoint clearance from anything (DimOS body + margin)
PER_HOLE_M2 = 2.0  # a hole in the known floor bigger than this is a building / planter (its walls count)


def _dilate(a: np.ndarray) -> np.ndarray:
    o = a.copy()
    o[1:, :] |= a[:-1, :]
    o[:-1, :] |= a[1:, :]
    o[:, 1:] |= a[:, :-1]
    o[:, :-1] |= a[:, 1:]
    return o


def _erode(a: np.ndarray) -> np.ndarray:
    return ~_dilate(~a)


def _chamfer(src: np.ndarray, res: float) -> np.ndarray:
    """Approximate Euclidean distance (m) from every cell to the nearest True cell of src (two-pass 3x3 chamfer)."""
    h, w = src.shape
    big = 1e9
    d = np.where(src, 0.0, big)
    a, b = res, res * math.sqrt(2)
    for j in range(h):
        row = d[j]
        if j:
            up = d[j - 1]
            row = np.minimum(row, up + a)
            row[1:] = np.minimum(row[1:], up[:-1] + b)
            row[:-1] = np.minimum(row[:-1], up[1:] + b)
        for i in range(1, w):
            if row[i - 1] + a < row[i]:
                row[i] = row[i - 1] + a
        d[j] = row
    for j in range(h - 1, -1, -1):
        row = d[j]
        if j < h - 1:
            dn = d[j + 1]
            row = np.minimum(row, dn + a)
            row[1:] = np.minimum(row[1:], dn[:-1] + b)
            row[:-1] = np.minimum(row[:-1], dn[1:] + b)
        for i in range(w - 2, -1, -1):
            if row[i + 1] + a < row[i]:
                row[i] = row[i + 1] + a
        d[j] = row
    return d


def _components(mask: np.ndarray):
    """4-connected components of mask -> (labels int array, -1 = not in mask; list of sizes)."""
    from collections import deque
    h, w = mask.shape
    lab = np.full((h, w), -1, int)
    sizes = []
    for j0 in range(h):
        for i0 in range(w):
            if not mask[j0, i0] or lab[j0, i0] >= 0:
                continue
            n = len(sizes)
            q = deque([(j0, i0)])
            lab[j0, i0] = n
            c = 0
            while q:
                j, i = q.popleft()
                c += 1
                for jj, ii in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
                    if 0 <= jj < h and 0 <= ii < w and mask[jj, ii] and lab[jj, ii] < 0:
                        lab[jj, ii] = n
                        q.append((jj, ii))
            sizes.append(c)
    return lab, sizes


def _walk(free: np.ndarray, start, res: float) -> np.ndarray:
    """Walking distance (m) over free cells from start (j, i), 8-connected; inf where unreachable."""
    import heapq
    h, w = free.shape
    dist = np.full((h, w), np.inf)
    j0, i0 = start
    dist[j0, i0] = 0.0
    pq = [(0.0, j0, i0)]
    steps = [(dj, di, res * math.hypot(dj, di)) for dj in (-1, 0, 1) for di in (-1, 0, 1) if dj or di]
    while pq:
        dd, j, i = heapq.heappop(pq)
        if dd > dist[j, i]:
            continue
        for dj, di, c in steps:
            jj, ii = j + dj, i + di
            if 0 <= jj < h and 0 <= ii < w and free[jj, ii] and dd + c < dist[jj, ii]:
                dist[jj, ii] = dd + c
                heapq.heappush(pq, (dd + c, jj, ii))
    return dist


def perimeter_viewpoints(cloud: dict | None, dog, occ: Occ | None = None, max_n: int = 24,
                         floor=None, see_m: float = PER_SEE_M) -> dict | None:
    """Viewpoints that see the whole boundary of the known floor (walls, fences, building walls, the edge of what
    the LiDAR has mapped), each 0.8-1.8 m in from it with >= 0.45 m clearance, facing the stretch it covers, ordered
    by walking distance from the dog (greedy nearest next). Small holes in the floor (bins, a trunk, furniture) are
    interior, not perimeter. occ: obstacles (merged map + brake grid) for the clearance and line-of-sight checks.
    -> {viewpoints: [{n, x, y, face_deg, wall_m, walk_m, sees_m}], boundary_m, covered_frac, walk_total_m} or None."""
    fl = floor if floor is not None else floor_known(cloud)
    if not fl:
        return None
    k = PER_RES / 0.1
    cells = {(int(math.floor(i / k)), int(math.floor(j / k))) for i, j in fl}
    ii = np.array([c[0] for c in cells])
    jj = np.array([c[1] for c in cells])
    i0, j0 = int(ii.min()) - 3, int(jj.min()) - 3
    w, h = int(ii.max()) - i0 + 4, int(jj.max()) - j0 + 4
    if w * h > 600 * 600:
        return None
    F = np.zeros((h, w), bool)
    F[jj - j0, ii - i0] = True
    F = _erode(_dilate(F))  # close single-cell holes in the LiDAR floor
    ox, oy = i0 * PER_RES, j0 * PER_RES

    def xy(j, i):
        return ox + (i + 0.5) * PER_RES, oy + (j + 0.5) * PER_RES
    O = np.zeros((h, w), bool)  # obstacles at PER_RES
    if occ is not None:
        jo, io = np.nonzero(occ.occ)
        cx = occ.ox + (io + 0.5) * occ.res
        cy = occ.oy + (jo + 0.5) * occ.res
        a = np.floor((cx - ox) / PER_RES).astype(int)
        b = np.floor((cy - oy) / PER_RES).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < w) & (b < h)
        O[b[ok], a[ok]] = True
    free = F & ~O
    nf = ~F
    lab, sizes = _components(nf)
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    big = {n for n, s in enumerate(sizes) if n in border or s * PER_RES * PER_RES >= PER_HOLE_M2}
    outer = np.isin(lab, list(big)) if big else np.zeros_like(nf)
    B = outer & _dilate(F)  # boundary: outside / big-hole cells next to known floor
    if not B.any():
        return None
    dB = _chamfer(B, PER_RES)
    dO = _chamfer(nf | O, PER_RES)
    cand = free & (dB >= PER_STANDOFF[0]) & (dB <= PER_STANDOFF[1]) & (dO >= PER_CLEAR_M)
    cj, ci = np.nonzero(cand)
    if not len(cj):
        return None
    bj, bi = np.nonzero(B)
    bx, by = ox + (bi + 0.5) * PER_RES, oy + (bj + 0.5) * PER_RES
    blk = nf | O
    pick = np.arange(len(cj))[::2] if len(cj) > 1500 else np.arange(len(cj))
    cover = []
    for idx in pick:
        px, py = xy(cj[idx], ci[idx])
        dx, dy = bx - px, by - py
        dd = np.hypot(dx, dy)
        near = np.nonzero(dd <= see_m)[0]
        if not len(near):
            cover.append(np.zeros(0, int))
            continue
        # line of sight: sample the ray to each boundary cell, stop short of the cell itself
        ts = np.linspace(0.08, 1.0, 14)[:, None]
        sx = px + dx[near][None, :] * ts
        sy = py + dy[near][None, :] * ts
        a = np.floor((sx - ox) / PER_RES).astype(int).clip(0, w - 1)
        b = np.floor((sy - oy) / PER_RES).astype(int).clip(0, h - 1)
        hit = blk[b, a]
        end = (np.abs(a - bi[near][None, :]) <= 1) & (np.abs(b - bj[near][None, :]) <= 1)
        vis = ~(hit & ~end).any(axis=0)
        cover.append(near[vis])
    todo = np.ones(len(bx), bool)
    total = len(bx)
    chosen = []
    while len(chosen) < max_n:
        gains = [int(todo[c].sum()) for c in cover]
        kbest = int(np.argmax(gains))
        if gains[kbest] < max(3, 0.01 * total):
            break
        newly = cover[kbest][todo[cover[kbest]]]
        todo[newly] = False
        j, i = cj[pick[kbest]], ci[pick[kbest]]
        px, py = xy(j, i)
        mx, my = float(bx[newly].mean()), float(by[newly].mean())
        chosen.append({"j": int(j), "i": int(i), "x": round(float(px), 2), "y": round(float(py), 2),
                       "face_deg": round(math.degrees(math.atan2(my - py, mx - px))),
                       "wall_m": round(float(dB[j, i]), 1), "sees_m": round(len(newly) * PER_RES, 1)})
        if todo.sum() <= 0.08 * total:
            break
    if not chosen:
        return None
    # order: greedy nearest next by walking distance
    dj = int(math.floor((float(dog[1]) - oy) / PER_RES))
    di = int(math.floor((float(dog[0]) - ox) / PER_RES))
    if not (0 <= dj < h and 0 <= di < w and free[dj, di]):
        fj, fi = np.nonzero(free)
        k0 = int(np.argmin((fj - dj) ** 2 + (fi - di) ** 2))
        dj, di = int(fj[k0]), int(fi[k0])
    order, cur, walk_total = [], (dj, di), 0.0
    left = list(chosen)
    while left:
        dist = _walk(free | cand, cur, PER_RES)
        ds = [dist[c["j"], c["i"]] for c in left]
        kk = int(np.argmin(ds))
        c = left.pop(kk)
        wm = ds[kk]
        if not math.isfinite(wm):  # unreachable over known floor: straight line, flagged
            wm = math.hypot(c["x"] - xy(*cur)[0], c["y"] - xy(*cur)[1])
            c["unreachable"] = True
        c["walk_m"] = round(float(wm), 1)
        walk_total += float(wm)
        cur = (c["j"], c["i"])
        order.append(c)
    vps = [{"n": n, **{k2: v for k2, v in c.items() if k2 not in ("j", "i")}} for n, c in enumerate(order, 1)]
    return {"viewpoints": vps, "boundary_m": round(total * PER_RES, 1),
            "covered_frac": round(1.0 - float(todo.sum()) / total, 2), "walk_total_m": round(walk_total, 1)}


FR_MIN_M = 0.6  # a frontier shorter than this (m of edge) is noise
FR_CLEAR_M = 0.40  # frontier targets keep this from obstacles (DimOS body)


def frontiers(cloud: dict | None, dog, occ: Occ | None = None, floor=None, max_n: int = 8) -> dict | None:
    """Exploration targets (go2escape 12-13: no map / no camera position = explore, never stall): reachable
    edges of the known floor that border never-seen space (frontiers), each as a goal on known floor
    >= FR_CLEAR_M from obstacles. dog = (x, y, yaw). -> {frontiers: [{x, y, bearing_deg (from the dog's heading, +
    left), heading_deg (odom), dist_m, walk_m, size_m}], known_floor_m2} biggest-nearest first, or None (no floor)."""
    fl = floor if floor is not None else floor_known(cloud)
    if not fl:
        return None
    k = PER_RES / 0.1
    cells = {(int(math.floor(i / k)), int(math.floor(j / k))) for i, j in fl}
    ii = np.array([c[0] for c in cells])
    jj = np.array([c[1] for c in cells])
    i0, j0 = int(ii.min()) - 3, int(jj.min()) - 3
    w, h = int(ii.max()) - i0 + 4, int(jj.max()) - j0 + 4
    if w * h > 600 * 600:
        return None
    F = np.zeros((h, w), bool)
    F[jj - j0, ii - i0] = True
    F = _erode(_dilate(F))
    ox, oy = i0 * PER_RES, j0 * PER_RES
    O = np.zeros((h, w), bool)
    if occ is not None:
        jo, io = np.nonzero(occ.occ)
        cx, cy = occ.ox + (io + 0.5) * occ.res, occ.oy + (jo + 0.5) * occ.res
        a = np.floor((cx - ox) / PER_RES).astype(int)
        b = np.floor((cy - oy) / PER_RES).astype(int)
        ok = (a >= 0) & (b >= 0) & (a < w) & (b < h)
        O[b[ok], a[ok]] = True
    unknown = ~F & ~O
    dO = _chamfer(O, PER_RES) if O.any() else np.full((h, w), np.inf)
    free = F & ~O & (dO >= FR_CLEAR_M)
    walk_free = F & ~O & (dO >= 0.25)
    # the dog's cell (or the nearest walkable one)
    di, dj = int(math.floor((dog[0] - ox) / PER_RES)), int(math.floor((dog[1] - oy) / PER_RES))
    wj, wi = np.nonzero(walk_free)
    if not len(wj):
        return {"frontiers": [], "known_floor_m2": round(float(F.sum()) * PER_RES ** 2, 1)}
    q = int(np.argmin((wj - dj) ** 2 + (wi - di) ** 2))
    walk = _walk(walk_free, (int(wj[q]), int(wi[q])), PER_RES)
    edge = free & _dilate(unknown) & np.isfinite(walk)
    lab, sizes = _components(_dilate(edge) & free & np.isfinite(walk))
    out = []
    for n, size in enumerate(sizes):
        m = (lab == n) & edge
        if not m.any():
            continue
        size_m = float(m.sum()) * PER_RES
        if size_m < FR_MIN_M:
            continue
        cj, ci = np.nonzero(m)
        mx, my = ox + (ci.mean() + 0.5) * PER_RES, oy + (cj.mean() + 0.5) * PER_RES
        p = int(np.argmin((ox + (ci + 0.5) * PER_RES - mx) ** 2 + (oy + (cj + 0.5) * PER_RES - my) ** 2))
        x, y = ox + (ci[p] + 0.5) * PER_RES, oy + (cj[p] + 0.5) * PER_RES
        hd = math.atan2(y - dog[1], x - dog[0])
        x, y = float(x), float(y)
        out.append({"x": round(x, 2), "y": round(y, 2),
                    "bearing_deg": round(math.degrees(math.remainder(hd - dog[2], 2 * math.pi))),
                    "heading_deg": round(math.degrees(hd)), "dist_m": round(math.hypot(x - dog[0], y - dog[1]), 1),
                    "walk_m": round(float(walk[cj[p], ci[p]]), 1), "size_m": round(size_m, 1)})
    out.sort(key=lambda f: -f["size_m"] / (1.0 + f["walk_m"]))
    return {"frontiers": out[:max_n], "known_floor_m2": round(float(F.sum()) * PER_RES ** 2, 1)}
