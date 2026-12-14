"""Clearance around the dog for the Claude agent (tool `clearance`, go2agent2): read-only numbers from the brake's
obstacle memory (memgrid: every LiDAR frame, 60 s memory, low objects included), with the brake's own footprint.

- front / back / left / right: `nearest_m` = closest obstacle cell on that side of the body (edge distance); how far the body can move straight that way (no turn) before its footprint plus the
  side clearance touches a remembered obstacle (`free_m`), and how far the brake lets it drive before it stops
  (`drive_m` = free_m - stop distance: 0.35 m forward and sideways, 0.45 m reversing; Tight 0.15 / 0.30 m).
- headings -60/-30/0/+30/+60 deg: free_m walking straight after turning to that heading (+ = left).
- sectors: the same for 12 bearings all round (0, 30, ... 180, -150 ... -30), null = free beyond RANGE_M.
- turn_in_place: the footprint sweeps a 0.38 m radius when it spins; DimOS's planner wants ~0.8 m diameter (0.40 m
  radius) free. The hub brake never blocks pure rotation; DimOS planning does.
- nearest: the closest remembered obstacle cell to the body edge, and on which side.
null distance = nothing within RANGE_M.
"""
from __future__ import annotations

import math
import time

import numpy as np

from . import brake as B

RANGE_M = 3.0
TURN_NEED_R = 0.40  # DimOS: ~0.8 m diameter to rotate in place
HEADINGS = (-60, -30, 0, 30, 60)
SECTORS = (0, 30, 60, 90, 120, 150, 180, -150, -120, -90, -60, -30)  # bearings from the heading, + = left
DIMOS_BODY = {"normal": 0.45, "tight": 0.36}  # planner body width, m (go2recover: gives up in gaps under ~0.5 m)


def _free(pts, pose, vx, vy, yaw_off=0.0):
    p = dict(pose, yaw=pose["yaw"] + yaw_off)
    poses = B.sweep_poses(p, vx, vy, 0.0, RANGE_M + B.HALF_LEN)
    start = B.touching(pts, p)
    ahead = pts[~start] if len(pts) else pts
    if start.any() and B._facing(pts[start], p, vx, vy):
        return 0.0
    d = B.first_hit(ahead, *poses)
    return None if math.isinf(d) or d > RANGE_M else round(d, 2)


def compute(grid, pose: dict, now: float | None = None, tight: bool = False, fresh: bool = True) -> dict:
    now = time.monotonic() if now is None else now
    if grid is None or grid.ox is None or pose is None:
        return {"ok": False, "reason": "no obstacle memory yet (no LiDAR frames)"}
    pts = grid.occupied_points(now, pose["x"], pose["y"], RANGE_M + 1.0)
    stop = {"front": B.STOP_M, "back": B.STOP_BACK_M, "left": B.STOP_M, "right": B.STOP_M}
    out = {"ok": True, "units": "m", "tight": bool(tight), "lidar_fresh": bool(fresh)}
    for name, (vx, vy) in (("front", (1, 0)), ("back", (-1, 0)), ("left", (0, 1)), ("right", (0, -1))):
        f = _free(pts, pose, vx, vy)
        out[name] = {"free_m": f, "drive_m": None if f is None else round(max(0.0, f - stop[name]), 2)}
    out["headings"] = {f"{h:+d}" if h else "0": _free(pts, pose, 1, 0, math.radians(h)) for h in HEADINGS}
    # go2escape 12-13: all the way round, so a boxed-in dog can pick the widest opening without guessing
    out["sectors"] = [{"bearing_deg": b, "free_m": _free(pts, pose, 1, 0, math.radians(b))} for b in SECTORS]
    # spin radius: obstacle cells from the body centre
    corner = math.hypot(B.HALF_LEN, B.HALF_WID)
    if len(pts):
        r = np.hypot(pts[:, 0] - pose["x"], pts[:, 1] - pose["y"])
        rmin = float(r.min())
        c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        dx, dy = pts[:, 0] - pose["x"], pts[:, 1] - pose["y"]
        bx, by = c * dx + sn * dy, -sn * dx + c * dy
        e = np.hypot(np.maximum(np.abs(bx) - B.HALF_LEN, 0), np.maximum(np.abs(by) - B.HALF_WID, 0))
        i = int(np.argmin(e))
        out["nearest"] = {"m": round(float(e[i]), 2), "dir": B._dir(bx[i], by[i])} if e[i] <= RANGE_M else None
        ex, ey = np.maximum(np.abs(bx) - B.HALF_LEN, 0), np.maximum(np.abs(by) - B.HALF_WID, 0)
        side = np.where(ex >= ey, np.where(bx > 0, 0, 1), np.where(by > 0, 2, 3))  # by the body face it is off
        for k, name in enumerate(("front", "back", "left", "right")):
            m = (side == k) & (e <= RANGE_M)
            out[name]["nearest_m"] = round(float(e[m].min()), 2) if m.any() else None
    else:
        rmin = math.inf
        out["nearest"] = None
        for name in ("front", "back", "left", "right"):
            out[name]["nearest_m"] = None
    out["turn_in_place"] = {
        "ok": rmin > TURN_NEED_R,
        "clear_radius_m": None if math.isinf(rmin) or rmin > RANGE_M else round(rmin, 2),
        "body_sweep_radius_m": round(corner, 2), "dimos_needs_radius_m": TURN_NEED_R,
        "note": "the hub never blocks turning in place; DimOS's planner needs ~0.8 m diameter free"}
    # reversing into cells never seen: the brake caps reverse at 0.1 m/s
    unk = grid.unknown_points(now, pose["x"], pose["y"], 1.5)
    back = B.sweep_poses(pose, -1, 0, 0.0, 0.5)
    out["back_unknown"] = bool(unk is None or (len(unk) and B.first_hit(unk, *back) < math.inf))
    out["brake"] = {"slow_from_m": B.FULL_M, "stop_m": B.STOP_M, "stop_back_m": B.STOP_BACK_M,
                    "side_clearance_m": B.CLEAR}
    out["dimos"] = {"body_width_m": DIMOS_BODY["tight" if tight else "normal"], "min_gap_m": 0.5}
    return out
