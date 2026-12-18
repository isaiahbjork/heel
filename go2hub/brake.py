"""LiDAR safety brake: sweep the dog's real footprint along the commanded
(vx, vy, wz) and brake on the nearest remembered obstacle in the swept area.

Frames, checked on the real dog 2026-12-10 (live log): the voxel map is
`frame_id: "odom"`, a 128 x 128 x 38 grid at 0.05 m that follows the robot;
robot_pose equals sportmodestate position to 0.1 mm, so it is the body
(trunk) origin, not the LiDAR: no footprint offset. Ground z = pose.z -
body_height.

- Footprint: 0.70 x 0.31 m rectangle centred on the body origin, + 0.08 m clearance.
- Obstacles: memgrid.MemGrid (every frame, 60 s memory, line-of-sight clearing),
  so obstacles seen on the way in still count when reversing blind.
- Sweep: along the commanded twist, path length max(FULL_M, |v| * HORIZON_S) + margin.
  d = path length travelled before the swept footprint first touches an occupied cell.
- Speed factor: 0 at d <= stop (0.35 m; 0.45 m when reversing), linear to 1 at d >= 1.0 m.
- Reverse: capped at 0.25 m/s; 0.1 m/s if any never-seen cell lies in the swept path.
- LiDAR older than 0.5 s or none: linear speed capped at 0.2 m/s (memory still applies).
- Rotation in place is never limited.
"""
import math
import os
from dataclasses import dataclass

import numpy as np

from .memgrid import MemGrid

HALF_LEN, HALF_WID = 0.35, 0.155
CLEAR = 0.08
STOP_M, STOP_BACK_M, FULL_M = 0.35, 0.45, 1.0
HORIZON_S = 0.6
STEP_M = 0.025
REVERSE_CAP, UNKNOWN_CAP = 0.25, 0.10
STALE_S, STALE_CAP = 0.5, 0.2
NORMAL = dict(CLEAR=0.08, STOP_M=0.35, STOP_BACK_M=0.45, FULL_M=1.0)
TIGHT = dict(CLEAR=0.03, STOP_M=0.15, STOP_BACK_M=0.30, FULL_M=0.5)  # hallways/doorways


def set_tight(on: bool) -> None:
    """Tight mode: smaller side clearance and stop distances, for squeezing through hallways."""
    globals().update(TIGHT if on else NORMAL)


@dataclass
class BrakeInfo:
    active: bool = False  # the brake changed the command at all (slowed, capped or stopped)
    nearest_m: float | None = None
    dir: str | None = None  # front | back | left | right | stale | unknown
    factor: float = 1.0  # output speed / commanded speed (1 = untouched)
    stopped: bool = False  # the brake holds the motion: within the stop distance (factor ~0)

    def as_dict(self):
        # go2escape 12-13: DimOS recovery read `active` as "stopped" and gave up its back-up at 0.00 m while the brake
        # was only slowing it (rear free 0.95 m, ramp 0.91, reverse cap 0.25 m/s). `stopped` is the real stop.
        return {"active": self.active, "nearest_m": None if self.nearest_m is None else round(self.nearest_m, 2),
                "dir": self.dir, "factor": round(self.factor, 3), "stopped": self.stopped}


CREEP_V = float(os.environ.get("GO2HUB_BRAKE_CREEP_V", "0.1"))  # m/s: slowest the brake commands before the stop distance


def ramp(d: float, stop: float) -> float:
    if d <= stop:
        return 0.0
    if d >= FULL_M:
        return 1.0
    return (d - stop) / (FULL_M - stop)


def _dir(vx, vy):
    if abs(vx) >= abs(vy):
        return "front" if vx > 0 else "back"
    return "left" if vy > 0 else "right"


def sweep_poses(pose, vx, vy, wz, length):
    """Poses along the twist, every STEP_M of path, out to `length` metres.

    The arc is followed for HORIZON_S only, then the sweep goes straight on along
    the tangent: at low speed with some turn, a constant-twist sweep over a fixed
    length would spin the footprint in place and hit everything around (brake v2
    live failure, 2026-12-10)."""
    v = math.hypot(vx, vy)
    n = max(1, int(length / STEP_M))
    s = np.arange(1, n + 1) * STEP_M
    t = np.minimum(s / v, HORIZON_S)  # arc time, capped
    extra = np.maximum(s - v * HORIZON_S, 0.0)  # straight path after the arc
    yaw = pose["yaw"] + wz * t
    if abs(wz) < 1e-6:
        bx, by = vx * t, vy * t
    else:  # body-frame velocity, constant twist: exact arc
        bx = (vx * np.sin(wz * t) + vy * (np.cos(wz * t) - 1)) / wz
        by = (vx * (1 - np.cos(wz * t)) + vy * np.sin(wz * t)) / wz
    th = wz * t  # heading change; continue along the velocity direction at the end of the arc
    ux, uy = vx / v, vy / v
    bx = bx + extra * (np.cos(th) * ux - np.sin(th) * uy)
    by = by + extra * (np.sin(th) * ux + np.cos(th) * uy)
    c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    x = pose["x"] + c * bx - sn * by
    y = pose["y"] + sn * bx + c * by
    return s, x, y, yaw


def first_hit(pts, s, x, y, yaw, back=False):
    """Path length at the first sweep step whose inflated footprint contains a point."""
    if len(pts) == 0:
        return math.inf
    dx = pts[None, :, 0] - x[:, None]
    dy = pts[None, :, 1] - y[:, None]
    c, sn = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    bx = c * dx + sn * dy
    by = -sn * dx + c * dy
    inside = (np.abs(bx) <= HALF_LEN + CLEAR) & (np.abs(by) <= HALF_WID + CLEAR)
    hit = inside.any(axis=1)
    return float(s[np.argmax(hit)]) if hit.any() else math.inf


def touching(pts, pose):
    """Points inside the inflated footprint at the current pose (already too close)."""
    if len(pts) == 0:
        return pts
    c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    dx, dy = pts[:, 0] - pose["x"], pts[:, 1] - pose["y"]
    bx, by = c * dx + sn * dy, -sn * dx + c * dy
    return (np.abs(bx) <= HALF_LEN + CLEAR) & (np.abs(by) <= HALF_WID + CLEAR)


class Brake:
    def __init__(self):
        self.grid = MemGrid()
        self.info = BrakeInfo()
        self.pose = None
        self.fresh = False
        self.now = 0.0
        self._last_frame = None

    def update(self, pts, pts_ts, pose, ground_z, now):
        """Feed a new frame into the memory grid; note the pose and staleness."""
        self.now = now
        self.pose = pose
        self.fresh = pts is not None and now - pts_ts <= STALE_S
        if pts is not None and pose is not None and pts_ts != self._last_frame:
            self._last_frame = pts_ts
            self.grid.integrate(pts, pose, ground_z, now)

    def _free_dist(self, pose, vx, vy, wz, obst):
        """d = free path length. Straight footprint sweep along (vx, vy) out to
        max(FULL_M, |v| HORIZON_S) (v1-like distance ramp), plus the exact arc for
        HORIZON_S only, to catch swinging a corner into something close. A long
        constant-twist sweep spun the footprint in place at low speed and hit
        everything around (v2 live failure)."""
        v = math.hypot(vx, vy)
        straight = sweep_poses(pose, vx, vy, 0.0, max(FULL_M, v * HORIZON_S) + 0.1)
        # points already inside the inflated footprint: only those off the face we move toward stop us
        start = touching(obst, pose)
        ahead = obst[~start] if len(obst) else obst
        d = first_hit(ahead, *straight)
        if abs(wz) > 1e-6:
            arc = sweep_poses(pose, vx, vy, wz, max(v * HORIZON_S, STEP_M))
            d = min(d, first_hit(ahead, *arc))
        if start.any() and _facing(obst[start], pose, vx, vy):
            d = 0.0
        return d, straight

    def limit(self, vx: float, vy: float, wz: float):
        v = math.hypot(vx, vy)
        if self.pose is None:  # no pose: nothing to sweep against, stale cap only
            k = min(1.0, STALE_CAP / v) if v > 0 else 1.0
            self.info = BrakeInfo(active=k < 1.0, dir="stale")
            return vx * k, vy * k, wz
        pose, now = self.pose, self.now
        obst = self.grid.occupied_points(now, pose["x"], pose["y"], 2.5)
        if v < 1e-6:
            # idle / rotate in place: show the nearest remembered obstacle edge distance
            near = None
            if len(obst):
                c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
                dx, dy = obst[:, 0] - pose["x"], obst[:, 1] - pose["y"]
                bx, by = c * dx + sn * dy, -sn * dx + c * dy
                ex = np.maximum(np.abs(bx) - HALF_LEN, 0)
                ey = np.maximum(np.abs(by) - HALF_WID, 0)
                e = np.hypot(ex, ey)
                i = int(np.argmin(e))
                near = (float(e[i]), _dir(bx[i], by[i]))
            self.info = BrakeInfo(active=False, nearest_m=near[0] if near else None,
                                  dir=near[1] if near else ("stale" if not self.fresh else None))
            return vx, vy, wz
        back = vx < 0 and abs(vx) >= abs(vy)
        d, path = self._free_dist(pose, vx, vy, wz, obst)
        k = ramp(d, STOP_BACK_M if back else STOP_M)
        direction = _dir(vx, vy)
        cap = math.inf
        if back:
            cap = REVERSE_CAP
            unk = self.grid.unknown_points(now, pose["x"], pose["y"], 1.5)
            if unk is None or first_hit(unk, *_short(path, max(0.5, v * HORIZON_S))) < math.inf:
                cap = UNKNOWN_CAP
                direction = "unknown"
        if not self.fresh:
            cap = min(cap, STALE_CAP)
            if direction != "unknown":
                direction = "stale"
        out = v * k
        if 0.0 < k < 1.0 and v >= CREEP_V and out < CREEP_V:
            # heelbench 12-15: in Tight the ramp cut a 0.2 m/s nudge to ~0.05 m/s near the bins; the Go2 does not
            # step at that speed, so it stalled 0.3-0.4 m out and the nudge read it as a brake stop (8 nudges, no
            # way through). Creep at a speed it really walks at until the stop distance (k = 0) stops it.
            out = CREEP_V
        if out > cap:
            out = cap
        f = out / v
        self.info = BrakeInfo(active=f < 0.999, nearest_m=None if math.isinf(d) else d, dir=direction, factor=f,
                              stopped=f < 0.02)
        return vx * f, vy * f, wz


def _short(path, length):
    s, x, y, yaw = path
    m = s <= length
    return s[m], x[m], y[m], yaw[m]


def _facing(pts, pose, vx, vy):
    """True if any point lies beyond the body face the motion heads toward."""
    c, sn = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    dx, dy = pts[:, 0] - pose["x"], pts[:, 1] - pose["y"]
    bx, by = c * dx + sn * dy, -sn * dx + c * dy
    v = math.hypot(vx, vy)
    ux, uy = vx / v, vy / v
    # project on the motion direction; beyond the body's half-extent along it = in the way
    along = bx * ux + by * uy
    across = -bx * uy + by * ux
    half_along = abs(ux) * HALF_LEN + abs(uy) * HALF_WID
    half_across = abs(uy) * HALF_LEN + abs(ux) * HALF_WID
    return bool(((along > half_along - 0.02) & (np.abs(across) <= half_across + CLEAR)).any())
