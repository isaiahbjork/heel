"""2D obstacle memory in odom: 5 cm cells, 8 m window that follows the dog.

Per LiDAR frame (points in odom, ground z known):
- obstacle cells: points 0.08-0.5 m above ground, outside the dog's own body;
- seen-free cells: floor hits (no obstacle in the cell) and cells on the 2D
  ray from the LiDAR (on the head) to each obstacle / floor hit.
A cell is occupied if it was last seen occupied and no later frame saw it free,
and: inside the area the scan sees now (within SEEN_R of the LiDAR, outside the
body's rear shadow) for at most DECAY_S after it was last seen occupied, so
people walking by leave no ghosts; outside it (occluded, e.g. low behind the
dog) for MEMORY_S, so an obstacle passed on the way in still counts when
reversing blind.
"""
import math

import numpy as np

RES = 0.05
SIZE = 160  # cells per side: 8 m
MEMORY_S = 60.0  # occluded cells
DECAY_S = 2.5  # cells the scan sees now
SEEN_R = 3.0
SHADOW_LEN, SHADOW_WID = 1.2, 0.45  # low area behind the body the head LiDAR cannot see (UNVERIFIED)
FLOOR_M, TOP_M = 0.08, 0.50
LIDAR_FWD = 0.28  # L1 on the head, metres ahead of the body origin (UNVERIFIED, used only for line of sight)
BODY_HALF_LEN, BODY_HALF_WID = 0.35, 0.155
SELF_PAD = 0.0  # the voxel map holds no returns from the dog itself (live garage capture: none at the body edges in 142 frames)

UNKNOWN, FREE, OCC = 0, 1, 2


class MemGrid:
    def __init__(self, size=SIZE, res=RES):
        self.n, self.res = size, res
        self.ox = self.oy = None  # odom position of cell (0, 0) corner
        self.occ_t = np.zeros((size, size), np.float64)  # last seen occupied (0 = never)
        self.free_t = np.zeros((size, size), np.float64)  # last seen free (0 = never)
        self.pose = None  # pose of the last integrated frame
        self._seen = None  # seen_mask for that pose, computed once per frame

    # window ---------------------------------------------------------------
    def _recenter(self, x, y):
        half = self.n * self.res / 2
        nox = math.floor((x - half) / self.res) * self.res
        noy = math.floor((y - half) / self.res) * self.res
        if self.ox is None:
            self.ox, self.oy = nox, noy
            return
        if abs(x - (self.ox + half)) < half / 2 and abs(y - (self.oy + half)) < half / 2:
            return
        di = int(round((nox - self.ox) / self.res))
        dj = int(round((noy - self.oy) / self.res))
        for name in ("occ_t", "free_t"):
            a = getattr(self, name)
            b = np.zeros_like(a)
            src_i = slice(max(di, 0), self.n + min(di, 0))
            dst_i = slice(max(-di, 0), self.n + min(-di, 0))
            src_j = slice(max(dj, 0), self.n + min(dj, 0))
            dst_j = slice(max(-dj, 0), self.n + min(-dj, 0))
            b[dst_i, dst_j] = a[src_i, src_j]
            setattr(self, name, b)
        self.ox, self.oy = nox, noy

    def idx(self, x, y):
        return np.floor((x - self.ox) / self.res).astype(np.int64), np.floor((y - self.oy) / self.res).astype(np.int64)

    def centers(self, i, j):
        return self.ox + (i + 0.5) * self.res, self.oy + (j + 0.5) * self.res

    # update -----------------------------------------------------------------
    def integrate(self, pts: np.ndarray, pose: dict, ground_z: float, now: float) -> None:
        self._recenter(pose["x"], pose["y"])
        self.pose = dict(pose)
        self._seen = None
        c, s = math.cos(pose["yaw"]), math.sin(pose["yaw"])
        dx, dy = pts[:, 0] - pose["x"], pts[:, 1] - pose["y"]
        bx, by = c * dx + s * dy, -s * dx + c * dy
        h = pts[:, 2] - ground_z
        own = (np.abs(bx) <= BODY_HALF_LEN + SELF_PAD) & (np.abs(by) <= BODY_HALF_WID + SELF_PAD)
        obst = (h >= FLOOR_M) & (h <= TOP_M) & ~own
        floor = (h < FLOOR_M) & (h > -0.15) & ~own
        n = self.n

        def cells(mask):
            i, j = self.idx(pts[mask, 0], pts[mask, 1])
            ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            return np.unique(i[ok] * n + j[ok])

        occ = cells(obst)
        flo = np.setdiff1d(cells(floor), occ)
        # line of sight: 2D rays from the LiDAR to every hit; cells before the hit are seen free
        lx, ly = pose["x"] + LIDAR_FWD * c, pose["y"] + LIDAR_FWD * s
        targets = occ  # floor hits mark themselves free; rays to obstacles clear what lies before them
        free = [flo]
        if len(targets):
            tx, ty = self.centers(targets // n, targets % n)
            dist = np.hypot(tx - lx, ty - ly)
            steps = np.arange(0.0, dist.max(), self.res * 0.7)
            frac = steps[None, :] / np.maximum(dist[:, None], 1e-6)
            keep = (steps[None, :] < dist[:, None] - self.res)  # stop before the hit cell
            rx = (lx + (tx - lx)[:, None] * frac)[keep]
            ry = (ly + (ty - ly)[:, None] * frac)[keep]
            i, j = self.idx(rx, ry)
            ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)
            free.append(np.unique(i[ok] * n + j[ok]))
        # the cells under the dog are free (it stands there), though the LiDAR cannot see them
        L, W = BODY_HALF_LEN + SELF_PAD, BODY_HALF_WID + SELF_PAD
        fx, fy = np.meshgrid(np.arange(-L, L + 1e-9, self.res / 2),
                             np.arange(-W, W + 1e-9, self.res / 2))
        fi, fj = self.idx(pose["x"] + c * fx.ravel() - s * fy.ravel(), pose["y"] + s * fx.ravel() + c * fy.ravel())
        ok = (fi >= 0) & (fi < n) & (fj >= 0) & (fj < n)
        free.append(np.unique(fi[ok] * n + fj[ok]))
        free = np.setdiff1d(np.concatenate(free), occ)
        self.free_t.flat[free] = now
        self.occ_t.flat[occ] = now

    # queries ----------------------------------------------------------------
    def seen_mask(self) -> np.ndarray:
        """Cells the head LiDAR sees from the last frame's pose."""
        if self.pose is None:
            return np.zeros((self.n, self.n), bool)
        if self._seen is not None:
            return self._seen
        p = self.pose
        c, s = math.cos(p["yaw"]), math.sin(p["yaw"])
        i = np.arange(self.n)
        cx, cy = self.centers(i[:, None], i[None, :])
        dx, dy = cx - p["x"], cy - p["y"]
        bx, by = c * dx + s * dy, -s * dx + c * dy
        near = np.hypot(bx - LIDAR_FWD, by) <= SEEN_R
        shadow = (bx < -BODY_HALF_LEN + 0.1) & (bx > -BODY_HALF_LEN - SHADOW_LEN) & (np.abs(by) < SHADOW_WID)
        self._seen = near & ~shadow
        return self._seen

    def state(self, now: float) -> np.ndarray:
        """uint8 grid: 0 unknown, 1 free, 2 occupied. Index [i, j] = (x, y)."""
        out = np.zeros((self.n, self.n), np.uint8)
        known = (self.occ_t > 0) | (self.free_t > 0)
        out[known] = FREE
        age = now - self.occ_t
        keep = np.where(self.seen_mask(), age < DECAY_S, age < MEMORY_S)
        occ = (self.occ_t > 0) & keep & (self.occ_t >= self.free_t)
        out[occ] = OCC
        return out

    def occupied_points(self, now: float, x: float, y: float, radius: float):
        """Odom centres of occupied cells within radius."""
        if self.ox is None:
            return np.empty((0, 2))
        st = self.state(now)
        i, j = np.nonzero(st == OCC)
        cx, cy = self.centers(i, j)
        near = np.hypot(cx - x, cy - y) <= radius
        return np.column_stack((cx[near], cy[near]))

    def unknown_points(self, now: float, x: float, y: float, radius: float):
        if self.ox is None:
            return None  # nothing ever seen
        st = self.state(now)
        r = int(radius / self.res) + 1
        ci, cj = self.idx(np.array([x]), np.array([y]))
        ci, cj = int(ci[0]), int(cj[0])
        i0, i1 = max(ci - r, 0), min(ci + r + 1, self.n)
        j0, j1 = max(cj - r, 0), min(cj + r + 1, self.n)
        sub = st[i0:i1, j0:j1]
        i, j = np.nonzero(sub == UNKNOWN)
        cx, cy = self.centers(i + i0, j + j0)
        return np.column_stack((cx, cy))
