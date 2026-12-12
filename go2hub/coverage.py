"""Coverage ("seen") grid for the memory lane (PROTOCOL.md "Memory + agent", lane go2mem).

10 cm cells in map frame M that the dog's camera has seen: a 2D frustum (~70 deg HFOV, 0.3-4 m) ray-cast from
the camera, stopped by the merged map's occupied cells (the hit cell itself counts as seen: the camera saw its face).
The grid grows to fit; `origin` is the M position of cell (0, 0)'s corner, rows = y, columns = x (same layout as
the hub's `grid` message). Pure numpy; called from the memory worker thread, never on the event loop.
"""
from __future__ import annotations

import math

import numpy as np

RES = 0.10
HFOV = math.radians(70.0)
NEAR, FAR = 0.30, 4.0
CAM_FWD = 0.30  # Go2 front camera, metres ahead of the body centre
OBST_LO, OBST_HI = 0.15, 1.6  # map voxels this high above the dog's ground block the view
GROW = 64  # cells added per side when the grid has to grow


def occupied_cells(pts_m: np.ndarray, ground_z: float, res: float = RES) -> np.ndarray:
    """Unique (i, j) integer cells (floor(x/res), floor(y/res)) of map points that block the view."""
    if pts_m is None or not len(pts_m):
        return np.zeros((0, 2), np.int64)
    z = pts_m[:, 2] - ground_z
    p = pts_m[(z > OBST_LO) & (z < OBST_HI)]
    if not len(p):
        return np.zeros((0, 2), np.int64)
    return np.unique(np.floor(p[:, :2] / res).astype(np.int64), axis=0)


def known_cells(pts_m: np.ndarray, res: float = RES) -> np.ndarray:
    """Unique cells holding any map point (floor or obstacle): the denominator of coverage_pct."""
    if pts_m is None or not len(pts_m):
        return np.zeros((0, 2), np.int64)
    return np.unique(np.floor(pts_m[:, :2] / res).astype(np.int64), axis=0)


class Coverage:
    def __init__(self, res: float = RES):
        self.res = res
        self.i0 = 0  # global cell index of column 0
        self.j0 = 0
        self.seen = np.zeros((0, 0), np.uint8)  # [row j, col i]
        self.version = 0

    # grid bookkeeping ---------------------------------------------------------------------------------
    def _fit(self, imin, imax, jmin, jmax) -> None:
        h, w = self.seen.shape
        if w and self.i0 <= imin and imax < self.i0 + w and self.j0 <= jmin and jmax < self.j0 + h:
            return
        if not w:
            ni0, nj0, ni1, nj1 = imin - GROW, jmin - GROW, imax + GROW, jmax + GROW
        else:
            ni0 = min(self.i0, imin - GROW) if imin < self.i0 else self.i0
            nj0 = min(self.j0, jmin - GROW) if jmin < self.j0 else self.j0
            ni1 = max(self.i0 + w - 1, imax + GROW) if imax >= self.i0 + w else self.i0 + w - 1
            nj1 = max(self.j0 + h - 1, jmax + GROW) if jmax >= self.j0 + h else self.j0 + h - 1
        g = np.zeros((nj1 - nj0 + 1, ni1 - ni0 + 1), np.uint8)
        if w:
            g[self.j0 - nj0:self.j0 - nj0 + h, self.i0 - ni0:self.i0 - ni0 + w] = self.seen
        self.seen, self.i0, self.j0 = g, ni0, nj0

    def _occ_grid(self, occ: np.ndarray) -> np.ndarray:
        """Occupied cells rasterised on the current grid (same shape as seen)."""
        g = np.zeros(self.seen.shape, bool)
        if len(occ):
            ii, jj = occ[:, 0] - self.i0, occ[:, 1] - self.j0
            k = (ii >= 0) & (ii < g.shape[1]) & (jj >= 0) & (jj < g.shape[0])
            g[jj[k], ii[k]] = True
        return g

    # update -------------------------------------------------------------------------------------------
    def update(self, x: float, y: float, yaw: float, occ: np.ndarray, hfov: float = HFOV, near: float = NEAR,
               far: float = FAR, cam_fwd: float = CAM_FWD) -> int:
        """Mark what a camera on a dog at (x, y, yaw) in M sees. occ: (i, j) occupied cells (occupied_cells).
        Returns the number of newly seen cells."""
        cx, cy = x + cam_fwd * math.cos(yaw), y + cam_fwd * math.sin(yaw)
        r = self.res
        n_rays = max(8, int(math.degrees(hfov) * 1.5))  # ~0.67 deg: 4.7 cm apart at 4 m, below a cell
        ang = yaw + np.linspace(-hfov / 2, hfov / 2, n_rays)
        steps = np.arange(0.0, far + 1e-9, r / 2)  # from the lens: an obstacle closer than `near` still blocks
        px = cx + np.cos(ang)[:, None] * steps[None, :]
        py = cy + np.sin(ang)[:, None] * steps[None, :]
        ii = np.floor(px / r).astype(np.int64)
        jj = np.floor(py / r).astype(np.int64)
        self._fit(int(ii.min()), int(ii.max()), int(jj.min()), int(jj.max()))
        og = self._occ_grid(occ)
        li, lj = ii - self.i0, jj - self.j0
        hit = og[lj, li]  # (rays, steps)
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), steps.size)  # first blocked step per ray
        k = np.arange(steps.size)[None, :]
        vis = (k <= first[:, None]) & (steps[None, :] >= near)
        before = int(self.seen.sum())
        self.seen[lj[vis], li[vis]] = 1
        new = int(self.seen.sum()) - before
        if new:
            self.version += 1
        return new

    # views --------------------------------------------------------------------------------------------
    def seen_cells(self) -> int:
        return int(self.seen.sum())

    def pct(self, known: np.ndarray | None) -> float | None:
        """Seen share of the map's known cells (percent), None without a map."""
        if known is None or not len(known):
            return None
        if not self.seen.size:
            return 0.0
        ii, jj = known[:, 0] - self.i0, known[:, 1] - self.j0
        k = (ii >= 0) & (ii < self.seen.shape[1]) & (jj >= 0) & (jj < self.seen.shape[0])
        s = int(self.seen[jj[k], ii[k]].sum())
        return round(100.0 * s / len(known), 1)

    def as_msg(self) -> dict:
        import base64

        h, w = self.seen.shape
        return {"res": self.res, "origin": [round(self.i0 * self.res, 3), round(self.j0 * self.res, 3)],
                "w": int(w), "h": int(h), "frame": "M", "enc": "u8-b64",
                "b64": base64.b64encode(np.ascontiguousarray(self.seen).tobytes()).decode()}

    # persistence --------------------------------------------------------------------------------------
    def save(self, path) -> None:
        np.savez_compressed(path, seen=self.seen, i0=self.i0, j0=self.j0, res=self.res)

    @classmethod
    def load(cls, path) -> "Coverage":
        z = np.load(path)
        c = cls(float(z["res"]))
        c.seen, c.i0, c.j0 = z["seen"].astype(np.uint8), int(z["i0"]), int(z["j0"])
        return c
