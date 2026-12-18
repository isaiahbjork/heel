"""Things standing at walls, found in the LiDAR occupancy grid (12-18).

Why: a small item hides in the strip between a wall and whatever stands at it (bin, barrel, bush, tree, AC unit).
That strip is seen only by a camera close to the wall looking ALONG it, from each open end. Until 12-18 the search
agent decided by itself which things to check and wrote them in its notebook; the checks hung on those notes and the
agent stopped writing them to save time. Here the harness finds the things itself, so nothing depends on notes.

Pure geometry on locate.Occ (numpy only):
  walls(pts)            straight runs of occupied cells (RANSAC): long ones first, then short thin ones
  find(occ, x, y, r)    the objects within r of (x, y) that stand within OBJ_GAP_MAX of a wall, each with its
                        line-up ends: where to put the lens and which way to look
  shot_hits(end, shot)  was this photo taken down the wall line from that end
"""
from __future__ import annotations

import math

import numpy as np

WALL_LONG_M = 2.2  # a wall: straight run of occupied cells at least this long ...
WALL_SHORT_M = 1.0  # ... or a short thin one (gate, wall stub) that is not parallel to a long wall close by
WALL_BAND_M = 0.18  # cells this close to a wall line are the wall itself (thick / noisy walls)
RUN_GAP_M = 0.35  # a wall run is broken by a gap this long
BRIDGE_M = 1.5  # ... but pieces on the line of a long run, this close, are the same wall (occluded stretches)
OBJ_GAP_MAX_M = 0.9  # an object whose nearest cell is within this of a wall stands "at" it
OBJ_MIN_CELLS = 6  # and at least OBJ_MIN_LEN_M across: smaller is a speck, a stone, a pipe
OBJ_MIN_LEN_M = 0.2
BLOCK_CELLS = 3  # this many cells of something else in the lens strip close an end
OBJ_MAX_LEN_M = 4.5  # longer clusters are clutter / unmodelled walls: skipped
JOIN_M = 0.22  # cells this close together are one object (bins come out as sparse dots)
LINE_OFF_M = 0.2  # the lens line: this far off the wall (12-18 demo: 0.1-0.2 m)
LINE_BACK_M = 1.0  # stand this far out along the wall from the object's end
LINE_PERP_MAX_M = 0.5  # a line shot: lens no further off the wall than this
LINE_ALONG_MAX_M = 2.6  # ... and no further out along the wall from the object's end than this
LINE_FACE_DEG = 30.0  # ... facing back along the wall within this


def _runs(s: np.ndarray, gap: float) -> list[tuple[float, float, int]]:
    """Sorted along-line coordinates -> [(s0, s1, count)] split at gaps."""
    if not len(s):
        return []
    s = np.sort(s)
    cut = np.nonzero(np.diff(s) > gap)[0]
    out, a = [], 0
    for c in list(cut) + [len(s) - 1]:
        out.append((float(s[a]), float(s[c]), int(c - a + 1)))
        a = c + 1
    return out


def _fit(q: np.ndarray):
    c = q.mean(0)
    _w, vecs = np.linalg.eigh(np.cov((q - c).T))
    u = vecs[:, 1] / np.linalg.norm(vecs[:, 1])
    return c, u, np.array([-u[1], u[0]])


def walls(pts: np.ndarray, min_len: float = WALL_LONG_M, max_lines: int = 14, seed: int = 0):
    """-> (segments, is_wall mask). A segment: {"c": point on the line, "u": unit along, "n": unit normal,
    "s0", "s1": extent along u from c}. Sequential RANSAC; each found line takes the cells in its band."""
    n_pts = len(pts)
    is_wall = np.zeros(n_pts, bool)
    pool = np.ones(n_pts, bool)  # cells still allowed to seed / support a line
    segs: list[dict] = []
    rng = np.random.default_rng(seed)
    for _ in range(max_lines):
        idx = np.nonzero(pool)[0]
        if len(idx) < 12:
            break
        P = pts[idx]
        best = None
        for _k in range(220):
            i, j = rng.integers(len(P)), rng.integers(len(P))
            v = P[j] - P[i]
            nv = float(np.hypot(v[0], v[1]))
            if nv < 0.8:
                continue
            u = v / nv
            n = np.array([-u[1], u[0]])
            inl = np.abs((P - P[i]) @ n) <= 0.07
            k = int(inl.sum())
            if best is None or k > best[0]:
                best = (k, inl)
        if best is None or best[0] < 12:
            break
        q = P[best[1]]
        c, u, n = _fit(q)
        d_all = (pts - c) @ n
        s_all = (pts - c) @ u
        near = np.abs(d_all) <= 0.07
        kept = False
        runs = _runs(s_all[near & pool], RUN_GAP_M)
        long_ = [k for k, (s0, s1, cnt) in enumerate(runs) if s1 - s0 >= min_len and cnt >= max(12, (s1 - s0) * 9)]
        taken: list[tuple[float, float]] = []
        for k in long_:
            s0, s1, _cnt = runs[k]
            # a bin hides the stretch of wall behind it: pieces on the same line within BRIDGE_M are the same wall
            j = k
            while j + 1 < len(runs) and runs[j + 1][0] - s1 <= BRIDGE_M:
                j += 1
                s1 = runs[j][1]
            j = k
            while j - 1 >= 0 and s0 - runs[j - 1][1] <= BRIDGE_M:
                j -= 1
                s0 = runs[j][0]
            if any(s0 <= b1 and a1 <= s1 for a1, b1 in taken):
                continue  # two long runs bridged into the same stretch
            taken.append((s0, s1))
            segs.append({"c": c, "u": u, "n": n, "s0": s0, "s1": s1})
            band = (np.abs(d_all) <= WALL_BAND_M) & (s_all >= s0 - 0.2) & (s_all <= s1 + 0.2)
            is_wall |= band
            pool &= ~band
            kept = True
        if not kept:
            pool[idx[best[1]]] = False  # these cells make no wall: do not seed from them again
    return segs, is_wall


def _clusters(pts: np.ndarray, res: float) -> list[np.ndarray]:
    """Index arrays of the connected groups of points (cells within JOIN_M of each other)."""
    if not len(pts):
        return []
    k = max(1, int(round(JOIN_M / res)))
    ij = np.floor(pts / res).astype(int)
    ij -= ij.min(0)
    h, w = ij[:, 1].max() + 1, ij[:, 0].max() + 1
    grid = -np.ones((h, w), int)
    grid[ij[:, 1], ij[:, 0]] = np.arange(len(pts))
    label = -np.ones(len(pts), int)
    out = []
    for start in range(len(pts)):
        if label[start] >= 0:
            continue
        stack, members = [start], []
        label[start] = len(out)
        while stack:
            a = stack.pop()
            members.append(a)
            x, y = ij[a]
            sub = grid[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1]
            for b in sub[sub >= 0]:
                if label[b] < 0:
                    label[b] = len(out)
                    stack.append(int(b))
        out.append(np.array(members))
    return out


def _free_strip(things: np.ndarray, res: float, w: dict, side: float, a0: float, a1: float, own: np.ndarray) -> bool:
    """Is the strip the dog needs along the wall (0.05..0.45 m off it, on `side`) free of other things between
    along-wall a0 and a1? things: Nx2 cells that are not wall; own: the object's own cells (do not count)."""
    if not len(things):
        return True
    c, u, n = w["c"], w["u"], w["n"] * side
    lo, hi = min(a0, a1), max(a0, a1)
    al = (things - c) @ u
    pe = (things - c) @ n
    hit = (al >= lo - res / 2) & (al <= hi + res / 2) & (pe >= 0.05) & (pe <= 0.45)
    if len(own) and hit.any():
        h = things[hit]
        d = np.min(np.hypot(h[:, None, 0] - own[None, :, 0], h[:, None, 1] - own[None, :, 1]), 1)
        return int((d >= res * 1.5).sum()) < BLOCK_CELLS
    return int(hit.sum()) < BLOCK_CELLS  # a speck or two does not close an end


def find(occ, x: float, y: float, r: float = 5.0) -> list[dict]:
    """Objects standing at a wall within r of (x, y). Each: {"x","y": centre, "len": extent along the wall,
    "gap": nearest cell to the wall, "cells": n, "ends": [{"wall": i, "spot": (x, y) where the lens goes,
    "yaw": heading that looks back along the wall at the object, "ex","ey": unit vector from the object to that
    end, "ax","ay": the object's end point on the lens line, "wx","wy","nx","ny": a wall point + the normal toward
    the object, "closed": bool}], "corner": bool}."""
    if occ is None:
        return []
    res = occ.res
    rf = r + 1.5  # walls are fitted on a wider patch than the objects reported
    i0, i1 = int((x - rf - occ.ox) / res), int((x + rf - occ.ox) / res) + 1
    j0, j1 = int((y - rf - occ.oy) / res), int((y + rf - occ.oy) / res) + 1
    i0, j0 = max(i0, 0), max(j0, 0)
    jj, ii = np.nonzero(occ.occ[j0:j1, i0:i1])
    if len(ii) < 12:
        return []
    pts = np.stack([occ.ox + (ii + i0 + 0.5) * res, occ.oy + (jj + j0 + 0.5) * res], 1)
    segs, is_wall = walls(pts)
    rest = np.nonzero(~is_wall)[0]
    things = pts[rest]
    groups = _clusters(pts[rest], res)
    # short thin straight groups that are not parallel to a long wall close by are walls too (gate, wall stub)
    objs = []
    for g in groups:
        q = pts[rest[g]]
        if len(q) < OBJ_MIN_CELLS:
            continue
        c, u, n = _fit(q) if len(q) >= 3 else (q.mean(0), np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        s = (q - c) @ u
        d = (q - c) @ n
        length, thick = float(s.max() - s.min()), float(d.max() - d.min())
        if length < OBJ_MIN_LEN_M:
            continue
        if length >= WALL_SHORT_M and thick <= 0.22:
            par = any(abs(float(u @ w["u"])) > 0.9 and abs(float((c - w["c"]) @ w["n"])) <= OBJ_GAP_MAX_M + 0.3
                      and w["s0"] - 0.5 <= float((c - w["c"]) @ w["u"]) <= w["s1"] + 0.5 for w in segs)
            if not par:
                segs.append({"c": c, "u": u, "n": n, "s0": float(s.min()), "s1": float(s.max()), "short": True})
                continue
        objs.append(q)
    out = []
    for q in objs:
        c = q.mean(0)
        if math.hypot(c[0] - x, c[1] - y) > r:
            continue
        ends, used = [], 0
        ext = 0.0
        gap_min = None
        for wi, w in enumerate(segs):
            dq = (q - w["c"]) @ w["n"]
            sq = (q - w["c"]) @ w["u"]
            side = 1.0 if float(np.median(dq)) >= 0 else -1.0
            gap = float(np.min(np.abs(dq)))
            if gap > OBJ_GAP_MAX_M or sq.max() < w["s0"] - 0.3 or sq.min() > w["s1"] + 0.3:
                continue
            a_lo, a_hi = float(sq.min()), float(sq.max())
            if a_hi - a_lo > OBJ_MAX_LEN_M:
                continue
            used += 1
            ext = max(ext, a_hi - a_lo)
            gap_min = gap if gap_min is None else min(gap_min, gap)
            n = w["n"] * side
            for sgn, a_end in ((1.0, a_hi), (-1.0, a_lo)):
                e = w["u"] * sgn
                closed, back = True, LINE_BACK_M
                for back in (LINE_BACK_M, 0.75, 0.5):
                    a_st = a_end + sgn * back
                    if _free_strip(things, res, w, side, a_end + sgn * 0.12, a_st + sgn * 0.25, q):
                        closed = False
                        break
                # another wall right across the lens line (a corner) closes the end
                st = w["c"] + w["u"] * (a_end + sgn * back) + n * LINE_OFF_M
                for o in segs:
                    if o is w:
                        continue
                    do = float((st - o["c"]) @ o["n"])
                    so = float((st - o["c"]) @ o["u"])
                    obj_side = float((c - o["c"]) @ o["n"])
                    if o["s0"] - 0.2 <= so <= o["s1"] + 0.2 and (abs(do) < 0.3 or do * obj_side < 0):
                        closed = True
                ax = w["c"] + w["u"] * a_end + n * LINE_OFF_M
                ends.append({"wall": wi, "spot": (round(float(st[0]), 2), round(float(st[1]), 2)),
                             "yaw": round(math.degrees(math.atan2(-e[1], -e[0]))), "ex": float(e[0]), "ey": float(e[1]),
                             "ax": float(ax[0]), "ay": float(ax[1]), "wx": float(w["c"][0]), "wy": float(w["c"][1]),
                             "nx": float(n[0]), "ny": float(n[1]), "closed": closed})
        if not ends:
            continue
        out.append({"x": round(float(c[0]), 2), "y": round(float(c[1]), 2), "len": round(ext, 2),
                    "gap": round(gap_min or 0.0, 2), "cells": int(len(q)), "ends": ends, "corner": used > 1})
    return out


def shot_hits(end: dict, sx: float, sy: float, syaw: float) -> bool:
    """A photo with the lens at (sx, sy) heading syaw: is it a down-the-line shot for this end? Lens within
    LINE_PERP_MAX_M of the wall on the object's side, out along the wall past the object's end, facing back."""
    perp = (sx - end["wx"]) * end["nx"] + (sy - end["wy"]) * end["ny"]
    along = (sx - end["ax"]) * end["ex"] + (sy - end["ay"]) * end["ey"]
    facing = math.cos(syaw) * -end["ex"] + math.sin(syaw) * -end["ey"]
    return (0.0 < perp <= LINE_PERP_MAX_M and -0.2 <= along <= LINE_ALONG_MAX_M
            and facing >= math.cos(math.radians(LINE_FACE_DEG)))
