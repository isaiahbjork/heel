"""Merged site map (PROTOCOL.md "Merged site map"): one persisted map in frame M, three layers, live dog LiDAR wins.

  base  phone scan (static)                 \\
  past  dog LiDAR from earlier sessions      > 5 cm voxels in M, packed int64 keys, sorted
  live  dog LiDAR this session              /
merged = live, else past, else base, per xy column. Each live frame replaces every column it touches
(column carving, same rule as DimOS's VoxelGridMapper), so a new obstacle shows up in one frame and a removed
one disappears as soon as its column is seen without it.

M relates to the dog's odom by a 4-DOF transform: M = Rz(yaw) * odom + t (`m_from_odom`, an Align4 whose
"P" side is odom). Pure numpy.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .phonescan import Align4, solve_icp

log = logging.getLogger("go2hub.sitemap")

RES = 0.05
BITS = 21
BIAS = 1 << (BITS - 1)
MASK = (1 << BITS) - 1
MAPS_DIR = Path(os.environ.get("GO2HUB_MAPS", Path(__file__).with_name("maps")))
NAME_RE = re.compile(r"^[A-Za-z0-9 _.-]{1,48}$")


def keys_of(pts: np.ndarray) -> np.ndarray:
    v = np.floor(np.asarray(pts, dtype=np.float64) / RES).astype(np.int64) + BIAS
    v = v[np.all((v >= 0) & (v <= MASK), axis=1)]
    return np.unique((v[:, 0] << (2 * BITS)) | (v[:, 1] << BITS) | v[:, 2])


def pts_of(k: np.ndarray) -> np.ndarray:
    out = np.empty((len(k), 3), dtype=np.float64)
    out[:, 0] = (k >> (2 * BITS)) - BIAS
    out[:, 1] = ((k >> BITS) & MASK) - BIAS
    out[:, 2] = (k & MASK) - BIAS
    return (out + 0.5) * RES


def cols_of(k: np.ndarray) -> np.ndarray:
    return k >> BITS


def drop_cols(keys: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """keys (sorted) without any voxel whose column is in cols (sorted unique). O(n) range delete."""
    if not len(keys) or not len(cols):
        return keys
    starts = np.searchsorted(keys, cols << BITS, side="left")
    ends = np.searchsorted(keys, (cols + 1) << BITS, side="left")
    delta = np.zeros(len(keys) + 1, dtype=np.int32)
    np.add.at(delta, starts, 1)
    np.add.at(delta, ends, -1)
    return keys[np.cumsum(delta[:-1]) == 0]


def in_cols(keys: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Mask: voxel's column is in cols (sorted unique)."""
    if not len(keys) or not len(cols):
        return np.zeros(len(keys), dtype=bool)
    c = cols_of(keys)
    i = np.searchsorted(cols, c)
    i[i >= len(cols)] = len(cols) - 1
    return cols[i] == c


def inverse(a: Align4) -> Align4:
    """Align4 maps X -> Y; returns Y -> X."""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    x, y = -(c * a.x + s * a.y), -(-s * a.x + c * a.y)
    return Align4(x=x, y=y, z=-a.z, yaw=-a.yaw)


def compose(a: Align4, b: Align4) -> Align4:
    """(a * b)(p) = a(b(p))."""
    c, s = math.cos(a.yaw), math.sin(a.yaw)
    return Align4(x=a.x + c * b.x - s * b.y, y=a.y + s * b.x + c * b.y, z=a.z + b.z,
                  yaw=(a.yaw + b.yaw + math.pi) % (2 * math.pi) - math.pi)


class SiteMap:
    def __init__(self, name: str | None = None):
        self.name = name
        self.saved: float | None = None
        self.base = np.zeros(0, np.int64)
        self.past = np.zeros(0, np.int64)
        self.live = np.zeros(0, np.int64)
        self.live_cols = np.zeros(0, np.int64)
        self.m_from_odom: Align4 | None = Align4()  # new map: M = odom
        self.method: str | None = "new"
        self.residual_m: float | None = None
        self.icp: dict | None = None
        self.reason: str | None = None
        self.m_from_phone_saved: Align4 | None = None  # T_M_P of the AR world saved with this map
        self.phone_in_map = False  # the phone runs on that saved AR world right now
        self.version = 0  # bumps when merged content or localization changes
        self.frames = 0

    # live ---------------------------------------------------------------------------------------------
    def add_live(self, pts_odom: np.ndarray) -> int:
        """One dog LiDAR frame (odom). Returns the number of columns it replaced (0 when not localized)."""
        if self.m_from_odom is None or pts_odom is None or not len(pts_odom):
            return 0
        k = keys_of(self.m_from_odom.p_to_odom(pts_odom))
        cols = np.unique(cols_of(k))
        live = drop_cols(self.live, cols)
        self.live = np.union1d(live, k)
        self.live_cols = np.union1d(self.live_cols, cols)
        self.frames += 1
        return len(cols)

    def add_base(self, pts_m: np.ndarray) -> int:
        if not len(pts_m):
            return 0
        n0 = len(self.base)
        self.base = np.union1d(self.base, keys_of(pts_m))
        added = len(self.base) - n0
        if added:
            self.version += 1
        return added

    # views --------------------------------------------------------------------------------------------
    def merged(self, exclude_live=False) -> np.ndarray:
        """Merged voxel keys in M. exclude_live: leave out columns the dog has seen this session."""
        past = self.past[~in_cols(self.past, self.live_cols)]
        pcols = np.unique(cols_of(self.past))
        base = self.base[~in_cols(self.base, np.union1d(pcols, self.live_cols))]
        parts = [past, base] if exclude_live else [self.live, past, base]
        return np.unique(np.concatenate(parts)) if any(len(p) for p in parts) else np.zeros(0, np.int64)

    def prior_for_planner(self, dog_xy_odom, clear_m=0.8, exclude_live=True) -> np.ndarray | None:
        """Merged map (minus this session's seen columns) in odom, for the DimOS planner."""
        if self.m_from_odom is None:
            return None
        k = self.merged(exclude_live=exclude_live)
        if not len(k):
            return None
        o = inverse(self.m_from_odom).p_to_odom(pts_of(k))
        o = o[np.hypot(o[:, 0] - dog_xy_odom[0], o[:, 1] - dog_xy_odom[1]) > clear_m]
        return o if len(o) else None

    # localization -------------------------------------------------------------------------------------
    def set_localized(self, m_from_odom: Align4 | None, method: str | None, residual=None, icp=None, reason=None):
        old = self.m_from_odom
        if old is not None and m_from_odom is not None and len(self.live):
            d = math.hypot(old.x - m_from_odom.x, old.y - m_from_odom.y)
            if d > 0.3 or abs(math.remainder(old.yaw - m_from_odom.yaw, 2 * math.pi)) > math.radians(5):
                # the live layer was placed with a wrong guess: drop it, the next frames rebuild it
                self.live, self.live_cols = np.zeros(0, np.int64), np.zeros(0, np.int64)
        self.m_from_odom, self.method, self.residual_m, self.icp, self.reason = m_from_odom, method, residual, icp, reason
        self.version += 1
        if m_from_odom is not None:
            log.info("map %s localized by %s: yaw %.1f deg, t (%.2f, %.2f, %.2f), residual %s",
                     self.name, method, math.degrees(m_from_odom.yaw), m_from_odom.x, m_from_odom.y, m_from_odom.z, residual)

    def relocalize_icp(self, dog_pts_odom: np.ndarray, dog_ground_odom: float, prior: Align4 | None = None) -> dict:
        """ICP of the dog's current frame against the merged map. solve_icp aligns a big cloud (src) to the small
        dog window (dst): src = map (M), dst = dog (odom) -> odom = T(M); invert for M = T^-1(odom)."""
        mp = pts_of(self.merged())
        r = solve_icp(mp, np.asarray(dog_pts_odom, np.float64), dog_ground_odom,
                      inverse(prior) if prior is not None else None)
        if r.get("align") is not None:
            r["m_from_odom"] = inverse(r["align"])
        return r

    # status -------------------------------------------------------------------------------------------
    def status(self) -> dict:
        a = self.m_from_odom
        return {"t": "map_status", "name": self.name, "saved": self.saved, "localized": a is not None,
                "method": self.method, "T_M_odom": a.as_dict() if a else None,
                "residual_m": None if self.residual_m is None else round(self.residual_m, 4), "icp": self.icp,
                "base_points": int(len(self.base)), "past_points": int(len(self.past)),
                "live_points": int(len(self.live)), "live_columns": int(len(self.live_cols)),
                "phone_in_map": self.phone_in_map, "has_phone_frame": self.m_from_phone_saved is not None,
                "reason": self.reason, "ts": time.time()}

    def summary(self) -> dict:
        a = self.m_from_odom
        return {"name": self.name, "localized": a is not None, "method": self.method,
                "residual_m": None if self.residual_m is None else round(self.residual_m, 4),
                "points": int(len(self.base) + len(self.past) + len(self.live)),
                # go2view3d (3D map view): the app draws in M and needs odom -> M for the dog, path and goal
                "T_M_odom": a.as_dict() if a else None, "version": self.version,
                "has_phone_frame": self.m_from_phone_saved is not None}

    # 3D view (go2view3d) --------------------------------------------------------------------------------
    def cloud(self, max_points: int = 80000) -> tuple[np.ndarray, np.ndarray, float]:
        """Merged map for the phone's 3D view: (xyz in M float32 Nx3, layer uint8 N: 0 base, 1 past, 2 live,
        voxel size used). Same per-column rule as `merged` (live, else past, else base). Thinned with a coarser
        voxel grid (one point per cell, live first) until it fits in max_points."""
        past = self.past[~in_cols(self.past, self.live_cols)]
        pcols = np.unique(cols_of(self.past))
        base = self.base[~in_cols(self.base, np.union1d(pcols, self.live_cols))]
        parts = [(self.live, 2), (past, 1), (base, 0)]
        k = np.concatenate([p for p, _ in parts]) if any(len(p) for p, _ in parts) else np.zeros(0, np.int64)
        lay = np.concatenate([np.full(len(p), v, np.uint8) for p, v in parts]) if len(k) else np.zeros(0, np.uint8)
        pts = pts_of(k)
        res = RES
        if len(pts) > max_points:
            # Coarser grid: start near the size that fits (points ~ surfaces, so count ~ 1/res^2), then step
            # 1.2x. Cells packed into one int64 key (1D unique, ~10x faster than unique(axis=0)).
            res = RES * max(1.2, (len(pts) / max_points) ** 0.5 * 0.9)
            lo = np.floor(pts.min(axis=0) / RES).astype(np.int64)
            while True:
                q = np.floor(pts / res).astype(np.int64) - np.floor(lo * RES / res).astype(np.int64)
                key = (q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2]
                _, first = np.unique(key, return_index=True)  # first = live before past before base
                if len(first) <= max_points:
                    break
                res *= 1.2
            first.sort()
            pts, lay = pts[first], lay[first]
        return pts.astype(np.float32), lay, res

    # persistence --------------------------------------------------------------------------------------
    def save(self, name: str, m_from_phone: Align4 | None, maps_dir: Path | None = None) -> Path:
        maps_dir = maps_dir or MAPS_DIR
        if not NAME_RE.match(name or ""):
            raise ValueError("name: 1-48 letters, digits, space, _ . -")
        maps_dir.mkdir(parents=True, exist_ok=True)
        past = np.union1d(self.live, self.past[~in_cols(self.past, self.live_cols)])  # live wins
        p = maps_dir / f"{name}.npz"
        np.savez_compressed(p, base=self.base, past=past)
        meta = {"name": name, "saved": time.time(), "res": RES, "frame": "M (z up)",
                "m_from_phone": m_from_phone.as_dict() if m_from_phone else None,
                "base_points": int(len(self.base)), "past_points": int(len(past))}
        p.with_suffix(".json").write_text(json.dumps(meta, indent=1))
        self.name, self.saved = name, meta["saved"]
        if m_from_phone is not None:
            self.m_from_phone_saved = m_from_phone
        log.info("map saved %s: base %d, past %d voxels", p, len(self.base), len(past))
        return p

    @classmethod
    def load(cls, name: str, maps_dir: Path | None = None) -> "SiteMap":
        maps_dir = maps_dir or MAPS_DIR
        if not NAME_RE.match(name or ""):
            raise ValueError("bad map name")
        p = maps_dir / f"{name}.npz"
        z = np.load(p)
        meta = json.loads(p.with_suffix(".json").read_text())
        m = cls(name)
        m.base, m.past = z["base"].astype(np.int64), z["past"].astype(np.int64)
        m.saved = meta.get("saved")
        mp = meta.get("m_from_phone")
        m.m_from_phone_saved = Align4(**mp) if mp else None
        m.m_from_odom, m.method = None, None  # a new session's odom: relocalize first
        m.reason = "loaded: relocalize (tag with the phone in the saved AR world, or ICP)"
        m.version += 1
        return m

    @staticmethod
    def listing(maps_dir: Path | None = None) -> list[dict]:
        maps_dir = maps_dir or MAPS_DIR
        out = []
        for j in sorted(maps_dir.glob("*.json")) if maps_dir.exists() else []:
            try:
                meta = json.loads(j.read_text())
            except ValueError:
                continue
            out.append({"name": meta.get("name"), "saved": meta.get("saved"), "base_points": meta.get("base_points"),
                        "past_points": meta.get("past_points"), "has_phone_frame": meta.get("m_from_phone") is not None})
        return out
