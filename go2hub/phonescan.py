"""Phone scan, phone-to-dog alignment, phone goals (PROTOCOL.md "Phone scan, alignment, go-to").

Frames
  AR    the phone's ARKit world: metres, y up, gravity aligned.
  P     AR made z-up: P = (AR.x, -AR.z, AR.y). A proper rotation (det +1).
  odom  the dog's odom frame (z up).
Both P and odom are gravity aligned, so the alignment is 4-DOF:
  odom = Rz(yaw) @ P + (x, y, z)

Primary: an AprilTag (tag36h11 id 0) flat on the dog's back, HEAD edge toward the dog's head. The phone
sends the tag's 4 corners in AR; the hub knows the dog pose in odom, so each sighting gives one alignment.
Fallback: ICP of the phone's LiDAR-mesh points against the dog's voxel map (2D, obstacle height band),
global yaw sweep + FFT correlation when there is no prior, then trimmed point-to-point ICP.

Pure numpy (the hub venv has no scipy).
"""
from __future__ import annotations

import base64
import logging
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("go2hub.phonescan")

TAG_DX = float(os.environ.get("GO2SCAN_TAG_DX", 0.17))  # tag centre ahead of the body origin, body frame. tag moved forward so the handle stays free; measured from photos: tag centre 184 mm behind the nose tip, front thigh axis ~163 mm, URDF hip x 0.1934 m -> ~0.17 m ahead (+-2 cm, photo estimate)
TAG_DZ = float(os.environ.get("GO2SCAN_TAG_DZ", 0.075))  # tag centre above the body origin (UNVERIFIED)
AUTO_N = 5  # sightings within AUTO_WINDOW_S for an automatic tag alignment
AUTO_WINDOW_S = 2.0
STILL_V, STILL_W = 0.05, 0.05  # dog counts as still below these (m/s, rad/s)
POSE_STALE_S = 1.0
PHONE_ACTIVE_S = 10.0
SCAN_VOXEL = 0.05
SCAN_MAX = 400_000
KEEP_S = 120.0  # tag sightings kept for multi-spot refinement
MAX_TILT_DEG = 35.0  # tag normal vs vertical: more = not flat on the back (or a bad sighting)


def ar_to_p(a) -> np.ndarray:
    """AR (y up) -> P (z up). Works on (3,) or (N, 3)."""
    a = np.asarray(a, dtype=np.float64)
    return np.stack([a[..., 0], -a[..., 2], a[..., 1]], axis=-1)


def p_to_ar(p) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Align4:
    """odom = Rz(yaw) @ P + t"""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0

    def rot(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def p_to_odom(self, p) -> np.ndarray:
        return np.asarray(p, dtype=np.float64) @ self.rot().T + np.array([self.x, self.y, self.z])

    def odom_to_p(self, o) -> np.ndarray:
        return (np.asarray(o, dtype=np.float64) - np.array([self.x, self.y, self.z])) @ self.rot()

    def ar_to_odom(self, a) -> np.ndarray:
        return self.p_to_odom(ar_to_p(a))

    def odom_to_ar(self, o) -> np.ndarray:
        return p_to_ar(self.odom_to_p(o))

    def m_odom_to_ar(self) -> list[float]:
        """Column-major 4x4: AR = M @ [odom; 1] (simd_float4x4 column order)."""
        # P = R^T (o - t); AR = C @ P with C = [[1,0,0],[0,0,1],[0,-1,0]]
        C = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])
        R = C @ self.rot().T
        t = -R @ np.array([self.x, self.y, self.z])
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = R, t
        return [round(float(v), 6) for v in M.T.reshape(-1)]

    def as_dict(self) -> dict:
        return {"x": round(self.x, 4), "y": round(self.y, 4), "z": round(self.z, 4), "yaw": round(self.yaw, 5)}


@dataclass
class TagSighting:
    t: float  # hub monotonic receive time
    center_p: np.ndarray  # (3,) in P
    yaw_p: float  # tag HEAD direction in P (rad)
    dog: dict  # dog pose in odom at receipt {x, y, z, yaw}
    still: bool
    size_m: float
    depth_err_m: float | None


def tag_from_corners(corners_ar) -> tuple[np.ndarray, float, float]:
    """Corners (TL, TR, BR, BL as printed, in AR) -> (centre in P, HEAD yaw in P, tilt of the normal from vertical, deg)."""
    c = ar_to_p(np.asarray(corners_ar, dtype=np.float64).reshape(4, 3))
    centre = c.mean(axis=0)
    head = (c[0] + c[1]) / 2 - (c[3] + c[2]) / 2  # bottom-edge middle -> top-edge middle
    right = (c[1] + c[2]) / 2 - (c[0] + c[3]) / 2
    n = np.cross(right, head)  # printed face up: right x head = +z
    nn = np.linalg.norm(n)
    tilt = 180.0 if nn < 1e-9 else math.degrees(math.acos(max(-1.0, min(1.0, n[2] / nn))))
    return centre, math.atan2(head[1], head[0]), tilt


def tag_in_odom(dog: dict) -> tuple[np.ndarray, float]:
    """Where the mounted tag centre sits in odom, and its HEAD yaw, from the dog pose (roll/pitch ignored)."""
    c, s = math.cos(dog["yaw"]), math.sin(dog["yaw"])
    return np.array([dog["x"] + c * TAG_DX, dog["y"] + s * TAG_DX, dog["z"] + TAG_DZ]), dog["yaw"]


def solve_tag(sightings: list[TagSighting]) -> tuple[Align4, float, float]:
    """Each sighting gives yaw_i = dog_yaw - tag_yaw_P. With the tag seen at one dog position, yaw is the
    circular mean of those (a 12 cm tag: ~1 deg). Once the dog has stood at spots >= 1 m apart, yaw comes from
    the tag centres as a 2D point set (Kabsch), far better conditioned. t = mean of tag_odom - R(yaw) c_P.
    Returns (alignment, position RMS m, yaw spread deg)."""
    yaws = np.array([wrap(s.dog["yaw"] - s.yaw_p) for s in sightings])
    yaw = math.atan2(np.sin(yaws).mean(), np.cos(yaws).mean())
    P = np.array([s.center_p for s in sightings])
    O = np.array([tag_in_odom(s.dog)[0] for s in sightings])
    if np.linalg.norm(O[:, :2].max(0) - O[:, :2].min(0)) >= 1.0:
        A, B = P[:, :2] - P[:, :2].mean(0), O[:, :2] - O[:, :2].mean(0)
        H = A.T @ B
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    a = Align4(yaw=yaw)
    t = (O - P @ a.rot().T).mean(axis=0)
    a.x, a.y, a.z = (float(v) for v in t)
    res = np.linalg.norm(a.p_to_odom(P) - O, axis=1)
    yaw_res = math.degrees(float(np.sqrt(np.mean([wrap(y - yaw) ** 2 for y in yaws]))))
    return a, float(np.sqrt(np.mean(np.square(res)))), yaw_res


# ICP ------------------------------------------------------------------------------------------------------

def voxel_down(pts: np.ndarray, res: float) -> np.ndarray:
    if len(pts) == 0:
        return pts
    k = np.floor(pts / res).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return pts[np.sort(idx)]


def ground_level(z: np.ndarray) -> float | None:
    """Most populated 5 cm z-bin in the lower half of the cloud = the ground."""
    if len(z) < 50:
        return None
    lo, hi = np.percentile(z, 1), np.percentile(z, 50)
    if hi - lo < 0.05:
        return float(np.median(z))
    h, e = np.histogram(z[(z >= lo) & (z <= hi)], bins=max(1, int((hi - lo) / 0.05)))
    i = int(np.argmax(h))
    return float((e[i] + e[i + 1]) / 2)


def band_xy(pts: np.ndarray, ground: float, lo=0.15, hi=1.6, res=0.10) -> np.ndarray:
    """Points in the obstacle band above the ground, as 2D points on a res grid."""
    z = pts[:, 2] - ground
    b = pts[(z > lo) & (z < hi), :2]
    return voxel_down(b, res)


def _nn(a: np.ndarray, b: np.ndarray, chunk=2048) -> tuple[np.ndarray, np.ndarray]:
    """Nearest neighbour of each a in b (2D, brute force in chunks). Returns (dist, index)."""
    d_out = np.empty(len(a))
    i_out = np.empty(len(a), dtype=np.int64)
    for s in range(0, len(a), chunk):
        d2 = ((a[s:s + chunk, None, :] - b[None, :, :]) ** 2).sum(-1)
        i = d2.argmin(1)
        i_out[s:s + chunk] = i
        d_out[s:s + chunk] = np.sqrt(d2[np.arange(len(i)), i])
    return d_out, i_out


def icp2d(src: np.ndarray, dst: np.ndarray, yaw: float, t: np.ndarray, iters=40, trim=(0.5, 0.12)):
    """Trimmed point-to-point ICP, dst ~ R(yaw) src + t. Returns (yaw, t, rms of inliers, inlier fraction of the
    src points over the dog map, coverage = share of dst points within 8 cm of moved src)."""
    t = np.asarray(t, dtype=np.float64).copy()
    for k in range(iters):
        thr = trim[0] + (trim[1] - trim[0]) * min(1.0, k / (iters * 0.6))
        c, s = math.cos(yaw), math.sin(yaw)
        moved = src @ np.array([[c, s], [-s, c]]) + t
        d, i = _nn(moved, dst)
        m = d < thr
        if m.sum() < 10:
            break
        A, B = src[m], dst[i[m]]
        ca, cb = A.mean(0), B.mean(0)
        H = (A - ca).T @ (B - cb)
        yaw = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        c, s = math.cos(yaw), math.sin(yaw)
        t = cb - np.array([[c, -s], [s, c]]) @ ca
    c, s = math.cos(yaw), math.sin(yaw)
    moved = src @ np.array([[c, s], [-s, c]]) + t
    d, _ = _nn(moved, dst)
    # inlier fraction over the src points that fall inside dst's footprint (the dog map is a small window)
    lo, hi = dst.min(0) - 0.2, dst.max(0) + 0.2
    inside = np.all((moved >= lo) & (moved <= hi), axis=1)
    m = d < trim[1]
    frac = float(m[inside].mean()) if inside.sum() else 0.0
    rms = float(np.sqrt(np.mean(d[m] ** 2))) if m.any() else float("inf")
    dd, _ = _nn(dst, moved)
    cover = float((dd < 0.08).mean())  # share of the dog map the phone scan explains
    return wrap(yaw), t, rms, frac, cover


def _grid(pts: np.ndarray, lo: np.ndarray, res: float, shape) -> np.ndarray:
    g = np.zeros(shape, dtype=np.float32)
    ij = np.floor((pts - lo) / res).astype(np.int64)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < shape[0]) & (ij[:, 1] < shape[1])
    g[ij[ok, 0], ij[ok, 1]] = 1.0
    return g


def global_search(src: np.ndarray, dst: np.ndarray, res=0.10, yaw_step_deg=4.0):
    """Coarse yaw sweep, FFT cross-correlation for translation. Both clouds are centred first so one fixed grid
    covers every yaw. Returns [(score, yaw, t)] best first, one per distinct pose (dst ~ R(yaw) src + t)."""
    ms, md = src.mean(0), dst.mean(0)
    sc, dc = src - ms, dst - md
    rad = max(np.linalg.norm(sc, axis=1).max(), np.abs(dc).max()) + 1.0
    n = int(2 ** math.ceil(math.log2(max(16.0, 4 * rad / res))))
    lo = np.array([-n * res / 2, -n * res / 2])
    gd = _grid(dc, lo, res, (n, n))
    blur = np.array([0.25, 0.5, 1.0, 0.5, 0.25], dtype=np.float32)
    gd = np.apply_along_axis(lambda v: np.convolve(v, blur, "same"), 0, gd)  # 1-2 cell misses still count
    gd = np.apply_along_axis(lambda v: np.convolve(v, blur, "same"), 1, gd)
    Fd = np.conj(np.fft.rfft2(gd))
    cands = []
    for yd in np.arange(0.0, 360.0, yaw_step_deg):
        yaw = math.radians(yd)
        c, s = math.cos(yaw), math.sin(yaw)
        r = sc @ np.array([[c, s], [-s, c]])  # R(yaw) (src - ms)
        corr = np.fft.irfft2(np.fft.rfft2(_grid(r, lo, res, (n, n))) * Fd, s=(n, n))
        # corr[k] = sum_x gs[x + k] gd[x]: the rotated src sits k cells past dst -> t' = -k * res
        k = np.unravel_index(int(np.argmax(corr)), corr.shape)
        kk = np.array([k[0] if k[0] < n // 2 else k[0] - n, k[1] if k[1] < n // 2 else k[1] - n])
        R = np.array([[c, -s], [s, c]])
        cands.append((float(corr[k]) / max(1.0, len(dst)), yaw, md - kk * res - R @ ms))
    cands.sort(key=lambda c: -c[0])
    out = []
    for c in cands:
        if all(abs(wrap(c[1] - o[1])) > math.radians(15) or np.linalg.norm(c[2] - o[2]) > 0.5 for o in out):
            out.append(c)
        if len(out) >= 4:
            break
    return out


def solve_icp(phone_p: np.ndarray, dog_odom: np.ndarray, dog_ground: float, prior: Align4 | None = None) -> dict:
    """Align the phone scan (P) to the dog map (odom). Returns {ok, align, rms_m, inlier_frac, ambiguity, reason}."""
    pg = ground_level(phone_p[:, 2]) if len(phone_p) else None
    if pg is None or len(dog_odom) < 50:
        return {"ok": False, "reason": "not enough points (phone %d, dog %d)" % (len(phone_p), len(dog_odom))}
    src = band_xy(phone_p, pg)
    dst = band_xy(dog_odom, dog_ground)
    if len(src) < 30 or len(dst) < 30:
        return {"ok": False, "reason": "too little structure above the ground (phone %d, dog %d cells): "
                                       "open ground has nothing to match, use the tag" % (len(src), len(dst))}
    if len(src) > 6000:
        src = src[np.linspace(0, len(src) - 1, 6000).astype(np.int64)]
    tz = dog_ground - pg
    if prior is not None:
        yaw, t, rms, frac, cover = icp2d(src, dst, prior.yaw, np.array([prior.x, prior.y]))
        amb = None
    else:
        best = []
        for _, y0, t0 in global_search(src, dst):
            yaw, t, rms, frac, cover = icp2d(src, dst, y0, t0)
            best.append((cover * frac, yaw, t, rms, frac, cover))
        best.sort(key=lambda b: -b[0])
        top, yaw, t, rms, frac, cover = best[0]
        # ambiguity: runner-up score (a different pose) / best; ~1 = two places fit equally (e.g. fence corners)
        amb = 0.0
        for b in best[1:]:
            if abs(wrap(b[1] - yaw)) > math.radians(10) or np.linalg.norm(b[2] - t) > 0.4:
                amb = round(b[0] / max(1e-6, top), 3)
                break
    a = Align4(x=float(t[0]), y=float(t[1]), z=float(tz), yaw=float(yaw))
    ok = frac >= 0.5 and cover >= 0.6 and rms <= 0.10 and (amb is None or amb < 0.85)
    reason = None if ok else ("ambiguous: another pose fits as well (symmetric place); use the tag"
                              if amb is not None and amb >= 0.85
                              else f"poor fit (inliers {frac:.0%}, map covered {cover:.0%}, rms {rms:.2f} m)")
    return {"ok": ok, "align": a, "rms_m": round(rms, 4), "inlier_frac": round(frac, 3), "cover": round(cover, 3), "ambiguity": amb,
            "reason": reason, "src_n": len(src), "dst_n": len(dst)}


# state ----------------------------------------------------------------------------------------------------

@dataclass
class PhoneScan:
    """Everything the hub keeps about the phone. Fed by server.Hub.handle; clock = time.monotonic."""
    clock: callable = time.monotonic
    align: Align4 | None = None
    method: str | None = None
    residual_m: float | None = None
    yaw_res_deg: float | None = None
    n_used: int = 0
    icp: dict | None = None
    reason: str | None = None
    pose_ar: np.ndarray | None = None  # latest phone position in AR
    pose_t: float = 0.0
    tracking: str | None = None
    tags: list = field(default_factory=list)  # recent TagSighting
    post: list = field(default_factory=list)  # (t, residual m) of sightings after the solve
    spots: list = field(default_factory=list)  # dog xy of the spots the tag solve used
    scan_keys: set = field(default_factory=set)
    scan_pts: list = field(default_factory=list)  # list of (n, 3) float32 arrays in P
    scan_n: int = 0
    last_any: float = -1e9
    version: int = 0  # bumps on every alignment change
    last_new: np.ndarray | None = None  # P points added by the last phone_scan message
    prior_points: int = 0  # set by the hub: points in the last prior frame sent to the planner

    # inputs
    def on_pose(self, m: dict) -> None:
        p = m.get("p")
        if not (isinstance(p, (list, tuple)) and len(p) == 3):
            return
        try:
            self.pose_ar = np.array([float(v) for v in p])
        except (TypeError, ValueError):
            return
        if not np.all(np.isfinite(self.pose_ar)):
            self.pose_ar = None
            return
        self.pose_t = self.last_any = self.clock()
        self.tracking = m.get("tracking")

    def on_tag(self, m: dict, dog: dict | None, still: bool) -> str | None:
        """Store a sighting. Returns 'auto' when it should trigger an automatic alignment."""
        now = self.clock()
        self.last_any = now
        try:
            corners = np.asarray(m.get("corners"), dtype=np.float64).reshape(4, 3)
        except (TypeError, ValueError):
            return None
        if not np.all(np.isfinite(corners)) or dog is None or int(m.get("id", -1)) != 0:
            return None
        centre, yaw_p, tilt = tag_from_corners(corners)
        if tilt > MAX_TILT_DEG:
            self.reason = f"tag tilted {tilt:.0f} deg: tape it flat on the back"
            return None
        de = m.get("depth_err_m")
        s = TagSighting(now, centre, yaw_p, dict(dog), still, float(m.get("size_m") or 0.12),
                        float(de) if isinstance(de, (int, float)) else None)
        self.tags = [t for t in self.tags if now - t.t < KEEP_S][-400:] + [s]
        if self.align is not None:
            r = float(np.linalg.norm(self.align.p_to_odom(centre)[:2] - tag_in_odom(dog)[0][:2]))
            self.post = [(t, v) for t, v in self.post if now - t < 30.0][-40:] + [(now, r)]
            if self.method == "tag" and still and self._new_spot(now):
                return "refine"
            return None
        recent = [t for t in self.tags if now - t.t < AUTO_WINDOW_S and t.still]
        return "auto" if len(recent) >= AUTO_N else None

    def _new_spot(self, now) -> bool:
        """>= 3 still sightings in the last 2 s with the dog >= 0.75 m from every spot used so far."""
        cur = [t for t in self.tags if now - t.t < AUTO_WINDOW_S and t.still]
        if len(cur) < 3:
            return False
        p = np.array([cur[-1].dog["x"], cur[-1].dog["y"]])
        return all(np.hypot(*(p - q)) >= 0.75 for q in self.spots)

    def on_scan(self, m: dict) -> int:
        self.last_any = self.clock()
        if m.get("reset"):
            self.scan_keys.clear()
            self.scan_pts.clear()
            self.scan_n = 0
            return 0
        n = int(m.get("n") or 0)
        if n <= 0 or m.get("enc") != "f32-b64" or n > 5000:
            return 0
        try:
            a = np.frombuffer(base64.b64decode(m.get("data") or ""), dtype="<f4")
        except (ValueError, TypeError):
            return 0
        if a.size != n * 3:
            return 0
        p = ar_to_p(a.reshape(n, 3)).astype(np.float32)
        p = p[np.all(np.isfinite(p), axis=1)]
        keys = np.floor(p / SCAN_VOXEL).astype(np.int64)
        new = []
        for i, k in enumerate(map(tuple, keys)):
            if k not in self.scan_keys:
                self.scan_keys.add(k)
                new.append(i)
        if new and self.scan_n < SCAN_MAX:
            self.scan_pts.append(p[new])
            self.scan_n += len(new)
            self.last_new = p[new]
        else:
            self.last_new = None
        return len(new)

    def scan_cloud(self) -> np.ndarray:
        return np.concatenate(self.scan_pts) if self.scan_pts else np.zeros((0, 3), dtype=np.float32)

    # solving
    def solve_from_tags(self, require_still: bool) -> bool:
        """Still sightings from the last KEEP_S (every spot the dog stood at) when there are >= 3 in the last
        2 s; manual align with a moving dog falls back to the last 2 s of any sightings."""
        now = self.clock()
        recent = [t for t in self.tags if now - t.t < AUTO_WINDOW_S and (t.still or not require_still)]
        if len(recent) < 3:
            self.reason = "need the tag in view for 1-2 s (%d sightings)" % len(recent)
            self.version += 1
            return False
        use = [t for t in self.tags if t.still] if all(t.still for t in recent) else recent
        a, res, yres = solve_tag(use)
        if res > 0.10 and len(use) > len(recent):  # old spots disagree (AR jump / odom drift): start over from now
            use = recent
            a, res, yres = solve_tag(use)
            self.tags = list(recent)
        spots = []
        for t in use:
            q = np.array([t.dog["x"], t.dog["y"]])
            if all(np.hypot(*(q - o)) >= 0.75 for o in spots):
                spots.append(q)
        self.set_align(a, "tag", res, yres, len(use), None)
        self.spots = spots
        if not all(t.still for t in use):
            self.reason = "dog was moving during alignment: re-align with it standing still"
        return True

    def set_align(self, a: Align4, method: str, res: float, yres: float | None, n: int, icp: dict | None):
        self.align, self.method, self.residual_m, self.yaw_res_deg, self.n_used, self.icp = a, method, res, yres, n, icp
        self.reason, self.post = None, []
        self.version += 1
        log.info("phone aligned by %s: yaw %.1f deg, t (%.2f, %.2f, %.2f), residual %.3f m, n %d",
                 method, math.degrees(a.yaw), a.x, a.y, a.z, res, n)

    def reset(self) -> None:
        self.align, self.method, self.residual_m, self.yaw_res_deg, self.icp = None, None, None, None, None
        self.n_used, self.post, self.reason, self.spots = 0, [], None, []
        self.tags.clear()
        self.version += 1

    # outputs
    def live_residual(self) -> float | None:
        now = self.clock()
        v = [r for t, r in self.post if now - t < 30.0]
        return round(float(np.median(v)), 4) if v else None

    def align_msg(self) -> dict:
        a = self.align
        return {"t": "phone_align", "ok": a is not None, "method": self.method,
                "T": a.as_dict() if a else None, "M": a.m_odom_to_ar() if a else None,
                "residual_m": None if self.residual_m is None else round(self.residual_m, 4),
                "yaw_res_deg": None if self.yaw_res_deg is None else round(self.yaw_res_deg, 2),
                "n": self.n_used, "live_residual_m": self.live_residual(), "icp": self.icp,
                "reason": self.reason, "ts": time.time()}

    def summary(self) -> dict | None:
        now = self.clock()
        if now - self.last_any > PHONE_ACTIVE_S:
            return None
        return {"aligned": self.align is not None, "method": self.method,
                "residual_m": None if self.residual_m is None else round(self.residual_m, 4),
                "live_residual_m": self.live_residual(),
                "pose_age_s": None if self.pose_ar is None else round(now - self.pose_t, 2),
                "scan_points": self.scan_n, "prior_points": self.prior_points}

    def phone_odom(self) -> np.ndarray | None:
        """Phone position in odom, or None (no alignment / stale pose)."""
        if self.align is None or self.pose_ar is None or self.clock() - self.pose_t > POSE_STALE_S:
            return None
        return self.align.ar_to_odom(self.pose_ar)


def come_to_me_goal(phone_xy, dog_xy, stop_m: float) -> tuple[float, float] | None:
    """Goal = the phone position pulled stop_m back toward the dog. None when already that close."""
    d = np.asarray(phone_xy, dtype=np.float64) - np.asarray(dog_xy, dtype=np.float64)
    dist = float(np.linalg.norm(d))
    if dist <= stop_m + 0.2:
        return None
    g = np.asarray(dog_xy) + d * (dist - stop_m) / dist
    return float(g[0]), float(g[1])
