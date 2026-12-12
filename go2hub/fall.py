"""Fall detection from rt/lf/sportmodestate (PROTOCOL.md "Stop vs kill, and fall auto-kill").

A fall: true tilt (angle between body z and world up) over tilt_deg for tilt_s, or body_height under height_m while it was over 0.2 m in the
last 2 s and the hub did not just command lie-down / damp. Not checked for recover_grace_s after RecoveryStand /
StandUp (getting up rolls and pitches the body). Thresholds from env (GO2HUB_FALL_*). Pure logic, injected clock.

UNVERIFIED: Go2 sportmodestate.mode numbering (no dedicated "fallen" value in Unitree's docs), so mode is only
logged; whether body_height drops on a real fall (day 1 read 0.32 m while lying): the tilt rule is primary.

Tilt = acos(R[2,2]) from the imu_state quaternion, read as w,x,y,z (Unitree SDK2 IMUState_ order; UNVERIFIED on our
dog, no non-zero sample captured yet): R[2,2] = 1 - 2(x^2 + y^2). Euler roll/pitch are not used for the threshold:
near +-90 deg pitch they flip (2026-12-11 Heart trick read roll -172.6, pitch -78.3). Fallback when the quaternion is
missing or not unit length (the dog sends [0,0,0,0] while booting; sims send rpy only): R[2,2] = cos(roll)cos(pitch),
which is the same matrix entry and does not suffer from the roll flip either. On its back = tilt over back_deg.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field


def _f(name, default):
    return float(os.environ.get(name, default))


@dataclass
class FallConfig:
    tilt_deg: float = field(default_factory=lambda: _f("GO2HUB_FALL_TILT_DEG", 60.0))
    tilt_s: float = field(default_factory=lambda: _f("GO2HUB_FALL_TILT_S", 0.3))
    height_m: float = field(default_factory=lambda: _f("GO2HUB_FALL_HEIGHT_M", 0.12))
    stood_m: float = 0.20
    stood_window_s: float = 2.0
    recover_grace_s: float = field(default_factory=lambda: _f("GO2HUB_FALL_RECOVER_GRACE_S", 6.0))
    lie_grace_s: float = 4.0
    stance_warn_deg: float = 30.0
    back_deg: float = 120.0


def _quat(data) -> tuple[float, float, float, float] | None:
    """imu_state.quaternion as (w, x, y, z), or None if absent / not unit length."""
    try:
        q = tuple(float(v) for v in data["imu_state"]["quaternion"])
    except (KeyError, TypeError, ValueError):
        return None
    if len(q) != 4 or not all(math.isfinite(v) for v in q):
        return None
    n = math.sqrt(sum(v * v for v in q))
    if abs(n - 1.0) > 0.1:
        return None
    return tuple(v / n for v in q)


def tilt_from_quat(q) -> float:
    """Angle (rad) between body z and world up for a w,x,y,z quaternion."""
    _w, x, y, _z = q
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))


def tilt_from_rpy(roll: float, pitch: float) -> float:
    return math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch))))


def tilt(data) -> tuple[float, str] | None:
    """(tilt rad, source "quat" | "rpy") or None."""
    q = _quat(data)
    if q is not None:
        return tilt_from_quat(q), "quat"
    rp = _rpy(data)
    if rp is not None and all(math.isfinite(v) for v in rp):
        return tilt_from_rpy(*rp), "rpy"
    return None


def _rpy(data) -> tuple[float, float] | None:
    try:
        r = data["imu_state"]["rpy"]
        return float(r[0]), float(r[1])
    except (KeyError, TypeError, IndexError, ValueError):
        return None


class FallDetector:
    def __init__(self, cfg: FallConfig | None = None):
        self.cfg = cfg or FallConfig()
        self.tilt_since: float | None = None
        self.stood_t = -1e9
        self.grace_until = 0.0
        self.lie_until = 0.0

    def commanded(self, name: str, now: float) -> None:
        """Tell the detector what the hub just sent."""
        if name in ("RecoveryStand", "StandUp", "BalanceStand"):
            self.grace_until = now + self.cfg.recover_grace_s
            self.tilt_since = None
        elif name in ("StandDown", "Damp"):
            self.lie_until = now + self.cfg.lie_grace_s

    def stance(self, data) -> dict:
        rp = _rpy(data) or (0.0, 0.0)
        rp = tuple(v if math.isfinite(v) else 0.0 for v in rp)
        t = tilt(data) if isinstance(data, dict) else None
        q = _quat(data) if isinstance(data, dict) else None
        tilt_deg = round(math.degrees(t[0]), 1) if t else None
        return {"tilt_deg": tilt_deg, "tilt_src": t[1] if t else None,
                "on_back": tilt_deg is not None and tilt_deg > self.cfg.back_deg,
                "quat": [round(v, 4) for v in q] if q else None,
                "roll_deg": round(math.degrees(rp[0]), 1), "pitch_deg": round(math.degrees(rp[1]), 1),
                "body_height": data.get("body_height") if isinstance(data, dict) else None,
                "mode": data.get("mode") if isinstance(data, dict) else None}

    def stance_report(self, data) -> dict:
        s = self.stance(data)
        t = s["tilt_deg"]
        s["warning"] = (f"not upright at link-up: tilt {t} deg (roll {s['roll_deg']}, pitch {s['pitch_deg']})"
                        if t is not None and t > self.cfg.stance_warn_deg else None)
        return s

    def update(self, data, now: float) -> dict | None:
        """Feed one sportmodestate. Returns the fall record when a fall is detected (once per tilt episode)."""
        if not isinstance(data, dict):
            return None
        c = self.cfg
        t = tilt(data)
        bh = data.get("body_height")
        bh = float(bh) if isinstance(bh, (int, float)) else None
        if bh is not None and bh > c.stood_m:
            self.stood_t = now
        if now < self.grace_until:
            return None
        if t is not None and t[0] > math.radians(c.tilt_deg):
            if self.tilt_since is None:
                self.tilt_since = now
            elif now - self.tilt_since >= c.tilt_s:
                self.tilt_since = None
                self.grace_until = now + c.recover_grace_s  # one trigger per episode
                return {"reason": "tilt", **self.stance(data)}
        else:
            self.tilt_since = None
        if (bh is not None and bh < c.height_m and now - self.stood_t < c.stood_window_s
                and now >= self.lie_until):
            self.stood_t = -1e9
            self.grace_until = now + c.recover_grace_s
            return {"reason": "height", **self.stance(data)}
        return None
