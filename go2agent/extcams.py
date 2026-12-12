"""External fixed cameras in the agent's odom frame (PROTOCOL.md "External cameras", contract v1.2 `meta`).

GET /cameras entries may carry `meta` (all optional; uncalibrated cameras have none of the placement keys):
  pose_M {x, y, z, yaw, pitch} (metres / radians, map frame M; yaw 0 = +x, CCW; pitch < 0 = looking down),
  footprint_M [[x, y], ...] (ground polygon the camera sees, M), hfov_deg, zones [{id, name, polygon_M}], rules_active.
Everything here converts M -> odom with state.map.T_M_odom (M = Rz(yaw) * odom + t) and tolerates missing pieces.
Pure functions: no I/O.
"""
from __future__ import annotations

import math

COMPASS = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]  # map directions: N = +y (up on map_image), E = +x


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def to_odom(p, T) -> dict | None:
    """[x, y] / {x, y[, frame]} in M (or frame "odom") -> {x, y} odom; None when not placeable."""
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        p = {"x": p[0], "y": p[1]}
    if not isinstance(p, dict) or not _num(p.get("x")) or not _num(p.get("y")):
        return None
    if str(p.get("frame", "M")).lower() == "odom":
        return {"x": round(float(p["x"]), 2), "y": round(float(p["y"]), 2)}
    if not isinstance(T, dict):
        return None
    c, s = math.cos(T.get("yaw", 0.0)), math.sin(T.get("yaw", 0.0))
    dx, dy = float(p["x"]) - T.get("x", 0.0), float(p["y"]) - T.get("y", 0.0)
    return {"x": round(c * dx + s * dy, 2), "y": round(-s * dx + c * dy, 2)}


def poly_odom(poly, T) -> list | None:
    if not isinstance(poly, list):
        return None
    pts = [to_odom(p, T) for p in poly]
    pts = [p for p in pts if p]
    return pts if len(pts) >= 3 else None


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def placed(cam: dict, T) -> dict:
    """One camera -> {id, name, kind, live, fps, w, h, calibrated, rules_active, last_event?, and when placeable:
    pos {x, y} odom, height_m, heading_deg (odom, 0 = +x, CCW), facing (compass), pitch_deg, hfov_deg, footprint
    [{x, y}] odom, sees {x: [lo, hi], y: [lo, hi]}, zones [{id, name, polygon}]}. Missing meta -> keys absent."""
    meta = cam.get("meta") if isinstance(cam.get("meta"), dict) else {}
    out = {k: cam.get(k) for k in ("id", "name", "kind", "live", "fps", "w", "h")}
    out["calibrated"] = bool(cam.get("calibrated"))
    ra = meta.get("rules_active", cam.get("rules_active"))
    if _num(ra):
        out["rules_active"] = int(ra)
    pose = meta.get("pose_M")
    if isinstance(pose, dict):
        p = to_odom(pose, T)
        if p:
            out["pos"] = p
            if _num(pose.get("z")):
                out["height_m"] = round(float(pose["z"]), 2)
            if _num(pose.get("yaw")):
                hd = math.degrees(float(pose["yaw"]) - float((T or {}).get("yaw", 0.0))) % 360
                out["heading_deg"] = round(hd)
                out["facing"] = compass(hd)
            if _num(pose.get("pitch")):
                out["pitch_deg"] = round(math.degrees(float(pose["pitch"])))
        elif T is None:
            out["placement"] = "map not aligned now (no T_M_odom)"
    if _num(meta.get("hfov_deg")):
        out["hfov_deg"] = round(float(meta["hfov_deg"]))
    fp = poly_odom(meta.get("footprint_M"), T)
    if fp is None and isinstance(cam.get("footprint"), list):  # pre-v1.2 shape [{x, y, frame}]
        fp = poly_odom(cam["footprint"], T)
    if fp:
        out["footprint"] = fp
        xs, ys = [p["x"] for p in fp], [p["y"] for p in fp]
        out["sees"] = {"x": [min(xs), max(xs)], "y": [min(ys), max(ys)]}
    zones = []
    for z in meta.get("zones") or []:
        if not isinstance(z, dict):
            continue
        zo = {"id": z.get("id"), "name": z.get("name") or z.get("id")}
        if z.get("kind") in ("include", "exclude"):  # Watch: include = watched area, exclude = ignored
            zo["kind"] = z["kind"]
        pg = poly_odom(z.get("polygon_M"), T)
        if pg:
            zo["polygon"] = pg
        zones.append(zo)
    if zones:
        out["zones"] = zones
    le = cam.get("last_event")
    if isinstance(le, dict):
        out["last_event"] = {k: le.get(k) for k in ("id", "ts", "label", "description") if le.get(k) is not None}
        g = to_odom(le.get("ground"), T)
        if g:
            out["last_event"]["ground"] = g
    return out


def line(c: dict, now: float) -> str:
    """Compact one-line summary of a placed() camera for the task message."""
    bits = [("live" + (f" {c['fps']:g} fps" if _num(c.get("fps")) else "")) if c.get("live") else "NOT live",
            "calibrated" if c.get("calibrated") else "not calibrated"]
    if c.get("pos"):
        at = f"at ({c['pos']['x']:.1f}, {c['pos']['y']:.1f})"
        if c.get("height_m") is not None:
            at += f" {c['height_m']:.1f} m up"
        if c.get("facing"):
            at += f" facing {c['facing']} ({c['heading_deg']} deg)"
        bits.append(at)
    if c.get("sees"):
        s = c["sees"]
        bits.append(f"sees x {s['x'][0]:.1f}..{s['x'][1]:.1f}, y {s['y'][0]:.1f}..{s['y'][1]:.1f}")
    if c.get("zones"):
        bits.append("zones " + ", ".join(str(z["name"]) for z in c["zones"][:6]))
    if c.get("rules_active"):
        bits.append(f"{c['rules_active']} rule{'s' if c['rules_active'] != 1 else ''} active")
    le = c.get("last_event")
    if le and _num(le.get("ts")):
        m = max(0, round((now - float(le["ts"])) / 60))
        bits.append(f"last event {le.get('label') or '?'} {m} min ago")
    return f"{c.get('name') or c.get('id')} ({c.get('id')}): " + ", ".join(bits)
