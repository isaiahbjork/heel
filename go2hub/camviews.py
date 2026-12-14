"""Learned camera view points (go2escape 12-13): where an uncalibrated fixed camera looks, kept across hub restarts.

12-13 10:57: the hub had restarted (memory wiped), so the agent's `view_near_estimate` for the Back yard camera was
empty and Claude said "the dog's map doesn't show where it is", though at 10:10 it had 4 dog sightings at (-6.3, 11.3).
The agent works the estimate out from memory (the dog's pose when that camera saw the dog) and POSTs it here; the
hub keeps it in the map frame M (survives odom/map re-localization; with a new unsaved map M = this run's frame,
which equals the dog's odom while the dog is not rebooted: UNVERIFIED across dog reboots) and serves it back in odom.

Files: `maps/<map name>.camviews.json` for a saved/loaded map, else `<memory dir>/camviews-session.json`; saving a
new map copies the session file to the map's. Entry per camera id: {mx, my, n, spread_m, t (epoch learned), how}.

HTTP (loopback only for POST): GET /memory/camviews -> {"views": {cam: {x, y (odom, null when not localized), mx, my,
n, spread_m, t, age_s}}}; POST /memory/camviews {camera, x, y (odom), n, spread_m?} -> {"ok": true, "view": ...}.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import time
from pathlib import Path

from aiohttp import web

log = logging.getLogger("go2hub.camviews")


class CamViews:
    def __init__(self, hub, mem_dir: Path):
        self.hub = hub
        self.mem_dir = Path(mem_dir)

    def path(self, name: str | None = None) -> Path:
        from .sitemap import MAPS_DIR
        name = name if name is not None else getattr(self.hub.map, "name", None)
        return MAPS_DIR / f"{name}.camviews.json" if name else self.mem_dir / "camviews-session.json"

    def load(self) -> dict:
        p = self.path()
        try:
            d = json.loads(p.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save(self, d: dict) -> None:
        p = self.path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1))
        tmp.replace(p)

    def put(self, cam: str, x: float, y: float, n: int, spread_m=None, how: str | None = None) -> dict | None:
        """An odom view point -> stored in M (needs the hub's M <- odom; a fresh map has the identity)."""
        a = self.hub.map.m_from_odom
        if a is None or not cam:
            return None
        from .memory import _m_pose
        mx, my, _ = _m_pose(a, float(x), float(y), 0.0)
        d = self.load()
        e = {"mx": round(mx, 3), "my": round(my, 3), "n": int(n), "spread_m": spread_m, "t": round(time.time()),
             "how": how or "median dog pose when this camera saw the dog"}
        d[str(cam)[:64]] = e
        self._save(d)
        return e

    def views(self) -> dict:
        from .memory import _odom_pose
        a = self.hub.map.m_from_odom
        out, now = {}, time.time()
        for cam, e in self.load().items():
            try:
                x = y = None
                if a is not None:
                    x, y, _ = _odom_pose(a, float(e["mx"]), float(e["my"]), 0.0)
                    x, y = round(x, 2), round(y, 2)
                out[cam] = {**e, "x": x, "y": y, "age_s": round(now - float(e.get("t") or now))}
            except (KeyError, TypeError, ValueError):
                continue
        return out

    def on_map_saved(self, name: str) -> None:
        src = self.mem_dir / "camviews-session.json"
        if src.exists() and not self.path(name).exists():
            try:
                shutil.copy(src, self.path(name))
            except OSError:
                log.warning("camviews not copied to map %s", name, exc_info=True)

    def routes(self, app) -> None:
        async def h_get(req):
            return web.json_response({"views": self.views()})

        async def h_post(req):
            if req.remote not in ("127.0.0.1", "::1"):
                return web.json_response({"ok": False, "error": "loopback only"}, status=403)
            try:
                b = await req.json()
                x, y = float(b["x"]), float(b["y"])
                if not (math.isfinite(x) and math.isfinite(y)):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                return web.json_response({"ok": False, "error": "camera, x, y"}, status=400)
            e = self.put(str(b.get("camera") or ""), x, y, int(b.get("n") or 1), b.get("spread_m"), b.get("how"))
            return web.json_response({"ok": e is not None, "view": e}, status=200 if e else 409)
        app.router.add_get("/memory/camviews", h_get)
        app.router.add_post("/memory/camviews", h_post)
