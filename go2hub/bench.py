"""Heelbench hooks (loopback only): a clean slate for one benchmark run without restarting the hub.

POST /bench/reset {"cold": true, "watch": "off"} -> new empty site map (cold: without the phone scan prior), new empty
     session memory (frames + places), empty session camera view points, DimOS restarted (fresh lidar map / costmap),
     agent process restarted (no inbox / task state). watch "off": Watch keeps running but its dispatches are refused
     until /bench/end. Refused (409) while an agent task runs.
POST /bench/end -> back to normal (Watch dispatches allowed). The bench frames stay in the session store until the next
     map change; the runner copies them first.
GET  /bench -> {"bench": {...} | null}
"""
from __future__ import annotations

import asyncio
import logging
import time

from aiohttp import web

log = logging.getLogger("go2hub.bench")


def _loopback(req) -> bool:
    return (req.remote or "") in ("127.0.0.1", "::1")


async def _restart(proc, on_mode: str | None = None) -> None:
    if proc is None:
        return
    mode = on_mode or getattr(proc, "mode", "on")
    if mode == "off":
        return
    await proc.set_mode("off")
    await asyncio.sleep(1.0)
    await proc.set_mode(mode)


def routes(hub, app) -> None:
    hub.bench = None

    async def h_reset(req):
        if not _loopback(req):
            return web.json_response({"ok": False, "reason": "loopback only"}, status=403)
        try:
            body = await req.json()
        except Exception:
            body = {}
        if getattr(hub.agent, "armed", False):
            return web.json_response({"ok": False, "reason": "an agent task is running"}, status=409)
        cold = body.get("cold", True) is not False
        from .sitemap import SiteMap
        with hub.map_lock:
            hub.map = SiteMap(None)
        hub._base_phone_version = -1
        if not cold:
            hub._phone_to_base(only_new=False)
        hub.memory.on_map_new()
        try:
            hub.camviews.path().unlink(missing_ok=True)
        except OSError:
            log.warning("camviews session file not removed", exc_info=True)
        hub._planner_fresh = True
        hub._map_status_push(force=True)
        hub.bench = {"since": time.time(), "cold": cold, "watch": body.get("watch", "off"), "run": body.get("run")}
        await _restart(getattr(hub, "dimos_proc", None))
        await _restart(getattr(hub.agent, "proc", None), "on")
        log.info("bench reset: %s", hub.bench)
        return web.json_response({"ok": True, "bench": hub.bench})

    async def h_end(req):
        if not _loopback(req):
            return web.json_response({"ok": False, "reason": "loopback only"}, status=403)
        log.info("bench end: %s", hub.bench)
        hub.bench = None
        return web.json_response({"ok": True})

    async def h_get(req):
        return web.json_response({"bench": hub.bench, "agent_connected": bool(getattr(hub.agent, "cid", None)),
                                  "planner_connected": bool(getattr(hub, "planner", None))})

    app.router.add_post("/bench/reset", h_reset)
    app.router.add_post("/bench/end", h_end)
    app.router.add_get("/bench", h_get)
