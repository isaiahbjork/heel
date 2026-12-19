"""go2sim viewer server: http://localhost:8810  (the page, the assets, and /yard?seed=N from yardgen).

    .venv-cam/bin/python -m go2sim.serve
"""
from __future__ import annotations

from pathlib import Path

from aiohttp import web

from .yardgen import yard

HERE = Path(__file__).resolve().parent
PORT = 8810


async def h_yard(req):
    try:
        seed = int(req.query.get("seed", "0"))
    except ValueError:
        seed = 0
    return web.json_response(yard(seed))


async def h_index(req):
    return web.FileResponse(HERE / "web" / "index.html")


def app() -> web.Application:
    a = web.Application()
    a.router.add_get("/", h_index)
    a.router.add_get("/yard", h_yard)
    a.router.add_static("/web/", HERE / "web")
    a.router.add_static("/assets/", HERE / "assets")
    return a


if __name__ == "__main__":
    web.run_app(app(), host="127.0.0.1", port=PORT)
