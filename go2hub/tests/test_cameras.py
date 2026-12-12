"""External cameras contract v1: register (loopback), list, MJPEG fan-out with max_w/fps, snapshot, state.cameras,
camera_event relay + event jpg proxy, live:false when the source stops."""
import asyncio
import json
import time

import aiohttp
import cv2
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer

from go2hub import cameras as camsmod
from go2hub.server import Hub


def jpeg(w, h, v):
    return cv2.imencode(".jpg", np.full((h, w, 3), v, np.uint8))[1].tobytes()


class FakeSource:
    """A camera process: /video.mjpeg (boundary 'frame', not the hub's), /hub/events WS, /snapshots/<id>.jpg."""

    def __init__(self, fps=10):
        self.fps, self.on, self.n, self.ws = fps, True, 0, set()

    def app(self):
        a = web.Application()
        a.add_routes([web.get("/video.mjpeg", self.mjpeg), web.get("/hub/events", self.events),
                      web.get("/snapshots/{id}.jpg", self.snap)])
        return a

    async def mjpeg(self, req):
        r = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await r.prepare(req)
        try:
            while True:
                await asyncio.sleep(1 / self.fps)
                if not self.on:
                    continue
                self.n += 1
                j = jpeg(960, 540, self.n % 250)
                await r.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(j)).encode()
                              + b"\r\n\r\n" + j + b"\r\n")
        except (ConnectionError, asyncio.CancelledError):
            pass
        return r

    async def events(self, req):
        ws = web.WebSocketResponse()
        await ws.prepare(req)
        self.ws.add(ws)
        async for _ in ws:
            pass
        return ws

    async def snap(self, req):
        return web.Response(body=jpeg(32, 18, 7), content_type="image/jpeg")


async def read_frames(sess, url, n):
    out, buf = [], b""
    async with sess.get(url) as r:
        assert r.headers["Content-Type"].startswith("multipart/x-mixed-replace; boundary=go2frame")
        async for chunk in r.content.iter_any():
            buf += chunk
            while (s := buf.find(b"\xff\xd8")) >= 0 and (e := buf.find(b"\xff\xd9", s)) >= 0:
                out.append((time.monotonic(), buf[s:e + 2]))
                buf = buf[e + 2:]
            if len(out) >= n:
                return out


def test_camera_contract_end_to_end(monkeypatch):
    monkeypatch.setattr(camsmod, "LIVE_S", 1.0)

    async def go():
        src = FakeSource()
        ssrv = TestServer(src.app())
        await ssrv.start_server()
        hub = Hub(mode="sim", brake=False)
        hsrv = TestServer(hub.app())
        await hsrv.start_server()
        sess = aiohttp.ClientSession()
        H = str(hsrv.make_url("")).rstrip("/")
        try:
            # bad registrations
            r = await sess.post(H + "/cameras/register", json={"id": "../x", "source_url": "http://a/b"})
            assert r.status == 400
            r = await sess.post(H + "/cameras/register", json={"id": "kiyo", "source_url": "file:///etc/passwd"})
            assert r.status == 400
            info = {"id": "watch-yard", "name": "Side yard", "kind": "usb", "source_url": str(ssrv.make_url("/video.mjpeg")),
                    "w": 960, "h": 540, "fps": 4, "calibrated": False, "events_url": str(ssrv.make_url("/hub/events"))}
            r = await (await sess.post(H + "/cameras/register", json=info)).json()
            assert r["ok"] and r["camera"]["id"] == "watch-yard"
            # re-register (Watch does every 30 s): same puller, no duplicate
            await sess.post(H + "/cameras/register", json={**info, "calibrated": True})
            assert len(hub.cameras.cams) == 1
            ws = await sess.ws_connect(H + "/ws")
            await ws.send_str(json.dumps({"t": "hello", "role": "viewer", "name": "t"}))
            # frames arrive, two clients, different widths and rates, one source pull
            fa, fb = await asyncio.gather(read_frames(sess, H + "/cameras/watch-yard/video.mjpeg?max_w=480&fps=3", 4),
                                          read_frames(sess, H + "/cameras/watch-yard/video.mjpeg", 6))
            wa = cv2.imdecode(np.frombuffer(fa[-1][1], np.uint8), cv2.IMREAD_COLOR).shape[1]
            wb = cv2.imdecode(np.frombuffer(fb[-1][1], np.uint8), cv2.IMREAD_COLOR).shape[1]
            assert wa == 480 and wb == 960
            gaps = [b[0] - a[0] for a, b in zip(fa, fa[1:])]
            assert min(gaps) > 0.25, gaps  # fps=3 cap
            lst = await (await sess.get(H + "/cameras")).json()
            c = lst["cameras"][0]
            assert c["live"] and c["calibrated"] and c["name"] == "Side yard" and 6 <= c["fps"] <= 12
            assert set(c) >= {"id", "name", "kind", "live", "fps", "w", "h", "calibrated"}
            assert "meta" not in c  # v1.2 meta is optional
            meta = {"pose_M": {"x": 1, "y": 2, "z": 2.4, "yaw": 0.5, "pitch": -0.4}, "footprint_M": [[1, 2], [5, 2], [5, 6]],
                    "hfov_deg": 78, "zones": [{"id": "gate", "name": "gate", "polygon_M": [[4, 4], [5, 4], [5, 5]]}],
                    "rules_active": 1}
            await sess.post(H + "/cameras/register", json={**info, "calibrated": True, "meta": meta})
            c = (await (await sess.get(H + "/cameras")).json())["cameras"][0]
            assert c["meta"] == meta and hub.state_msg()["cameras"][0]["meta"]["hfov_deg"] == 78
            await sess.post(H + "/cameras/register", json={**info, "calibrated": True, "meta": {"zones": ["x" * 20000]}})
            assert "meta" not in (await (await sess.get(H + "/cameras")).json())["cameras"][0]  # oversized: dropped
            snap = await sess.get(H + "/cameras/watch-yard/snapshot.jpg")
            assert snap.status == 200 and (await snap.read())[:2] == b"\xff\xd8"
            assert hub.state_msg()["cameras"][0]["id"] == "watch-yard"
            # event relay
            await asyncio.sleep(0.3)
            ev = {"t": "camera_event", "camera": "watch-yard", "id": "e1", "ts": 1.0, "label": "cat", "description": "cat",
                  "box": [0.5, 0.5, 0.05, 0.1], "ground": {"x": 1.0, "y": 2.0, "frame": "M"},
                  "snapshot": "/cameras/watch-yard/events/e1.jpg", "source_snapshot": "/snapshots/e1.jpg"}
            for s in list(src.ws):
                await s.send_str(json.dumps(ev))
            got = None
            end = time.monotonic() + 3
            while got is None and time.monotonic() < end:
                m = await ws.receive(timeout=3)
                if m.type == aiohttp.WSMsgType.TEXT and json.loads(m.data).get("t") == "camera_event":
                    got = json.loads(m.data)
            assert got and got["id"] == "e1" and got["box"] == [0.5, 0.5, 0.05, 0.1] and "source_snapshot" not in got
            ej = await sess.get(H + "/cameras/watch-yard/events/e1.jpg")
            assert ej.status == 200 and (await ej.read())[:2] == b"\xff\xd8"
            assert (await (await sess.get(H + "/cameras")).json())["cameras"][0]["last_event"]["id"] == "e1"
            # source stops sending: live false; the hub stays fine
            src.on = False
            await asyncio.sleep(1.5)
            assert (await (await sess.get(H + "/cameras")).json())["cameras"][0]["live"] is False
            assert (await sess.get(H + "/health")).status == 200
            r = await sess.delete(H + "/cameras/watch-yard")
            assert (await r.json())["ok"] and (await (await sess.get(H + "/cameras")).json())["cameras"] == []
            await ws.close()
        finally:
            await sess.close()
            await hub.cameras.close()
            await hsrv.close()
            await ssrv.close()
    asyncio.run(go())


def test_register_refused_from_non_loopback():
    class Req:
        remote = "10.0.0.50"
    assert camsmod._loopback(Req()) is False
    Req.remote = "::1"
    assert camsmod._loopback(Req()) is True


def test_watch_api_proxy_and_auth():
    """/watch/rules + /watch/events proxy to the Watch that registered (contract v1.1); 404 without one; with a
    pairing code the X-Pair-Code header must carry it."""
    async def go():
        rules = []

        async def r_list(req):
            return web.json_response({"rules": rules})

        async def r_add(req):
            b = await req.json()
            r = {"id": f"r-{len(rules) + 1}", "text": b["text"], "action": b.get("action", "notify"), "active": True}
            rules.append(r)
            return web.json_response({"rule": r})

        async def r_del(req):
            n = len(rules)
            rules[:] = [r for r in rules if r["id"] != req.match_info["id"]]
            return web.json_response({"ok": len(rules) != n}, status=200 if len(rules) != n else 404)

        async def evs(req):
            return web.json_response({"events": [{"id": "e1", "q": dict(req.query)}]})

        async def cam_add(req):
            b = await req.json()
            return web.json_response({"camera": {"id": "watch-" + b["name"].lower(), "name": b["name"]}})

        src = FakeSource()
        sapp = src.app()
        sapp.add_routes([web.get("/rules", r_list), web.post("/rules", r_add), web.delete("/rules/{id}", r_del),
                         web.get("/events", evs), web.post("/cameras/add", cam_add)])
        ssrv = TestServer(sapp)
        await ssrv.start_server()
        hub = Hub(mode="sim", brake=False)
        hsrv = TestServer(hub.app())
        await hsrv.start_server()
        sess = aiohttp.ClientSession()
        H = str(hsrv.make_url("")).rstrip("/")
        try:
            assert (await sess.get(H + "/watch/rules")).status == 404  # no Watch registered
            base = str(ssrv.make_url("")).rstrip("/")
            await sess.post(H + "/cameras/register", json={"id": "watch-side-yard", "name": "Side yard", "kind": "usb",
                                                           "source_url": base + "/video.mjpeg", "w": 1280, "h": 720,
                                                           "fps": 8, "calibrated": False, "watch_url": base,
                                                           "rules_active": 1})
            r = await (await sess.post(H + "/watch/rules", json={"text": "nobody in the yard today", "action": "dispatch"})).json()
            assert r["rule"]["id"] == "r-1" and r["rule"]["action"] == "dispatch"
            assert (await (await sess.get(H + "/watch/rules")).json())["rules"][0]["text"] == "nobody in the yard today"
            e = await (await sess.get(H + "/watch/events?since=5&limit=3")).json()
            assert e["events"][0]["q"] == {"since": "5", "limit": "3"}
            c = await (await sess.post(H + "/watch/cameras/add", json={"name": "Garage", "source": "avf:X"})).json()
            assert c["camera"]["id"] == "watch-garage"
            assert (await sess.delete(H + "/watch/rules/r-1")).status == 200
            assert (await sess.delete(H + "/watch/rules/r-1")).status == 404
            assert (await (await sess.get(H + "/cameras")).json())["cameras"][0]["rules_active"] == 1
            hub.safety.pair_code = "123456"
            assert (await sess.get(H + "/watch/rules")).status == 403
            assert (await sess.get(H + "/watch/rules", headers={"X-Pair-Code": "000000"})).status == 403
            assert (await sess.get(H + "/watch/rules", headers={"X-Pair-Code": "123456"})).status == 200
        finally:
            await sess.close()
            await hub.cameras.close()
            await hsrv.close()
            await ssrv.close()
    asyncio.run(go())
