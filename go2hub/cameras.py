"""External cameras (PROTOCOL.md "External cameras (contract v1)"): fixed cameras from outside the hub (first: Watch,
a separate process) show in the cockpit and the app next to the dog camera. Clients only ever talk to the hub.

- `POST /cameras/register` (loopback only) {id, name, kind, source_url, w, h, fps, calibrated, events_url?}: the
  hub pulls `source_url` (an MJPEG stream) ONCE and fans the frames out; re-registering updates the entry (Watch
  re-registers every 30 s, which also covers a hub restart). `DELETE /cameras/{id}` (loopback only).
- `GET /cameras` -> {"cameras": [info]}; state.cameras = the same list. info = {id, name, kind, live, fps, w, h,
  calibrated, last_event?}; live = a frame in the last 5 s; fps = measured incoming rate (registered rate until
  measured).
- `GET /cameras/{id}/video.mjpeg[?max_w=&fps=]`: multipart JPEG, boundary `go2frame` like /video.mjpeg. No cap by
  default (30 fps everywhere, full resolution): every frame at the source size; `max_w` / `fps` only
  when a client asks (a PiP). A slow client gets the newest frame, never a backlog. Downscaling runs in a worker
  thread, once per (frame, width) however many clients watch; a frame already <= max_w is never re-encoded.
- `GET /cameras/{id}/snapshot.jpg[?max_w=480]`: latest JPEG (scaled down when max_w is given). `GET /cameras/{id}/events/{event_id}.jpg`: the event snapshot,
  fetched from the camera process (`source_snapshot` path on the source's host) and cached.
- `events_url` (a WS): every message `{"t":"camera_event", ...}` is relayed to all hub WS clients and kept as the
  camera's `last_event` (without "t").

Nothing here blocks the event loop: one reader task per camera (aiohttp streaming), JPEG work in threads, and
clients wait on a Condition. A source that is down is retried with backoff; the hub stays healthy.
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import re
import time
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web

log = logging.getLogger("go2hub.cameras")

LIVE_S = 5.0
SOI, EOI = b"\xff\xd8", b"\xff\xd9"
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MAX_JPEG = 4 * 1024 * 1024


def _loopback(req) -> bool:
    try:
        return ipaddress.ip_address((req.remote or "").split("%")[0]).is_loopback
    except ValueError:
        return False


def jpeg_width(jpg: bytes) -> int | None:
    """Width from the JPEG SOF header (no decode)."""
    i, n = 2, len(jpg)
    while i + 9 < n:
        if jpg[i] != 0xFF:
            return None
        m = jpg[i + 1]
        if m in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(jpg[i + 7:i + 9], "big")
        i += 2 + int.from_bytes(jpg[i + 2:i + 4], "big")
    return None


def scale_jpeg(jpg: bytes, max_w: int) -> bytes:
    import cv2
    import numpy as np

    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[1] <= max_w:
        return jpg
    h = max(1, round(img.shape[0] * max_w / img.shape[1]))
    img = cv2.resize(img, (max_w, h), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()


META_MAX = 16000  # bytes of JSON: a camera's v1.2 `meta` (pose, footprint, zones) beyond this is dropped


class Camera:
    def __init__(self, info: dict):
        self.info_in = info
        self.id = info["id"]
        self.jpg: bytes | None = None
        self.seq = 0
        self.last_frame = 0.0
        self.cond = asyncio.Condition()
        self.last_event: dict | None = None
        self.event_src: dict[str, str] = {}  # event id -> snapshot path on the source host
        self.event_jpgs: dict[str, bytes] = {}
        self.fps_meas: float | None = None
        self._times: list[float] = []
        self.scaled: dict[int, tuple[int, bytes]] = {}  # max_w -> (seq, jpeg)
        self.tasks: list[asyncio.Task] = []
        self.error: str | None = None

    @property
    def live(self) -> bool:
        return time.time() - self.last_frame < LIVE_S

    def info(self) -> dict:
        i = self.info_in
        d = {"id": self.id, "name": i.get("name") or self.id, "kind": i.get("kind") or "other", "live": self.live,
             "fps": self.fps_meas if self.fps_meas is not None else i.get("fps"), "w": i.get("w"), "h": i.get("h"),
             "calibrated": bool(i.get("calibrated"))}
        if isinstance(i.get("meta"), dict):
            d["meta"] = i["meta"]
        if isinstance(i.get("rules_active"), int):
            d["rules_active"] = i["rules_active"]
        if self.last_event:
            d["last_event"] = self.last_event
        return d

    async def put(self, jpg: bytes):
        now = time.time()
        self._times = [t for t in self._times if now - t < 3.0] + [now]
        if len(self._times) >= 3:
            self.fps_meas = round((len(self._times) - 1) / (self._times[-1] - self._times[0]), 1)
        async with self.cond:
            self.jpg, self.seq, self.last_frame = jpg, self.seq + 1, now
            self.cond.notify_all()

    async def scaled_jpeg(self, max_w: int) -> bytes:
        seq, jpg = self.seq, self.jpg
        if max_w <= 0 or (jpeg_width(jpg) or 1 << 30) <= max_w:
            return jpg  # already small enough: the source JPEG as is
        hit = self.scaled.get(max_w)
        if hit and hit[0] == seq:
            r = hit[1]
            return await r if isinstance(r, asyncio.Future) else r
        fut = asyncio.get_running_loop().create_future()  # concurrent clients share one encode
        self.scaled[max_w] = (seq, fut)
        try:
            out = await asyncio.to_thread(scale_jpeg, jpg, max_w)
        except Exception as e:
            fut.set_exception(e)
            fut.exception()
            raise
        fut.set_result(out)
        if self.scaled.get(max_w, (None, None))[1] is fut:
            self.scaled[max_w] = (seq, out)
        if len(self.scaled) > 8:
            self.scaled.pop(next(iter(self.scaled)))
        return out


class Cameras:
    def __init__(self, hub):
        self.hub = hub
        self.cams: dict[str, Camera] = {}
        self._session: aiohttp.ClientSession | None = None

    def summary(self) -> list[dict]:
        return [c.info() for c in self.cams.values()]

    def _sess(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=5,
                                                                                 sock_read=15))
        return self._session

    async def close(self):
        for c in self.cams.values():
            for t in c.tasks:
                t.cancel()
        if self._session:
            await self._session.close()

    # registration --------------------------------------------------------------------------------------
    def register(self, body: dict) -> tuple[bool, str | dict]:
        cid = str(body.get("id") or "")
        if not ID_RE.match(cid):
            return False, "id: 1-64 of A-Z a-z 0-9 _ . -"
        src = str(body.get("source_url") or "")
        if urlsplit(src).scheme not in ("http", "https"):
            return False, "source_url must be an http(s) MJPEG URL"
        ev = body.get("events_url")
        if ev and urlsplit(str(ev)).scheme not in ("ws", "wss", "http", "https"):
            return False, "events_url must be ws(s)://"
        info = {k: body.get(k) for k in ("id", "name", "kind", "source_url", "w", "h", "fps", "calibrated",
                                         "events_url", "watch_url", "rules_active")}
        wu = info.get("watch_url")
        if wu and urlsplit(str(wu)).scheme not in ("http", "https"):
            return False, "watch_url must be http(s)://"
        info["name"] = str(info.get("name") or cid)[:64]
        meta = body.get("meta")  # contract v1.2: optional placement / zones / rules, passed through to GET /cameras
        if isinstance(meta, dict) and len(json.dumps(meta)) <= META_MAX:
            info["meta"] = meta
        old = self.cams.get(cid)
        if old and old.info_in.get("source_url") == src and old.info_in.get("events_url") == ev:
            old.info_in = info  # refresh (name, calibrated, ...); keep the running pullers
            return True, old.info()
        if old:
            for t in old.tasks:
                t.cancel()
        cam = Camera(info)
        if old:
            cam.last_event, cam.event_src, cam.event_jpgs = old.last_event, old.event_src, old.event_jpgs
        self.cams[cid] = cam
        cam.tasks.append(asyncio.create_task(self._pull(cam)))
        if ev:
            cam.tasks.append(asyncio.create_task(self._events(cam)))
        log.info("camera %s registered: %s (%s)", cid, info["name"], src)
        return True, cam.info()

    def register_push(self, info: dict) -> Camera:
        """A camera whose frames are pushed in (rider phone over the hub WS, go2hub/rider.py): no puller task."""
        cam = Camera(info)
        old = self.cams.get(cam.id)
        if old:
            for t in old.tasks:
                t.cancel()
        self.cams[cam.id] = cam
        log.info("camera %s registered (push): %s", cam.id, info.get("name"))
        return cam

    def unregister(self, cid: str) -> bool:
        cam = self.cams.pop(cid, None)
        if cam is None:
            return False
        for t in cam.tasks:
            t.cancel()
        log.info("camera %s removed", cid)
        return True

    # source readers ------------------------------------------------------------------------------------
    async def _pull(self, cam: Camera):
        """Read the source MJPEG once, split JPEGs by SOI/EOI markers (any multipart framing works)."""
        backoff = 1.0
        while True:
            try:
                async with self._sess().get(cam.info_in["source_url"]) as r:
                    if r.status != 200:
                        raise RuntimeError(f"HTTP {r.status}")
                    cam.error, backoff = None, 1.0
                    buf = b""
                    async for chunk in r.content.iter_any():
                        buf += chunk
                        while True:
                            s = buf.find(SOI)
                            if s < 0:
                                buf = buf[-1:]
                                break
                            e = buf.find(EOI, s + 2)
                            if e < 0:
                                buf = buf[s:]
                                if len(buf) > MAX_JPEG:
                                    buf = b""
                                break
                            await cam.put(buf[s:e + 2])
                            buf = buf[e + 2:]
            except asyncio.CancelledError:
                raise
            except Exception as e:
                cam.error = f"{type(e).__name__}: {e}"[:200]
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    async def _events(self, cam: Camera):
        url = str(cam.info_in["events_url"]).replace("http://", "ws://").replace("https://", "wss://")
        backoff = 1.0
        while True:
            try:
                async with self._sess().ws_connect(url, heartbeat=20) as ws:
                    backoff = 1.0
                    async for m in ws:
                        if m.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            ev = json.loads(m.data)
                        except ValueError:
                            continue
                        if ev.get("t") != "camera_event" or not ev.get("id"):
                            continue
                        self.on_event(cam, ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 10.0)

    def on_event(self, cam: Camera, ev: dict):
        eid = str(ev["id"])
        if ev.get("source_snapshot"):
            cam.event_src[eid] = str(ev["source_snapshot"])
            while len(cam.event_src) > 200:
                cam.event_src.pop(next(iter(cam.event_src)))
        out = {"t": "camera_event", "camera": cam.id, "id": eid, "ts": ev.get("ts") or time.time(),
               "label": ev.get("label"), "description": ev.get("description"), "box": ev.get("box"),
               "ground": ev.get("ground"), "snapshot": f"/cameras/{cam.id}/events/{eid}.jpg"}
        for k in ("vision", "dispatch", "rule"):  # additive extras from Watch (rule: contract v1.1)
            if ev.get(k) is not None:
                out[k] = ev[k]
        cam.last_event = {k: v for k, v in out.items() if k != "t"}
        self.hub._broadcast(out)
        mem = getattr(self.hub, "memory", None)
        if mem is not None and eid in cam.event_src:  # spatial memory: "where did I last see the cat" from any camera
            asyncio.get_running_loop().create_task(self._remember(mem, cam, eid, out))

    async def _remember(self, mem, cam: Camera, eid: str, ev: dict) -> None:
        try:
            jpg = await self.event_jpeg(cam, eid)
            if jpg:
                await mem.add_fixed(jpg, cam.info(), ev)
        except Exception:
            log.debug("camera event into memory failed", exc_info=True)

    async def event_jpeg(self, cam: Camera, eid: str) -> bytes | None:
        """An event's snapshot (cached 20; fetched from the camera process once). None = gone / unreachable."""
        if eid in cam.event_jpgs:
            return cam.event_jpgs[eid]
        path = cam.event_src.get(eid)
        if not path or not path.startswith("/"):
            return None
        p = urlsplit(cam.info_in["source_url"])
        try:
            async with self._sess().get(f"{p.scheme}://{p.netloc}{path}",
                                        timeout=aiohttp.ClientTimeout(total=5)) as r:
                if r.status != 200:
                    return None
                body = await r.read()
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return None
        cam.event_jpgs[eid] = body
        while len(cam.event_jpgs) > 20:
            cam.event_jpgs.pop(next(iter(cam.event_jpgs)))
        return body

    # HTTP ----------------------------------------------------------------------------------------------
    def routes(self) -> list:
        return [web.post("/cameras/register", self.h_register), web.delete("/cameras/{cam}", self.h_delete),
                web.get("/cameras", self.h_list), web.get("/cameras/{cam}/video.mjpeg", self.h_mjpeg),
                web.get("/cameras/{cam}/snapshot.jpg", self.h_snapshot),
                web.get("/cameras/{cam}/events/{event}.jpg", self.h_event_jpg),
                web.get("/watch/rules", self.h_watch), web.post("/watch/rules", self.h_watch),
                web.delete("/watch/rules/{rid}", self.h_watch), web.get("/watch/events", self.h_watch),
                # many cameras in one Watch: list, add at runtime (persisted), remove, discover (USB / ONVIF / mDNS)
                web.get("/watch/cameras", self.h_watch), web.post("/watch/cameras/add", self.h_watch),
                web.get("/watch/cameras/discover", self.h_watch), web.delete("/watch/cameras/{wid}", self.h_watch)]

    # Watch API proxy (contract v1.1) --------------------------------------------------------------------
    def watch_url(self) -> str | None:
        """Base URL of the Watch that registered a camera (live cameras first)."""
        cams = sorted(self.cams.values(), key=lambda c: not c.live)
        for c in cams:
            if c.info_in.get("watch_url"):
                return str(c.info_in["watch_url"]).rstrip("/")
        return None

    def _pilot_ok(self, req) -> bool:
        """'pilot role, paired' for HTTP: with a pairing code, the X-Pair-Code header must carry it; an open hub
        (no code: sim/replay/read-only) lets anyone in, like its other HTTP routes."""
        import hmac
        s = self.hub.safety
        if not s.code_required:
            return True
        got = req.headers.get("X-Pair-Code", "")
        return bool(got) and hmac.compare_digest(got.encode(), s.pair_code.encode())

    async def h_watch(self, req):
        if not self._pilot_ok(req):
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        base = self.watch_url()
        if not base:
            return web.json_response({"error": "no Watch"}, status=404)
        path = req.path[len("/watch"):]  # /rules, /rules/<id>, /events
        url = base + path + (("?" + req.query_string) if req.query_string else "")
        data = await req.read() if req.method == "POST" else None
        if data is not None and len(data) > 64 * 1024:
            return web.json_response({"error": "body too large"}, status=413)
        try:
            async with self._sess().request(req.method, url, data=data,
                                            headers={"Content-Type": "application/json"} if data else None,
                                            timeout=aiohttp.ClientTimeout(total=60)) as r:
                body = await r.read()
                return web.Response(body=body, status=r.status, content_type="application/json")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return web.json_response({"error": f"Watch not reachable: {type(e).__name__}"}, status=502)

    def _cam(self, req) -> Camera:
        cam = self.cams.get(req.match_info["cam"])
        if cam is None:
            raise web.HTTPNotFound(text="no such camera")
        return cam

    async def h_register(self, req):
        if not _loopback(req):
            raise web.HTTPForbidden(text="cameras register from this machine only")
        try:
            body = await req.json()
        except ValueError:
            raise web.HTTPBadRequest(text="json body")
        ok, res = self.register(body if isinstance(body, dict) else {})
        if not ok:
            return web.json_response({"ok": False, "reason": res}, status=400)
        return web.json_response({"ok": True, "camera": res})

    async def h_delete(self, req):
        if not _loopback(req):
            raise web.HTTPForbidden(text="from this machine only")
        return web.json_response({"ok": self.unregister(req.match_info["cam"])})

    async def h_list(self, req):
        return web.json_response({"cameras": self.summary()})

    async def h_snapshot(self, req):
        cam = self._cam(req)
        if cam.jpg is None:
            return web.Response(status=503, text="no frame yet")
        try:
            max_w = int(req.query.get("max_w", 0))
        except ValueError:
            max_w = 0
        body = await cam.scaled_jpeg(max_w) if 64 <= max_w < 4096 else cam.jpg
        return web.Response(body=body, content_type="image/jpeg", headers={"Cache-Control": "no-store"})

    async def h_event_jpg(self, req):
        cam = self._cam(req)
        eid = req.match_info["event"]
        if eid not in cam.event_jpgs and not str(cam.event_src.get(eid) or "").startswith("/"):
            raise web.HTTPNotFound(text="no such event")
        body = await self.event_jpeg(cam, eid)
        if body is None:
            raise web.HTTPBadGateway(text="camera not reachable or snapshot gone")
        return web.Response(body=body, content_type="image/jpeg")

    async def h_mjpeg(self, req):
        cam = self._cam(req)
        try:
            max_w = int(req.query.get("max_w", 0))  # 0 = full size
            max_w = 0 if max_w <= 0 else max(64, max_w)
            fps_cap = float(req.query.get("fps", 0))  # 0 = every frame
            fps_cap = 0.0 if fps_cap <= 0 else max(0.5, fps_cap)
        except ValueError:
            raise web.HTTPBadRequest(text="max_w / fps must be numbers")
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=go2frame",
                                           "Cache-Control": "no-store", "Pragma": "no-cache"})
        await resp.prepare(req)
        me = asyncio.current_task()
        self.hub._streams.add(me)
        seq, last = -1, 0.0
        try:
            while True:
                async with cam.cond:
                    await cam.cond.wait_for(lambda: cam.jpg is not None and cam.seq != seq)
                if fps_cap and time.monotonic() - last < 1.0 / fps_cap - 0.005:
                    seq = cam.seq  # skip this frame (rate cap)
                    continue
                seq, last = cam.seq, time.monotonic()
                jpg = await cam.scaled_jpeg(max_w)
                await resp.write(b"--go2frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            self.hub._streams.discard(me)
        return resp
