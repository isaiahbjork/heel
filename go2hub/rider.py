"""Rider phone (PROTOCOL.md "Rider phone (v1)"): a second iPhone mounted on the dog's back becomes extra sensors.

- A client becomes a rider with WS `hello role:"rider"` (paired like a pilot: needs the code when the hub has one)
  plus optional `name`, `lenses`, or, already paired as pilot, with `{"t":"rider_hello", name, lenses}`.
  `hello_ack` / `rider_ack` {t:"rider_ack", name, cameras:[ids]}.
- Frames: binary WS messages `[n:1 byte][lens: n bytes ascii][JPEG]`. Each lens is an external camera (go2hub/
  cameras.py) id `rider-<name>-<lens>`, kind "phone", pushed instead of pulled: /cameras/{id}/video.mjpeg,
  snapshot.jpg, state.cameras, live/fps all as for any camera. Removed when the rider disconnects.
- Microphone: `{"t":"rider_heard", text, final}` -> broadcast `{"t":"rider_heard", rider, text, final, ts}`; finals
  kept (last 50) for the agent: `GET /rider/heard?since_s=60`.
- Speaker: a pilot's WS `{"t":"rider_say", text}` or `POST /rider/say {text}` (the agent; X-Pair-Code like /watch/*)
  -> every rider gets `{"t":"rider_say", text, from, ts}`; the result says how many riders got it.
- Video (v1.1): the payload after the lens header is either one JPEG or one H.264 access unit in Annex-B (start
  codes; SPS + PPS in front of every keyframe). H.264 is decoded here (PyAV, one worker per camera) and re-encoded
  to JPEG for the normal fan-out. When the decoder falls behind, the queue is dropped, the hub waits for the next
  keyframe and sends the rider `{"t":"rider_keyframe"}` (the phone also counts it as lag and steps down).
- Stream size: pilot WS `{"t":"rider_stream", resolution, lens?}` or `POST /rider/stream {resolution, lens?}` (the
  agent) -> riders get `{"t":"rider_stream", resolution: "720p"|"1080p"|"1440p"|"4k", lens?}`: the new top step;
  the phone steps down / back up to it by itself on lag.
- Stills: `POST /rider/photo {lens?}` -> the rider gets `{"t":"rider_photo", req, lens}`, answers with a binary
  message whose header is `p:<req>` (full-res JPEG) then `{"t":"rider_photo_result", req, ok, w, h, lens, error?}`.
  HTTP answer `{ok, url:"/rider/photo/<req>.jpg", w, h, lens}` (last 6 kept) or `{ok:false, error}`.
- A rider may send only hello, ping, rider_hello, rider_heard, rider_status, rider_photo_result and frames.
  Everything else is dropped: the phone on the dog never drives it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from collections import deque

from aiohttp import web

log = logging.getLogger("go2hub.rider")

RIDER_ALLOWED = ("hello", "ping", "rider_hello", "rider_heard", "rider_status", "rider_photo_result",
                 "audio_register")  # + binary "ai" (dog audio, go2hub/dogaudio.py)
RESOLUTIONS = ("720p", "1080p", "1440p", "4k")
PHOTO_TIMEOUT_S = 8.0  # 12-17: stills take 1-3 s; 15 s waits on a phone that had dropped off Wi-Fi cost a run 30 s
PHOTO_KEEP = 6
H264_QUEUE = 8  # access units waiting for the decoder before the hub drops them and waits for a keyframe


def _is_key(au: bytes) -> bool:
    """An Annex-B access unit with an SPS (7) or IDR slice (5)."""
    i = 0
    while True:
        i = au.find(b"\x00\x00\x01", i)
        if i < 0 or i + 3 >= len(au):
            return False
        if au[i + 3] & 0x1F in (5, 7):
            return True
        i += 3


H264_SUB_Q = 15  # access units queued for one H.264 client (0.5 s at 30 fps) before it skips to the next keyframe


class H264Sub:
    """One client of GET /cameras/{id}/h264 (WebSocket): the rider's H.264 as is, no re-encode."""

    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue(maxsize=H264_SUB_Q)
        self.waiting_key = True
        self.sent = 0


class H264Decoder:
    """H.264 from a rider lens -> JPEG frames on its camera. One queue + worker; decode + JPEG in a thread."""

    def __init__(self, rider: "Rider", cid: str, cam):
        self.rider, self.cid, self.cam = rider, cid, cam
        self.q: asyncio.Queue = asyncio.Queue(maxsize=H264_QUEUE)
        self.ctx = None
        self.waiting_key = True
        self.task = asyncio.get_running_loop().create_task(self.run())

    def feed(self, au: bytes) -> None:
        if self.q.full():
            while not self.q.empty():
                self.q.get_nowait()
            self.waiting_key = True
            self.rider.lagged(self.cid)
        if self.waiting_key:
            if not _is_key(au):
                return
            self.waiting_key = False
        self.q.put_nowait(au)

    async def run(self):
        while True:
            au = await self.q.get()
            jpg = await asyncio.to_thread(self._decode, au)
            if jpg:
                await self.cam.put(jpg)
                self.rider.remember(self.cam, jpg)

    def _decode(self, au: bytes) -> bytes | None:
        import av
        import cv2
        if self.ctx is None:
            self.ctx = av.CodecContext.create("h264", "r")
            # slice threads only: frame threading holds frames back (latency); 1080p30 decodes in a few ms anyway
            self.ctx.thread_type = "SLICE"
            self.ctx.thread_count = 0
        out = None
        try:
            for fr in self.ctx.decode(av.Packet(au)):
                out = cv2.imencode(".jpg", fr.to_ndarray(format="bgr24"), [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        except Exception as e:  # corrupt stream: start over at the next keyframe
            log.info("rider h264 decode error on %s: %s", self.cam.id, e)
            self.ctx, self.waiting_key = None, True
            self.rider.lagged(self.cid)
        return out

    def close(self):
        self.task.cancel()
LENSES = ("wide", "ultrawide", "tele")  # the back camera's lens (rider_lens)
POSITIONS = ("back", "front")  # v1.2 stream tags: back = forward view (chosen lens), front = backward view
TAGS = POSITIONS + LENSES  # v1 phones tag frames by lens
ROTATIONS = (0, 90, 180, 270)
SAY_MAX = 300
HEARD_KEEP = 50


def _slug(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", str(s or "phone")).strip("-").lower()
    return (s or "phone")[:24]


class Rider:
    def __init__(self, hub):
        self.hub = hub
        self.riders: dict[str, dict] = {}  # cid -> {name, slug, lenses, cams:set, status}
        self.heard: deque = deque(maxlen=HEARD_KEEP)
        self.decoders: dict[str, H264Decoder] = {}  # camera id -> decoder
        self.photos: dict[str, dict] = {}  # req -> {fut, jpg}
        self.photo_jpgs: dict[str, bytes] = {}
        self.subs: dict[str, set[H264Sub]] = {}  # camera id -> H.264 passthrough clients
        self._n = 0
        self._lag_at: dict[str, float] = {}

    # state ---------------------------------------------------------------------------------------------
    def summary(self) -> list[dict]:
        return [{"name": r["name"], "cameras": sorted(r["cams"]), "status": r.get("status"), "lens": r.get("lens"),
                 "rotation": r.get("rotation")} for r in self.riders.values()]

    def _cam_id(self, r: dict, lens: str) -> str:
        return f"rider-{r['slug']}-{lens}"

    # WS ------------------------------------------------------------------------------------------------
    def on_hello(self, cid: str, role: str, m: dict) -> None:
        if role == "rider":
            self._declare(cid, m)
        elif cid in self.riders:
            self.gone(cid)

    def _declare(self, cid: str, m: dict) -> None:
        name = str(m.get("name") or "rider")[:64]
        lenses = [x for x in (m.get("cams") or m.get("lenses") or ["wide"]) if x in TAGS] or ["wide"]
        slug = _slug(name)
        taken = {r["slug"] for c, r in self.riders.items() if c != cid}
        base, i = slug, 2
        while slug in taken:
            slug, i = f"{base}{i}", i + 1
        old = self.riders.get(cid)
        if old and old["slug"] != slug:
            self._drop_cams(old)
        r = old or {"cams": set()}
        r.update(name=name, slug=slug, lenses=lenses)
        if m.get("lens") in LENSES:
            r["lens"] = m["lens"]
        elif "lens" not in r:
            r["lens"] = next((x for x in lenses if x in LENSES), "wide")
        if m.get("rotation") in ROTATIONS:
            r["rotation"] = m["rotation"]
        self.riders[cid] = r
        for c in [c for c in r["cams"] if c not in {self._cam_id(r, x) for x in lenses}]:
            self._drop_cam(c)  # a lens the phone no longer streams
            r["cams"].discard(c)
        for lens in lenses:
            self._ensure_cam(r, lens)
        log.info("rider %s (%s) cams %s lens %s rotation %s", name, cid, lenses, r.get("lens"), r.get("rotation"))
        self.hub._push(cid, {"t": "rider_ack", "name": name, "cameras": sorted(r["cams"])})

    def _ensure_cam(self, r: dict, lens: str):
        cams = self.hub.cameras
        cid = self._cam_id(r, lens)
        cam = cams.cams.get(cid)
        if lens == "back":
            title, meta = f"{r['name']} back ({r.get('lens') or 'wide'})", {"position": "back", "facing": "forward",
                                                                            "lens": r.get("lens") or "wide"}
        elif lens == "front":
            title, meta = f"{r['name']} front", {"position": "front", "facing": "backward", "lens": "front"}
        else:
            title, meta = f"{r['name']} ({lens})", {"lens": lens}
        meta.update(mount="dog_back", rotation=r.get("rotation"))
        if cam is None:
            cam = cams.register_push({"id": cid, "name": title, "kind": "phone", "w": 1280, "h": 720, "fps": 15,
                                      "calibrated": False, "meta": meta})
        else:  # live update: lens / rotation changed
            cam.info_in["name"], cam.info_in["meta"] = title, meta
        r["cams"].add(cid)
        return cam

    def _drop_cam(self, cam_id: str) -> None:
        d = self.decoders.pop(cam_id, None)
        if d is not None:
            d.close()
        self.hub.cameras.unregister(cam_id)

    def _drop_cams(self, r: dict) -> None:
        for c in list(r["cams"]):
            self._drop_cam(c)
        r["cams"].clear()

    def lagged(self, cid: str) -> None:
        """The decoder fell behind or lost sync: ask for a keyframe (at most 2 per second); the phone steps down."""
        now = time.monotonic()
        if now - self._lag_at.get(cid, 0.0) > 0.5:
            self._lag_at[cid] = now
            self.hub._push(cid, {"t": "rider_keyframe"})

    def gone(self, cid: str) -> None:
        self._lag_at.pop(cid, None)
        r = self.riders.pop(cid, None)
        if r is not None:
            self._drop_cams(r)
            log.info("rider %s gone", r["name"])

    def is_rider(self, cid: str) -> bool:
        return cid in self.riders or self.hub.safety.role_of(cid) == "rider"

    def handle(self, cid: str, t, m: dict) -> bool:
        """True = handled (or dropped) here. Called first in Hub.handle."""
        s = self.hub.safety
        if t == "rider_hello":
            if s.role_of(cid) in ("pilot", "rider"):
                self._declare(cid, m)
            else:
                self.hub._push(cid, {"t": "rider_ack", "error": "pair this phone first"})
            return True
        if t == "rider_lens":
            if s.role_of(cid) == "pilot":
                n = self.set_lens(m.get("lens"))
                self.hub._push(cid, {"t": "rider_lens_result", "ok": n > 0, "riders": n, "lens": m.get("lens")})
            return True
        if t == "rider_torch":
            if s.role_of(cid) == "pilot":
                n = self.torch(m.get("on"), m.get("level"))
                self.hub._push(cid, {"t": "rider_torch_result", "ok": n > 0, "riders": n})
            return True
        if t == "dog_light":
            if s.role_of(cid) == "pilot":
                async def go():
                    r = await self.dog_light(m.get("level"))
                    self.hub._push(cid, {"t": "dog_light_result", **r})
                asyncio.get_running_loop().create_task(go())
            return True
        if t == "rider_zoom":
            if s.role_of(cid) == "pilot":
                n = self.zoom(m.get("factor"), m.get("x"), m.get("y"))
                self.hub._push(cid, {"t": "rider_zoom_result", "ok": n > 0, "riders": n})
                now = time.monotonic()  # pilot zooms are logged (demo recordings; a pinch sends many: 2 per second max)
                if now - getattr(self, "_zoom_log_t", 0.0) >= 0.5:
                    self._zoom_log_t = now
                    log.info("pilot rider_zoom %s at %s,%s", m.get("factor"), m.get("x"), m.get("y"))
            return True
        if t == "rider_stream":
            if s.role_of(cid) == "pilot":
                n = self.stream(m.get("resolution"), m.get("lens"))
                self.hub._push(cid, {"t": "rider_stream_result", "ok": n > 0, "riders": n, "id": m.get("id")})
            return True
        if t == "rider_say":
            if s.role_of(cid) == "pilot":
                n = self.say(m.get("text"), self.hub._name(cid))
                self.hub._push(cid, {"t": "rider_say_result", "ok": n > 0, "riders": n, "id": m.get("id")})
            return True
        if not self.is_rider(cid):
            return False
        if t == "rider_heard":
            r = self.riders.get(cid)
            text = str(m.get("text") or "").strip()[:500]
            if r is None or not text:
                return True
            ev = {"t": "rider_heard", "rider": r["name"], "text": text, "final": m.get("final") is True,
                  "ts": time.time()}
            if ev["final"]:
                self.heard.append({k: v for k, v in ev.items() if k != "t"})
            self.hub._broadcast(ev)
            return True
        if t == "rider_status":
            r = self.riders.get(cid)
            if r is not None:
                r["status"] = {k: m.get(k) for k in ("battery", "thermal", "fps", "res", "max_res", "lens", "codec",
                                                     "kbps", "auto", "zoom", "crop", "torch") if m.get(k) is not None}
                cam = self.hub.cameras.cams.get(self._cam_id(r, "back"))
                if cam is not None and isinstance(cam.info_in.get("meta"), dict) and m.get("zoom") is not None:
                    cam.info_in["meta"]["zoom"] = m.get("zoom")  # back camera zoom + crop (0..1 of the 1x frame)
                    cam.info_in["meta"]["crop"] = m.get("crop")
                if cam is not None and isinstance(cam.info_in.get("meta"), dict) and isinstance(m.get("torch"), dict):
                    cam.info_in["meta"]["torch"] = m["torch"]  # {on, level}
            return True
        if t == "audio_register":
            r = self.riders.get(cid)
            if r is not None:
                self.hub.audio.register(cid, m, f"rider-{r['slug']}", r["name"], "phone")
            return True
        if t == "rider_photo_result":
            p = self.photos.get(str(m.get("req")))
            if p is not None and not p["fut"].done():
                p["fut"].set_result(m)
            return True
        return t not in ("hello", "ping")  # a rider never drives, sets, or controls anything

    def on_binary(self, cid: str, data: bytes) -> None:
        r = self.riders.get(cid)
        if r is None or len(data) < 4:
            return
        n = data[0]
        tag = data[1:1 + n].decode("ascii", "replace")
        body = bytes(data[1 + n:])
        if tag.startswith("p:"):  # a full-res still for rider_photo
            p = self.photos.get(tag[2:])
            if p is not None and body[:2] == b"\xff\xd8":
                p["jpg"] = body
            return
        if tag not in TAGS:
            return
        cam = self.hub.cameras.cams.get(self._cam_id(r, tag)) or self._ensure_cam(r, tag)
        if body[:2] == b"\xff\xd8":
            asyncio.get_running_loop().create_task(cam.put(body))
            self.remember(cam, body)
        elif body[:3] == b"\x00\x00\x01" or body[:4] == b"\x00\x00\x00\x01":
            self._fanout(cid, cam.id, body)
            d = self.decoders.get(cam.id)
            if d is None:
                d = self.decoders[cam.id] = H264Decoder(self, cid, cam)
            d.feed(body)

    def remember(self, cam, jpg: bytes) -> None:
        """Spatial memory: rider frames like the dog camera's (go2hub/memory.py samples ~1 Hz per source while the
        dog moves). Pose = the dog's; the front camera looks backward (yaw + pi)."""
        mem = getattr(self.hub, "memory", None)
        meta = cam.info_in.get("meta") or {}
        pos = meta.get("position")
        if mem is None or pos not in POSITIONS:
            return
        mount = {k: meta.get(k) for k in ("mount", "facing", "lens", "zoom", "hfov_deg") if meta.get(k) is not None}
        mem.on_video(jpg, src=f"rider-{pos}", yaw_off=math.pi if pos == "front" else 0.0, mount=mount)
        cues = getattr(self.hub, "cues", None)
        if cues is not None:  # live person cues for a running task (go2hub/personcues.py)
            cues.feed(f"rider-{pos}", jpg, yaw_off=math.pi if pos == "front" else 0.0, mount=mount, name=cam.id)

    def _fanout(self, cid: str, cam_id: str, au: bytes) -> None:
        """H.264 passthrough: each client gets every access unit from a keyframe on; a client that falls behind
        (measured: its queue is full) skips to the next keyframe, and the phone is asked for one."""
        for sub in list(self.subs.get(cam_id, ())):
            if sub.waiting_key:
                if not _is_key(au):
                    continue
                sub.waiting_key = False
            if sub.q.full():
                while not sub.q.empty():
                    sub.q.get_nowait()
                sub.waiting_key = True
                self.lagged(cid)
                continue
            sub.q.put_nowait(au)

    def _owner(self, cam_id: str) -> str | None:
        return next((c for c, r in self.riders.items() if cam_id in r["cams"]), None)

    async def h_h264(self, req):
        """GET /cameras/{id}/h264 (WebSocket): binary messages = Annex-B H.264 access units (SPS + PPS before each
        keyframe), starting at a keyframe; for clients that decode H.264 themselves (the app: 30 fps, ~6 Mbit/s at
        1080p instead of MJPEG). Same access as /cameras/{id}/video.mjpeg."""
        cam_id = req.match_info["cam"]
        if cam_id not in self.hub.cameras.cams:
            raise web.HTTPNotFound(text="no such camera")
        ws = web.WebSocketResponse(heartbeat=5.0)
        await ws.prepare(req)
        sub = H264Sub()
        self.subs.setdefault(cam_id, set()).add(sub)
        owner = self._owner(cam_id)
        if owner:
            self._lag_at.pop(owner, None)
            self.lagged(owner)  # a keyframe now, not in up to 2 s
        me = asyncio.current_task()
        self.hub._streams.add(me)

        async def reader():
            async for _ in ws:
                pass
        rt = asyncio.create_task(reader())
        try:
            while not ws.closed and not rt.done():
                try:
                    au = await asyncio.wait_for(sub.q.get(), 2.0)
                except asyncio.TimeoutError:
                    continue
                await ws.send_bytes(au)
                sub.sent += 1
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            rt.cancel()
            self.hub._streams.discard(me)
            subs = self.subs.get(cam_id)
            if subs is not None:
                subs.discard(sub)
                if not subs:
                    self.subs.pop(cam_id, None)
        return ws

    def stream(self, resolution, lens=None) -> int:
        if resolution not in RESOLUTIONS:
            return 0
        msg = {"t": "rider_stream", "resolution": resolution}
        if lens in LENSES:
            msg["lens"] = lens
        for cid in self.riders:
            self.hub._push(cid, msg)
        log.info("rider_stream %s %s to %d rider(s)", resolution, lens or "", len(self.riders))
        return len(self.riders)

    def torch(self, on, level=None) -> int:
        """Rider flashlight (the back camera's torch): on bool, level 0.1..1 (default 1). 0 = bad args or no rider."""
        if not isinstance(on, bool):
            return 0
        msg = {"t": "rider_torch", "on": on}
        if on:
            try:
                msg["level"] = round(max(0.1, min(1.0, float(level if level is not None else 1.0))), 2)
            except (TypeError, ValueError):
                return 0
        for cid in self.riders:
            self.hub._push(cid, msg)
        log.info("rider_torch %s to %d rider(s)", msg, len(self.riders))
        return len(self.riders)

    async def dog_light(self, level) -> dict:
        """The Go2's own front LED brightness 0..10 (VUI request rt/api/vui/request, api 1005 SetBrightness,
        parameter {"brightness": n}: unitree_sdk2 go2 vui_api ids, UNVERIFIED on the Air)."""
        try:
            n = int(level)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "level 0..10"}
        if not 0 <= n <= 10:
            return {"ok": False, "reason": "level 0..10"}
        link = self.hub.link
        if link is None or not hasattr(link, "request") or not getattr(link, "connected", False):
            return {"ok": False, "level": n, "reason": "no dog link"}
        try:
            ans = await link.request("rt/api/vui/request", 1005, json.dumps({"brightness": n}), timeout=3.0)
        except Exception as e:
            return {"ok": False, "level": n, "reason": f"{type(e).__name__}: {e}"[:200]}
        code = ((ans or {}).get("data") or {}).get("header", {}).get("status", {}).get("code") if isinstance(ans, dict) else None
        log.info("dog_light %d -> %s", n, code)
        return {"ok": code in (0, None), "level": n, "code": code}

    def zoom(self, factor, x=None, y=None) -> int:
        """Camera-app zoom of the back camera: factor 0.5 (ultrawide) .. 15 (lens chosen by the phone, then up to 2x
        digital crop of the 4K capture, then sensor zoom); x, y (0..1 of the full upright frame) = the crop centre
        (pan) and focus / exposure point. 0 riders = bad factor or none."""
        try:
            f = float(factor)
        except (TypeError, ValueError):
            return 0
        if not 0.5 <= f <= 15.0:
            return 0
        msg = {"t": "rider_zoom", "factor": round(f, 3)}
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and 0 <= x <= 1 and 0 <= y <= 1:
            msg["x"], msg["y"] = float(x), float(y)
        for cid in self.riders:
            self.hub._push(cid, msg)
        return len(self.riders)

    def set_lens(self, lens) -> int:
        """Switch the rider's back camera lens (wide / ultrawide / tele); the phone answers with rider_hello."""
        if lens not in LENSES:
            return 0
        for cid in self.riders:
            self.hub._push(cid, {"t": "rider_lens", "lens": lens})
        log.info("rider_lens %s to %d rider(s)", lens, len(self.riders))
        return len(self.riders)

    async def photo(self, lens=None) -> dict:
        cid = next(iter(self.riders), None)
        if cid is None:
            return {"ok": False, "error": "no rider phone"}
        self._n += 1
        req = f"ph{self._n}"
        fut = asyncio.get_running_loop().create_future()
        self.photos[req] = {"fut": fut, "jpg": None}
        msg = {"t": "rider_photo", "req": req}
        if lens in LENSES + ("front",):
            msg["lens"] = lens
        self.hub._push(cid, msg)
        try:
            meta = await asyncio.wait_for(fut, PHOTO_TIMEOUT_S)
        except asyncio.TimeoutError:
            return {"ok": False, "error": f"the rider phone sent no photo in {PHOTO_TIMEOUT_S:.0f} s"}
        finally:
            p = self.photos.pop(req, None)
        if not meta.get("ok") or not p or not p["jpg"]:
            return {"ok": False, "error": str(meta.get("error") or "no photo")[:200]}
        self.photo_jpgs[req] = p["jpg"]
        while len(self.photo_jpgs) > PHOTO_KEEP:
            self.photo_jpgs.pop(next(iter(self.photo_jpgs)))
        out = {"ok": True, "url": f"/rider/photo/{req}.jpg", "bytes": len(p["jpg"])}
        out.update({k: meta.get(k) for k in ("w", "h", "lens", "depth_m") if meta.get(k) is not None})
        return out

    def say(self, text, src: str) -> int:
        text = " ".join(str(text or "").split())[:SAY_MAX]
        if not text:
            return 0
        msg = json.dumps({"t": "rider_say", "text": text, "from": src, "ts": time.time()})
        n = 0
        for cid in self.riders:
            c = self.hub.ws_clients.get(cid)
            if c is not None:
                c.push(msg)
                n += 1
        log.info("rider_say from %s to %d rider(s): %s", src, n, text)
        return n

    # HTTP (the agent) ----------------------------------------------------------------------------------
    def routes(self) -> list:
        return [web.post("/rider/say", self.h_say), web.get("/rider/heard", self.h_heard),
                web.get("/rider", self.h_list), web.post("/rider/stream", self.h_stream),
                web.post("/rider/photo", self.h_photo), web.post("/rider/lens", self.h_lens),
                web.post("/rider/zoom", self.h_zoom), web.post("/rider/torch", self.h_torch),
                web.post("/dog/light", self.h_dog_light), web.get("/cameras/{cam}/h264", self.h_h264), web.get("/rider/photo/{req}.jpg", self.h_photo_jpg)]

    async def _body(self, req) -> dict | None:
        if not self.hub.cameras._pilot_ok(req):
            return None
        try:
            b = await req.json()
        except ValueError:
            b = {}
        return b if isinstance(b, dict) else {}

    async def h_stream(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        if body.get("resolution") not in RESOLUTIONS:
            return web.json_response({"error": f"resolution: one of {list(RESOLUTIONS)}"}, status=400)
        if not self.riders:
            return web.json_response({"ok": False, "riders": 0, "error": "no rider phone"})
        n = self.stream(body["resolution"], body.get("lens"))
        return web.json_response({"ok": n > 0, "riders": n})

    async def h_lens(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        if body.get("lens") not in LENSES:
            return web.json_response({"error": f"lens: one of {list(LENSES)}"}, status=400)
        if not self.riders:
            return web.json_response({"ok": False, "riders": 0, "error": "no rider phone"})
        n = self.set_lens(body["lens"])
        return web.json_response({"ok": n > 0, "riders": n, "lens": body["lens"]})

    async def h_torch(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        if not self.riders:
            return web.json_response({"ok": False, "riders": 0, "error": "no rider phone"})
        n = self.torch(body.get("on"), body.get("level"))
        if n == 0:
            return web.json_response({"error": "on: true/false, level: 0.1..1"}, status=400)
        return web.json_response({"ok": True, "riders": n})

    async def h_dog_light(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        return web.json_response(await self.dog_light(body.get("level")))

    async def h_zoom(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        if not self.riders:
            return web.json_response({"ok": False, "riders": 0, "error": "no rider phone"})
        n = self.zoom(body.get("factor"), body.get("x"), body.get("y"))
        if n == 0:
            return web.json_response({"error": "factor: 0.5..15"}, status=400)
        return web.json_response({"ok": True, "riders": n})

    async def h_photo(self, req):
        body = await self._body(req)
        if body is None:
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        return web.json_response(await self.photo(body.get("lens")))

    async def h_photo_jpg(self, req):
        jpg = self.photo_jpgs.get(req.match_info["req"])
        if jpg is None:
            raise web.HTTPNotFound(text="no such photo")
        return web.Response(body=jpg, content_type="image/jpeg")

    async def h_say(self, req):
        if not self.hub.cameras._pilot_ok(req):
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        try:
            body = await req.json()
        except ValueError:
            return web.json_response({"error": "json body"}, status=400)
        if not self.riders:
            return web.json_response({"ok": False, "riders": 0, "error": "no rider phone"})
        n = self.say((body or {}).get("text"), str((body or {}).get("from") or "agent")[:32])
        return web.json_response({"ok": n > 0, "riders": n})

    async def h_heard(self, req):
        if not self.hub.cameras._pilot_ok(req):
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        try:
            since = float(req.query.get("since_s", 60))
        except ValueError:
            since = 60.0
        cut = time.time() - since
        return web.json_response({"riders": len(self.riders),
                                  "heard": [h for h in self.heard if h["ts"] >= cut]})

    async def h_list(self, req):
        return web.json_response({"riders": self.summary()})
