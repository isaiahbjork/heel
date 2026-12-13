"""Dog audio (PROTOCOL.md "Dog audio (v1)"): two-way audio like a security camera, generic so a hardware mic / speaker on
the dog plugs in with no client changes. First device: the rider phone (go2hub/rider.py).

Format everywhere: 16 kHz mono signed 16-bit little-endian PCM ("pcm16"), chunks of ~20-100 ms.

Devices (a WS client with role "rider"; a future dog mic/speaker joins the same way):
- `{"t":"audio_register", name?, source:{rate, format}?, sink:{rate, format}?}` -> it is an audio source (mic)
  and/or sink (speaker); ids `<device>-mic` / `<device>-speaker` (device = rider camera prefix, e.g. rider-back).
  Answer `{"t":"audio_register_ack", source, sink}`. Removed when the socket closes.
- Source: the hub sends `{"t":"audio_in_ctl", on}`: on = someone listens, stream; off = nobody, stop. The source
  sends binary `[n][tag "ai"][pcm16]` (audio_in).
- Sink: `{"t":"audio_out_ctl", on, from}`: on = a pilot talks: play what follows, mute your own mic / speech
  recognition (no echo); off = done. The hub sends binary `[n][tag "ao"][pcm16]` (audio_out) to it.

Pilots (same pairing as other pilot calls):
- Listen: `GET /audio/listen?source=<id>` (header X-Pair-Code, or `?code=`; an open hub lets anyone in) ->
  `audio/L16;rate=16000;channels=1` raw stream, chunked, for as long as the client reads. Without `source`: the
  first source. A slow reader loses chunks (never builds a queue).
- Talk: WS `{"t":"audio_talk", on, sink?}` -> `{"t":"audio_talk_result", ok, on, sink, reason?}`; one talker per sink
  (another pilot holding it: refused). While on, the pilot sends binary `[n]["ao"][pcm16]` on its WS; anything else
  is dropped. Ends on `on:false`, disconnect, or 10 s without audio.
- state: `audio_sources: [{id, name, kind, rate, format, listeners, live}]`, `audio_sinks: [{id, name, kind, rate,
  format, talker}]` (talker = pilot name or null).
"""
from __future__ import annotations

import asyncio
import hmac
import logging
import time

from aiohttp import web

log = logging.getLogger("go2hub.audio")

RATE = 16000
FORMAT = "pcm16"
LISTEN_Q = 25  # chunks buffered per listener before it drops
TALK_IDLE_S = 10.0
LIVE_S = 2.0


def _frame(tag: str, body: bytes) -> bytes:
    t = tag.encode()
    return bytes([len(t)]) + t + body


class DogAudio:
    def __init__(self, hub):
        self.hub = hub
        self.sources: dict[str, dict] = {}  # id -> {cid, name, kind, rate, format, listeners:set[Queue], last}
        self.sinks: dict[str, dict] = {}  # id -> {cid, name, kind, rate, format, talker, last}

    # state --------------------------------------------------------------------------------------------
    def summary_sources(self) -> list[dict]:
        now = time.monotonic()
        return [{"id": k, "name": s["name"], "kind": s["kind"], "rate": s["rate"], "format": s["format"],
                 "listeners": len(s["listeners"]), "live": now - s["last"] < LIVE_S} for k, s in self.sources.items()]

    def summary_sinks(self) -> list[dict]:
        return [{"id": k, "name": s["name"], "kind": s["kind"], "rate": s["rate"], "format": s["format"],
                 "talker": self.hub._name(s["talker"]) if s["talker"] else None} for k, s in self.sinks.items()]

    # devices ------------------------------------------------------------------------------------------
    def register(self, cid: str, m: dict, device: str, name: str, kind: str) -> None:
        self.gone(cid, quiet=True)
        src = snk = None
        if isinstance(m.get("source"), dict):
            src = f"{device}-mic"
            self.sources[src] = {"cid": cid, "name": f"{name} mic", "kind": kind, "rate": RATE, "format": FORMAT,
                                 "listeners": set(), "last": 0.0}
        if isinstance(m.get("sink"), dict):
            snk = f"{device}-speaker"
            self.sinks[snk] = {"cid": cid, "name": f"{name} speaker", "kind": kind, "rate": RATE, "format": FORMAT,
                               "talker": None, "last": 0.0}
        log.info("audio device %s: source %s sink %s", name, src, snk)
        self.hub._push(cid, {"t": "audio_register_ack", "source": src, "sink": snk, "rate": RATE, "format": FORMAT})

    def gone(self, cid: str, quiet: bool = False) -> None:
        for k in [k for k, s in self.sources.items() if s["cid"] == cid]:
            for q in self.sources.pop(k)["listeners"]:
                q.put_nowait(None)  # end the listen streams
        for k in [k for k, s in self.sinks.items() if s["cid"] == cid]:
            self.sinks.pop(k)
        for k, s in self.sinks.items():  # a talker left
            if s["talker"] == cid:
                self._talk_off(k, "talker left")

    def on_binary(self, cid: str, tag: str, body: bytes) -> bool:
        """True = an audio frame (handled)."""
        if tag == "ai":
            for k, s in self.sources.items():
                if s["cid"] == cid:
                    s["last"] = time.monotonic()
                    for q in list(s["listeners"]):
                        if q.qsize() < LISTEN_Q:
                            q.put_nowait(body)
                    return True
            return True
        if tag == "ao":
            for k, s in self.sinks.items():
                if s["talker"] == cid:
                    s["last"] = time.monotonic()
                    self._send_bin(s["cid"], _frame("ao", body))
            return True
        return False

    def _send_bin(self, cid: str, data: bytes) -> None:
        c = self.hub.ws_clients.get(cid)
        if c is not None:
            c.push(data)

    # pilots -------------------------------------------------------------------------------------------
    def handle(self, cid: str, t, m: dict) -> bool:
        if t != "audio_talk":
            return False
        on, sink = m.get("on") is True, m.get("sink") or next(iter(self.sinks), None)

        def reply(ok, reason=None):
            self.hub._push(cid, {"t": "audio_talk_result", "ok": ok, "on": on, "sink": sink, "reason": reason})
        if self.hub.safety.role_of(cid) != "pilot":
            reply(False, "pair this phone as pilot first")
            return True
        s = self.sinks.get(sink) if sink else None
        if s is None:
            reply(False, "no speaker on the dog")
            return True
        if on:
            if s["talker"] not in (None, cid):
                reply(False, f"{self.hub._name(s['talker'])} is talking")
                return True
            s["talker"], s["last"] = cid, time.monotonic()
            self.hub._push(s["cid"], {"t": "audio_out_ctl", "on": True, "from": self.hub._name(cid)})
            log.info("talk on %s by %s", sink, self.hub._name(cid))
        elif s["talker"] == cid:
            self._talk_off(sink, "done")
        reply(True)
        return True

    def _talk_off(self, sink: str, why: str) -> None:
        s = self.sinks.get(sink)
        if s is None or s["talker"] is None:
            return
        who = s["talker"]
        s["talker"] = None
        self.hub._push(s["cid"], {"t": "audio_out_ctl", "on": False})
        self.hub._push(who, {"t": "audio_talk_result", "ok": True, "on": False, "sink": sink, "reason": why})
        log.info("talk off %s (%s)", sink, why)

    def tick(self) -> None:
        now = time.monotonic()
        for k, s in list(self.sinks.items()):
            if s["talker"] and now - s["last"] > TALK_IDLE_S:
                self._talk_off(k, "no audio for 10 s")

    # HTTP listen ---------------------------------------------------------------------------------------
    def routes(self) -> list:
        return [web.get("/audio/listen", self.h_listen), web.get("/audio", self.h_list)]

    def _pilot_ok(self, req) -> bool:
        s = self.hub.safety
        if not s.code_required:
            return True
        got = req.headers.get("X-Pair-Code", "") or req.query.get("code", "")
        return bool(got) and hmac.compare_digest(got.encode(), s.pair_code.encode())

    async def h_list(self, req):
        return web.json_response({"sources": self.summary_sources(), "sinks": self.summary_sinks()})

    async def h_listen(self, req):
        if not self._pilot_ok(req):
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)
        sid = req.query.get("source") or next(iter(self.sources), None)
        s = self.sources.get(sid) if sid else None
        if s is None:
            return web.json_response({"error": "no microphone on the dog"}, status=404)
        resp = web.StreamResponse(headers={"Content-Type": f"audio/L16;rate={RATE};channels=1",
                                           "Cache-Control": "no-store", "X-Audio-Rate": str(RATE)})
        await resp.prepare(req)
        q: asyncio.Queue = asyncio.Queue()
        first = not s["listeners"]
        s["listeners"].add(q)
        if first:
            self.hub._push(s["cid"], {"t": "audio_in_ctl", "on": True})
        me = asyncio.current_task()
        self.hub._streams.add(me)
        try:
            while True:
                chunk = await q.get()
                if chunk is None:
                    break
                await resp.write(chunk)
        except (ConnectionError, asyncio.CancelledError):
            pass
        finally:
            self.hub._streams.discard(me)
            s["listeners"].discard(q)
            if not s["listeners"] and self.sources.get(sid) is s:
                self.hub._push(s["cid"], {"t": "audio_in_ctl", "on": False})
        return resp
