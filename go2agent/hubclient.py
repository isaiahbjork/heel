"""The agent's link to go2hub: one WS as role "agent" + plain HTTP GETs. Never talks to the dog.

Keeps the latest `state`, `dimos` and `grid` messages; request/answer pairs (goal -> goal_result, agent_turn ->
agent_turn_result, memory_query -> memory_result) resolve futures. `on_message` callbacks see every text message
(the runner uses them for agent_task / agent_cancel).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time

import aiohttp

log = logging.getLogger("go2agent.hub")


class HubClient:
    def __init__(self, base: str, name: str = "agent", code: str | None = None):
        self.base = base.rstrip("/")
        if self.base.startswith("ws"):
            self.base = "http" + self.base[2:].removesuffix("/ws")
        self.name = name
        self.code = code if code is not None else (os.environ.get("GO2AGENT_CODE") or None)
        self.session: aiohttp.ClientSession | None = None
        self.ws = None
        self.state: dict = {}
        self.state_t = 0.0
        self.dimos: dict | None = None
        self.dimos_seq = 0  # bumps on every dimos message
        self.dimos_cond = asyncio.Condition()
        self.grid: dict | None = None
        self.role: str | None = None
        self.connected = asyncio.Event()
        self.handlers: list = []  # async or sync callables(msg)
        self._waiters: dict[tuple[str, object], asyncio.Future] = {}
        self._req = 0

    # connection -------------------------------------------------------------------------------------
    async def run(self, stop: asyncio.Event | None = None) -> None:
        """Connect, reconnect after 2 s on any drop, until `stop` is set."""
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))
        try:
            while stop is None or not stop.is_set():
                try:
                    await self._session_once()
                except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
                    log.info("hub link: %s", e)
                self.connected.clear()
                await asyncio.sleep(2.0)
        finally:
            await self.session.close()

    async def _session_once(self) -> None:
        async with self.session.ws_connect(self.base + "/ws", heartbeat=5, max_msg_size=1 << 24) as ws:
            self.ws = ws
            hello = {"t": "hello", "name": self.name, "role": "agent"}  # not lite: the `grid` msg feeds map_image
            if self.code:
                hello["code"] = self.code
            await ws.send_str(json.dumps(hello))
            async for m in ws:
                if m.type == aiohttp.WSMsgType.TEXT:
                    try:
                        msg = json.loads(m.data)
                    except ValueError:
                        continue
                    await self._on(msg)
                elif m.type == aiohttp.WSMsgType.ERROR:
                    break
        self.ws = None

    async def _on(self, m: dict) -> None:
        t = m.get("t")
        if t == "hello_ack":
            self.role = m.get("role")
            if self.role != "agent":
                log.error("hub gave role %s (pairing code? another agent connected?)", self.role)
            self.connected.set()
        elif t == "state":
            self.state, self.state_t = m, time.monotonic()
        elif t == "dimos":
            self.dimos = m
            async with self.dimos_cond:
                self.dimos_seq += 1
                self.dimos_cond.notify_all()
        elif t == "grid":
            self.grid = m
        key = None
        if t == "goal_result":
            key = ("goal_result", m.get("req"))
        elif t in ("agent_turn_result", "agent_action_result", "agent_nudge_result", "agent_tight_result"):
            key = (t, m.get("id"))
        elif t == "memory_result":
            key = ("memory_result", m.get("id"))
        elif t in ("agent_frame_result", "clearance_result", "local_grid_result"):
            key = (t, m.get("req"))
        if key is not None:
            f = self._waiters.pop(key, None)
            if f is not None and not f.done():
                f.set_result(m)
        for h in list(self.handlers):
            r = h(m)
            if asyncio.iscoroutine(r):
                await r

    async def send(self, **msg) -> bool:
        ws = self.ws
        if ws is None or ws.closed:
            return False
        await ws.send_str(json.dumps(msg))
        return True

    async def request(self, kind: str, answer: str, timeout: float, /, **msg) -> dict | None:
        """Send {t: kind, ...} with a fresh id and wait for the answer message (None on timeout / no link)."""
        self._req += 1
        rid = f"ag{self._req}"
        key_field = "req" if kind in ("goal", "agent_frame", "clearance", "local_grid") else "id"
        msg[key_field] = rid
        f = asyncio.get_running_loop().create_future()
        self._waiters[(answer, rid)] = f
        if not await self.send(t=kind, **msg):
            self._waiters.pop((answer, rid), None)
            return None
        try:
            return await asyncio.wait_for(f, timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self._waiters.pop((answer, rid), None)

    # HTTP -----------------------------------------------------------------------------------------------
    async def get_bytes(self, path: str, timeout: float = 5.0) -> bytes | None:
        try:
            async with self.session.get(self.base + path, headers=self._auth(),
                                        timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                if r.status != 200:
                    return None
                return await r.read()
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
            return None

    async def get_json(self, path: str, timeout: float = 10.0):
        b = await self.get_bytes(path, timeout)
        if b is None:
            return None
        try:
            return json.loads(b)
        except ValueError:
            return None

    def _auth(self) -> dict:
        """Pilot-only HTTP routes (/watch/*): the pairing code as a header (loopback needs none on an open hub)."""
        return {"X-Pair-Code": self.code} if self.code else {}

    async def http_json(self, method: str, path: str, body: dict | None = None, timeout: float = 20.0):
        """-> (status, parsed json or text); status 0 = no connection. For the hub's /watch/* proxy (POST/DELETE)."""
        try:
            async with self.session.request(method, self.base + path, json=body, headers=self._auth(),
                                            timeout=aiohttp.ClientTimeout(total=timeout)) as r:
                raw = await r.read()
                try:
                    return r.status, json.loads(raw)
                except ValueError:
                    return r.status, raw.decode("utf-8", "replace")[:300]
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError) as e:
            return 0, f"{type(e).__name__}: {e}"[:200]

    async def camera_jpeg(self, w: int = 640) -> bytes | None:
        """Latest camera frame: go2mem's /camera/latest.jpg?w=, else /snapshot.jpg resized here."""
        b = await self.get_bytes(f"/camera/latest.jpg?w={w}", 3.0)
        if b:
            return b
        b = await self.get_bytes("/snapshot.jpg", 3.0)
        if not b:
            return None
        return resize_jpeg(b, w)

    # helpers --------------------------------------------------------------------------------------------
    def pose(self) -> dict | None:
        p = self.state.get("pose")
        return p if isinstance(p, dict) else None


def resize_jpeg(b: bytes, w: int, quality: int = 80) -> bytes:
    import io

    from PIL import Image

    im = Image.open(io.BytesIO(b)).convert("RGB")
    if im.width > w:
        im = im.resize((w, max(1, round(im.height * w / im.width))), Image.BILINEAR)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality)
    return out.getvalue()
