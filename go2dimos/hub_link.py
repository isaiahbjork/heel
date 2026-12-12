"""Plain-Python go2hub client for DimOS (no DimOS imports; testable on its own).

One background thread runs an asyncio loop with: the WS session (hello as role "planner", state JSON, binary
GO2LIDR1 LiDAR frames, goal/cancel_goal/tele from the hub) and the MJPEG reader. Callbacks run on that thread;
keep them short. `send()` is thread-safe. Reconnects with backoff; never talks to the dog.

Motion: `move()` drops the command when `dry_run` is true (counted in `dropped_moves`). Otherwise it takes FREE
control once (a pilot always outranks the planner, per docs/PROTOCOL.md) and sends `move`; the hub applies lease, caps,
e-stop and pairing. A turn in place slower than MIN_TURN_WZ is raised to it (`shape_twist`, Go2 deadband).
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import struct
import threading
import time
from collections.abc import Callable
from typing import Any

import aiohttp
import numpy as np

log = logging.getLogger("go2dimos.hub")

# Turn-in-place deadband (real dog, 2026-12-11): DimOS's PController asks 0.2-0.3 rad/s for an initial / final
# rotation (k 0.5 x yaw error, floor 0.2). The real Go2 got those Moves through the hub, twitched and did not turn,
# so the local planner sat in initial_rotation until "Robot is stuck" every 8 s. A pure rotation below this rate is
# raised to it (sign kept). The exact deadband of sport Move on the Go2 is UNVERIFIED; tune with env.
MIN_TURN_WZ = float(os.environ.get("GO2DIMOS_MIN_WZ", 0.5))
TURN_IN_PLACE_V = 0.05  # |(vx, vy)| below this = turning in place


def shape_twist(vx: float, vy: float, wz: float, min_wz: float = MIN_TURN_WZ) -> tuple[float, float, float]:
    """Deadband compensation: a non-zero turn in place slower than `min_wz` goes out at `min_wz`.
    Moves with real linear speed and full stops pass unchanged."""
    if wz != 0.0 and math.hypot(vx, vy) < TURN_IN_PLACE_V and abs(wz) < min_wz:
        wz = math.copysign(min_wz, wz)
    return vx, vy, wz


MAGIC = b"GO2LIDR1"
HEADER = struct.Struct("<8sId")


def parse_lidar(frame: bytes) -> tuple[float, np.ndarray]:
    magic, n, ts = HEADER.unpack_from(frame, 0)
    if magic != MAGIC:
        raise ValueError("bad magic")
    pts = np.frombuffer(frame, dtype="<f2", count=n * 3, offset=HEADER.size).reshape(n, 3)
    return ts, pts.astype(np.float32)


def split_mjpeg(buf: bytearray) -> list[bytes]:
    """Pull complete JPEGs (SOI..EOI) out of a multipart buffer; leaves the tail in `buf`."""
    out = []
    while True:
        s = buf.find(b"\xff\xd8")
        if s < 0:
            buf.clear()
            return out
        e = buf.find(b"\xff\xd9", s + 2)
        if e < 0:
            del buf[:s]
            return out
        out.append(bytes(buf[s:e + 2]))
        del buf[:e + 2]


class HubLink:
    def __init__(self, url: str = "http://127.0.0.1:8766", name: str = "DimOS", code: str | None = None,
                 dry_run: bool = True, video: bool = True, lidar_full: bool = True):
        self.base = url.rstrip("/")
        self.ws_url = self.base.replace("http://", "ws://").replace("https://", "wss://") + "/ws"
        self.name, self.code, self.dry_run, self.video, self.lidar_full = name, code, dry_run, video, lidar_full
        self.on_state: Callable[[dict], None] | None = None
        self.on_lidar: Callable[[float, np.ndarray], None] | None = None
        self.on_jpeg: Callable[[bytes], None] | None = None
        self.on_msg: Callable[[dict], None] | None = None  # goal, cancel_goal, tele, hello_ack
        self.state: dict | None = None
        self.role: str | None = None
        self.connected = False
        self.dropped_moves = 0  # dry run
        self.refused_moves = 0  # not holding control
        self.sent_moves = 0
        self.boosted_moves = 0  # turn in place raised to MIN_TURN_WZ
        self.last_move: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None  # (in, out)
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # lifecycle -----------------------------------------------------------
    def start(self) -> None:
        if self._thread:
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="go2dimos-hub", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._loop:
            self._loop.call_soon_threadsafe(lambda: [t.cancel() for t in asyncio.all_tasks(self._loop)])
        if self._thread:
            self._thread.join(timeout=3)

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        tasks = [self._ws_loop()] + ([self._mjpeg_loop()] if self.video else [])
        try:
            self._loop.run_until_complete(asyncio.gather(*tasks))
        except (asyncio.CancelledError, RuntimeError):
            pass

    # sending -------------------------------------------------------------
    def send(self, msg: dict[str, Any]) -> None:
        if self._loop is None:
            return
        data = json.dumps(msg)

        async def _go():
            ws = self._ws
            if ws is not None and not ws.closed:
                await ws.send_str(data)
        asyncio.run_coroutine_threadsafe(_go(), self._loop)

    def holds_control(self) -> bool:
        return bool(self.state) and self.state.get("controller") == self.name

    def move(self, vx: float, vy: float, wz: float) -> bool:
        cmd = (float(vx), float(vy), float(wz))
        out = shape_twist(*cmd)
        self.last_move = (cmd, out)
        if self.dry_run:
            self.dropped_moves += 1
            return False
        if not self.holds_control():
            if any(cmd):
                self.refused_moves += 1  # stop moves after the goal ended are not refusals
            return False  # the hub gives control only with a goal (PROTOCOL.md "Control rules v2" R2/R4)
        if out != cmd:
            self.boosted_moves += 1
        self.send({"t": "move", "vx": out[0], "vy": out[1], "wz": out[2]})
        self.sent_moves += 1
        return True

    # loops ---------------------------------------------------------------
    async def _ws_loop(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            try:
                async with aiohttp.ClientSession() as s, s.ws_connect(self.ws_url, heartbeat=5,
                                                                     max_msg_size=1 << 23) as ws:
                    self._ws = ws
                    hello = {"t": "hello", "name": self.name, "role": "planner"}
                    if self.code:
                        hello["code"] = self.code
                    if self.lidar_full:
                        hello["lidar"] = "full"
                    await ws.send_str(json.dumps(hello))
                    self.connected, backoff = True, 0.5
                    log.info("hub connected %s", self.ws_url)
                    async for m in ws:
                        if m.type == aiohttp.WSMsgType.BINARY:
                            if self.on_lidar:
                                try:
                                    self.on_lidar(*parse_lidar(m.data))
                                except Exception:
                                    log.warning("lidar frame dropped", exc_info=True)
                        elif m.type == aiohttp.WSMsgType.TEXT:
                            d = json.loads(m.data)
                            if d.get("t") == "state":
                                self.state = d
                                if self.on_state:
                                    self.on_state(d)
                            else:
                                if d.get("t") == "hello_ack":
                                    self.role = d.get("role")
                                if self.on_msg:
                                    self.on_msg(d)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("hub ws: %s (retry in %.1fs)", e, backoff)
            self._ws, self.connected = None, False
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 5.0)

    async def _mjpeg_loop(self) -> None:
        while not self._stop.is_set():
            try:
                async with aiohttp.ClientSession() as s, s.get(self.base + "/video.mjpeg") as r:
                    buf = bytearray()
                    async for chunk in r.content.iter_chunked(1 << 16):
                        buf += chunk
                        for jpeg in split_mjpeg(buf):
                            if self.on_jpeg:
                                self.on_jpeg(jpeg)
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.debug("mjpeg: %s", e)
            await asyncio.sleep(1.0)


def wait_for(pred: Callable[[], bool], timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return pred()
