"""Test-only planner: speaks the planner contract in docs/PROTOCOL.md without DimOS, so the phone app and cockpit can be built
and checked against hub replay. Never sends `move` (it is always a dry run), except with --drive --move against the
sim dog (go2agent tests): then it turns toward the goal and drives straight to it.

  .venv-cam/bin/python -m go2dimos.fake_planner --hub ws://127.0.0.1:8790/ws

Goal -> "planning" (0.4 s) -> "driving" with a straight path from the current pose (dry run, the pose does not
follow) -> "arrived" after --arrive-s. A goal closer than 0.3 m is "arrived" at once; a goal further than 25 m is
"failed" (reason "no path"). --take-control sends take_control on each drive (the hub ignores it since control rules v2; kept for old hubs);
--blocked-after S reports "blocked" for 1.5 s, S seconds into a drive. tele -> tele_out: passes the twist through, scaled to 0.5 when |vx| > 0.3 (so the
clamp path is visible in tests).
"""
from __future__ import annotations

import argparse
import os
import asyncio
import json
import math
import time

import aiohttp


FAKE_DRIVE = False  # --drive: report dry_run false (UI tests of drive mode); it still never sends a move
MOVE = False  # --move (sim dog tests only, with --drive): actually drive to the goal with `move` (turn, then go straight)
NEED_MAP = False  # --need-map: like DimOS's A*, a goal outside every map/LiDAR frame received fails ("goal outside map")
CELL = 0.5
KNOWN: set[tuple[int, int]] = set()  # xy cells (CELL m) seen in GO2LIDR1 frames (live LiDAR + the hub's map frames)


def note_frame(data: bytes) -> None:
    import struct
    import numpy as np
    if len(data) < 20 or data[:8] != b"GO2LIDR1":
        return
    n = struct.unpack_from("<I", data, 8)[0]
    pts = np.frombuffer(data, dtype="<f2", count=n * 3, offset=20).reshape(-1, 3).astype(np.float32)
    cells = np.unique(np.floor(pts[:, :2] / CELL).astype(np.int32), axis=0)
    KNOWN.update(map(tuple, cells.tolist()))


def straight_path(x0, y0, x1, y1, step=0.1, max_pts=200):
    n = max(2, min(max_pts, int(math.hypot(x1 - x0, y1 - y0) / step) + 1))
    return [[round(x0 + (x1 - x0) * i / (n - 1), 3), round(y0 + (y1 - y0) * i / (n - 1), 3)] for i in range(n)]


class FakePlanner:
    def __init__(self, ws, arrive_s=8.0, take_control=False, blocked_after=None):
        self.ws = ws
        self.take_control = take_control
        self.blocked_after = blocked_after
        self.arrive_s = arrive_s
        self.pose = (0.0, 0.0)
        self.yaw = 0.0
        self.controller = None
        self.status = "idle"
        self.goal = None
        self.path = []
        self.reason = None
        self.task: asyncio.Task | None = None

    async def send_status(self):
        await self.ws.send_str(json.dumps({
            "t": "dimos", "status": self.status, "goal": self.goal, "path": self.path, "dry_run": not FAKE_DRIVE,
            "guard": True, "reason": self.reason, "map_age_s": 0.2, "ts": time.time()}))

    async def set(self, status, reason=None):
        self.status, self.reason = status, reason
        await self.send_status()

    async def run_goal(self, x, y):
        self.goal, self.path = {"x": x, "y": y}, []
        await self.set("planning")
        await asyncio.sleep(0.4)
        d = math.hypot(x - self.pose[0], y - self.pose[1])
        if NEED_MAP:
            known = (math.floor(x / CELL), math.floor(y / CELL)) in KNOWN
            print(f"goal ({x:.2f}, {y:.2f}) known={known} map_cells={len(KNOWN)}", flush=True)
            if not known:
                self.goal = None
                await self.set("failed", "goal outside map")
                return
        if d > 25:
            self.goal = None
            await self.set("failed", "no path")
            return
        if d < 0.3:
            await self.set("arrived")
            return
        self.path = straight_path(*self.pose, x, y)
        if self.take_control:
            await self.ws.send_str(json.dumps({"t": "take_control"}))
        await self.set("driving")
        if self.blocked_after is not None and self.blocked_after < self.arrive_s:
            await asyncio.sleep(self.blocked_after)
            await self.set("blocked", "obstacle on path")
            await asyncio.sleep(1.5)
            await self.set("driving")
            await asyncio.sleep(max(0.0, self.arrive_s - self.blocked_after - 1.5))
        elif MOVE and FAKE_DRIVE:
            if not await self.drive_to(x, y):
                return
        else:
            await asyncio.sleep(self.arrive_s)
        self.path = []
        await self.set("arrived")

    async def drive_to(self, x, y, tol=0.2, timeout=60.0) -> bool:
        """--move: P-control on the hub's pose (sim dog only). False if control went away (the goal ends idle)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            dx, dy = x - self.pose[0], y - self.pose[1]
            d = math.hypot(dx, dy)
            if d < tol:
                await self.ws.send_str(json.dumps({"t": "move", "vx": 0, "vy": 0, "wz": 0}))
                return True
            err = (math.atan2(dy, dx) - self.yaw + math.pi) % (2 * math.pi) - math.pi
            wz = max(-0.8, min(0.8, 1.5 * err))
            vx = 0.0 if abs(err) > 0.5 else min(0.45, 0.6 * d)
            await self.ws.send_str(json.dumps({"t": "move", "vx": vx, "vy": 0, "wz": wz}))
            await asyncio.sleep(0.1)
        await self.set("failed", "timeout")
        return False

    async def cancel(self, reason="cancelled"):
        if self.task and not self.task.done():
            self.task.cancel()
        self.goal, self.path = None, []
        await self.set("idle", reason)

    async def on_msg(self, m):
        t = m.get("t")
        if t == "state":
            p = m.get("pose") or {}
            self.pose = (float(p.get("x", 0)), float(p.get("y", 0)))
            self.yaw = float(p.get("yaw", 0.0))
            self.controller = m.get("controller")
        elif t == "goal":
            if self.task and not self.task.done():
                self.task.cancel()
            self.task = asyncio.create_task(self.run_goal(float(m["x"]), float(m["y"])))
        elif t == "cancel_goal":
            await self.cancel(m.get("reason") or "cancelled")
        elif t == "tele":
            vx, vy, wz = (float(m.get(k, 0)) for k in ("vx", "vy", "wz"))
            s = 0.5 if abs(vx) > 0.3 else 1.0
            await self.ws.send_str(json.dumps({"t": "tele_out", "seq": m.get("seq"), "vx": vx * s, "vy": vy * s,
                                               "wz": wz * s, "scale": s,
                                               "reason": "fake clamp" if s < 1 else None}))


async def amain(a):
    async with aiohttp.ClientSession() as s, s.ws_connect(a.hub, heartbeat=5) as ws:
        hello = {"t": "hello", "name": "DimOS", "role": "planner"}
        if os.environ.get("GO2DIMOS_CODE"):  # the hub's supervisor passes the pairing code here
            hello["code"] = os.environ["GO2DIMOS_CODE"]
        await ws.send_str(json.dumps(hello))
        fp = FakePlanner(ws, a.arrive_s, a.take_control, a.blocked_after)
        await fp.send_status()

        async def beat():
            while True:
                await asyncio.sleep(1.0)
                await fp.send_status()
        hb = asyncio.create_task(beat())
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    await fp.on_msg(json.loads(msg.data))
                elif msg.type == aiohttp.WSMsgType.BINARY and NEED_MAP:
                    note_frame(msg.data)
        finally:
            hb.cancel()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hub", default="ws://127.0.0.1:8790/ws")
    p.add_argument("--arrive-s", type=float, default=8.0)
    p.add_argument("--drive", action="store_true", help="report dry_run false (UI tests); still never moves")
    p.add_argument("--take-control", action="store_true", help="take control when driving (banner tests); never moves")
    p.add_argument("--blocked-after", type=float, default=None, help="report 'blocked' this many s into a drive")
    p.add_argument("--move", action="store_true", help="with --drive: drive the (sim) dog to the goal with moves")
    p.add_argument("--need-map", action="store_true", help="fail goals outside every received map/LiDAR frame")
    a = p.parse_args()
    global FAKE_DRIVE, NEED_MAP, MOVE
    FAKE_DRIVE, NEED_MAP, MOVE = a.drive, a.need_map, a.move
    asyncio.run(amain(a))


if __name__ == "__main__":
    main()
