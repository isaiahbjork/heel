"""Stuck recovery end to end on the sim dog: hub (--sim, in process, LiDAR brake ON) + go2dimos.sim_planner (same
HubLink + Recovery as DimOS's connection) + a pilot socket.

World: a 1.0 m hallway along x (walls to the grid edges, so there is no way around), dog at (0, 0) facing +x,
goal (5, 0). Run: .venv-cam/bin/python -m pytest -q go2dimos/tests/test_recovery_sim.py
"""
import asyncio
import json
import math
import time

import aiohttp
from aiohttp.test_utils import TestServer

from go2dimos import recovery as R
from go2dimos.recovery import RecoveryConfig
from go2dimos.sim_planner import SimPlanner
from go2hub.server import Hub
from go2hub.simlink import SimLink

WALLS = [{"x": 4.0, "y": 0.6, "w": 16.0, "h": 0.2, "height": 0.6},
         {"x": 4.0, "y": -0.6, "w": 16.0, "h": 0.2, "height": 0.6}]
GOAL = (5.0, 0.0)


async def until(cond, timeout, step=0.1):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(step)
    return bool(cond())


class Rig:
    async def start(self, boxes=(), drive=True, start=(0.0, 0.0, 0.0), cfg=None):
        self.hub = Hub(mode="sim", brake=True)
        self.hub.link = SimLink({"start": list(start), "boxes": WALLS + list(boxes)}, self.hub)
        self.srv = TestServer(self.hub.app())
        await self.srv.start_server()
        self.hub.start_loops()
        self.tasks = [asyncio.create_task(self.hub.link.run_forever())]
        base = str(self.srv.make_url("")).rstrip("/")
        # the planner's grid is the hallway only: with the outside on the map, A* would route through the unseen
        # wall ends (unknown is passable, as in DimOS) and around the block
        self.sp = SimPlanner(base, drive=drive, cfg=cfg or RecoveryConfig(), origin=(-4.0, -0.8), size_m=(16.0, 1.6))
        self.sp.start()
        self.session = aiohttp.ClientSession()
        self.ws = await self.session.ws_connect(base + "/ws")
        self.msgs = []
        self.tasks.append(asyncio.create_task(self._rx()))
        await self.ws.send_str(json.dumps({"t": "hello", "name": "iPhone", "role": "pilot"}))
        assert await until(lambda: self.hub.planner and self.sp.st and self.sp.st.get("pose"), 10)
        await asyncio.sleep(1.0)  # a few LiDAR frames into the planner's costmap
        return self

    async def _rx(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.msgs.append(json.loads(m.data))

    async def send(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    def dog(self):
        return self.hub.link.pose

    def el(self):
        return time.monotonic() - self.hub.link.t0

    def add_box(self, **b):
        b.setdefault("height", 0.6)
        b.setdefault("at_s", self.el())
        self.hub.link.boxes.append(b)

    def statuses(self):
        return [e[1] for e in self.sp.events]

    def rlog(self, prefix):
        return [kw for msg, kw in self.sp.recovery_log if msg.startswith(prefix)]

    def planner_moves_after(self, t):
        return [s for s in self.hub.link.sent if s[0] > t and s[1] == "Move" and any(s[2][k] for k in "xyz")]

    async def close(self):
        self.sp.stop()
        await self.ws.close()
        await self.session.close()
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await self.hub.stop_loops()
        await self.srv.close()


def run(coro):
    asyncio.run(coro)


def test_person_blob_clears_then_dog_passes():
    async def go():
        r = await Rig().start()
        try:
            await r.send(t="goal", x=GOAL[0], y=GOAL[1])
            assert await until(lambda: r.dog()[0] > 0.3, 15), r.sp.events
            # a person steps into the hallway 1.4 m ahead and walks off 3 s later
            x = r.dog()[0] + 1.4
            r.add_box(x=x, y=0.0, w=0.45, h=0.45, until_s=r.el() + 3.0)
            assert await until(lambda: r.rlog("recovery: start"), 10), r.sp.events
            assert await until(lambda: r.sp.status_s in ("arrived", "failed"), 40), r.sp.events
            assert r.sp.status_s == "arrived", (r.sp.events, r.sp.recovery_log)
            done = r.rlog("recovery: done")
            assert done and "waiting" in done[0]["result"], r.sp.recovery_log
            assert not r.rlog("recovery: rescan") and "rescan" not in str(r.sp.recovery_log)
            assert any(s == "blocked" for s in r.statuses())
            assert any("recovering: waiting" in (m.get("reason") or "") for m in r.msgs if m.get("t") == "dimos")
            assert r.hub.link.collided is False and r.hub.link.min_clear_m > 0.05, r.hub.link.min_clear_m
            assert math.hypot(r.dog()[0] - GOAL[0], r.dog()[1] - GOAL[1]) < 0.4
        finally:
            await r.close()
    run(go())


def test_permanent_block_rescans_backs_up_then_fails_clearly():
    async def go():
        r = await Rig().start()
        try:
            await r.send(t="goal", x=GOAL[0], y=GOAL[1])
            assert await until(lambda: r.dog()[0] > 0.3, 15), r.sp.events
            r.add_box(x=r.dog()[0] + 1.6, y=0.0, w=0.4, h=1.0)  # wall to wall
            assert await until(lambda: r.rlog("recovery: start"), 10), r.sp.events
            t0 = time.monotonic()
            start = r.rlog("recovery: start")[0]["pose"]
            assert await until(lambda: r.sp.status_s == "failed", 30), (r.sp.events, r.sp.recovery_log)
            took = time.monotonic() - t0
            reason = r.sp.reason
            assert reason.startswith("blocked at ("), reason
            assert "waiting for the way to clear (3/3)" in reason and "rescan: ok" in reason, reason
            assert "back-up: ok" in reason, reason
            ex = r.sp.extra
            assert ex["blocked_at"] and ex["need_m"] == round(0.45 * 1.1, 2) and ex["recovery"]["step"] == "failed"
            assert took < 22.0, took  # 20 s cap + the last replan
            # it backed up ~0.3 m and ended near its start heading; never touched anything
            x, y, yaw = r.dog()
            assert 0.2 < start[0] - x < 0.45, (start, r.dog())
            assert abs(wrap(yaw - start[2])) < math.radians(12), (start, r.dog())
            assert r.hub.link.collided is False and r.hub.link.min_clear_m > 0.05
            # the hub saw the failure with the reason, and released DimOS's control (R3)
            def last():
                return [m for m in r.msgs if m.get("t") == "dimos"][-1]
            assert await until(lambda: last()["status"] == "failed", 3), last()
            last = last()
            assert last["status"] == "failed" and last["reason"] == reason and last.get("blocked_at")
            assert await until(lambda: r.hub.safety.controller is None, 2)
        finally:
            await r.close()
    run(go())


def test_backup_refused_when_rear_blocked():
    async def go():
        # box 0.25 m behind the dog's tail, a wall-to-wall block ahead: no path from the start
        r = await Rig().start(boxes=[{"x": -0.75, "y": 0.0, "w": 0.3, "h": 1.0, "height": 0.6},
                                     {"x": 1.6, "y": 0.0, "w": 0.4, "h": 1.0, "height": 0.6}])
        try:
            x0 = r.dog()[0]
            await r.send(t="goal", x=GOAL[0], y=GOAL[1])
            assert await until(lambda: r.sp.status_s == "failed", 30), (r.sp.events, r.sp.recovery_log)
            reason = r.sp.reason
            assert "back-up: refused" in reason, reason
            assert min(p[1] for p in r.hub.link.trail[-400:]) > x0 - 0.05, "the dog reversed"
            assert r.hub.link.collided is False
        finally:
            await r.close()
    run(go())


def test_stick_touch_aborts_recovery_at_once():
    async def go():
        r = await Rig().start(boxes=[{"x": 1.6, "y": 0.0, "w": 0.4, "h": 1.0, "height": 0.6}])
        try:
            await r.send(t="goal", x=GOAL[0], y=GOAL[1])
            assert await until(lambda: r.rlog("recovery: rescan") or "rescan" in str(r.sp.extra), 20), \
                r.sp.recovery_log
            await r.send(t="move", vx=0.0, vy=0.0, wz=0.0)  # pilot touches a stick (zero move = takeover)
            t_touch = time.monotonic()
            assert await until(lambda: r.rlog("recovery: abort"), 2), r.sp.recovery_log
            assert r.sp.status_s == "idle" and r.sp.reason == "pilot", r.sp.events
            await asyncio.sleep(1.5)
            assert r.hub.safety.controller_name() == "iPhone"
            assert not r.planner_moves_after(t_touch + 0.35), r.planner_moves_after(t_touch)
            assert not r.rlog("recovery: failed")
        finally:
            await r.close()
    run(go())


def test_plan_mode_never_moves():
    async def go():
        r = await Rig().start(boxes=[{"x": 1.6, "y": 0.0, "w": 0.4, "h": 1.0, "height": 0.6}], drive=False,
                              cfg=RecoveryConfig(wait_s=0.5))
        try:
            p0 = list(r.dog())
            await r.send(t="goal", x=GOAL[0], y=GOAL[1])
            assert await until(lambda: r.sp.status_s == "failed", 20), r.sp.events
            assert "no rescan/back-up" in r.sp.reason, r.sp.reason
            assert not [s for s in r.hub.link.sent if s[1] == "Move"]
            assert math.dist(p0[:2], r.dog()[:2]) < 0.01
        finally:
            await r.close()
    run(go())


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def test_hub_brake_probe_is_read_only():
    async def go():
        r = await Rig().start(boxes=[{"x": -0.75, "y": 0.0, "w": 0.3, "h": 1.0, "height": 0.6}])
        try:
            before = dict(r.hub.brake.info.as_dict())
            res = await asyncio.to_thread(r.sp._probe.probe, -0.15, 0.0, 0.0, 1.0)
            assert res and res["ok"] and res["stop_back_m"] == 0.45 and res["fresh"], res
            # box 0.25 m behind the tail: the brake would not reverse (or the rear is still in the body's LiDAR
            # shadow: "unknown", which the recovery refuses as well)
            assert res["brake"]["dir"] in ("back", "unknown"), res
            assert res["out"][0] > -0.15 + 1e-6, res
            assert not R.rear_clear_hub(res, 0.3)[0]
            assert r.hub.brake.info.as_dict() == before
            assert not [s for s in r.hub.link.sent if s[1] == "Move"]  # nothing moved
            # pilots cannot probe (planner only); the hub ignores it
            await r.send(t="brake_probe", vx=-0.15, req=7)
            await asyncio.sleep(0.5)
            assert not [m for m in r.msgs if m.get("t") == "brake_probe_result"]
        finally:
            await r.close()
    run(go())
