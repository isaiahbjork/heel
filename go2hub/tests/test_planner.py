"""DimOS planner relay (PROTOCOL.md "DimOS planner"): role, goal/cancel relay, hand-off, dimos rebroadcast + state
summary, tele/tele_out with the brake fallback, lidar "full". Replay fake dog, real WS."""
import asyncio
import json

import aiohttp
import numpy as np
import pytest
from aiohttp.test_utils import TestServer

from go2hub import fakecap, lidar
from go2hub.link import ReplayLink
from go2hub.server import Hub, guard_ok


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


class Rec:
    """A WS client that keeps everything it receives."""

    def __init__(self, ws):
        self.ws, self.msgs, self.frames = ws, [], []
        self.task = asyncio.create_task(self._rx())

    async def _rx(self):
        async for m in self.ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.msgs.append(json.loads(m.data))
            elif m.type == aiohttp.WSMsgType.BINARY:
                self.frames.append(lidar.unpack_frame(m.data))

    async def send(self, **kw):
        await self.ws.send_str(json.dumps(kw))

    def of(self, t):
        return [m for m in self.msgs if m.get("t") == t]

    def last_state(self):
        s = self.of("state")
        return s[-1] if s else None


async def _hub(cap, pair_code=None):
    hub = Hub(mode="replay", brake=False, pair_code=pair_code)
    hub.link = ReplayLink(cap, hub)
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    task = asyncio.create_task(hub.link.run_forever())
    return hub, srv, task


async def _close(hub, srv, task, *clients):
    for c in clients:
        await c.ws.close()
    task.cancel()
    await hub.stop_loops()
    await srv.close()


async def _connect(http, srv, name, role, **extra):
    ws = await http.ws_connect(srv.make_url("/ws"))
    r = Rec(ws)
    await r.send(t="hello", name=name, role=role, **extra)
    return r


def test_planner_role_goal_relay_status_and_cancel(cap):
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner", lidar="full")
            second = await _connect(http, srv, "DimOS2", "planner")
            phone = await _connect(http, srv, "phone", "pilot")
            await asyncio.sleep(0.3)
            assert dimos.of("hello_ack")[0]["role"] == "planner"
            assert second.of("hello_ack")[0]["role"] == "viewer"  # one planner only
            assert hub.ws_clients[hub.planner].lidar_full
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=True, guard=False)
            await phone.send(t="take_control")
            await asyncio.sleep(0.3)
            assert phone.of("dimos")[-1]["status"] == "idle"
            assert phone.last_state()["dimos"] == {"running": True, "status": "idle", "dry_run": True,
                                                   "guard": False}
            await phone.send(t="goal", x=1.5, y=-0.5)
            await second.send(t="goal", x=9, y=9)  # viewer, not controller: dropped
            await asyncio.sleep(0.2)
            goals = dimos.of("goal")
            assert len(goals) == 1 and (goals[0]["x"], goals[0]["y"], goals[0]["from"]) == (1.5, -0.5, "phone")
            await dimos.send(t="dimos", status="driving", goal={"x": 1.5, "y": -0.5}, path=[[0, 0], [1.5, -0.5]],
                             dry_run=True, guard=False)
            await asyncio.sleep(0.2)
            assert phone.of("dimos")[-1]["path"] == [[0, 0], [1.5, -0.5]]
            await second.send(t="cancel_goal")  # any client may cancel
            await asyncio.sleep(0.2)
            assert dimos.of("cancel_goal")[-1]["from"] == "DimOS2"
            # a late joiner gets the latest dimos message after hello_ack
            late = await _connect(http, srv, "cockpit", "viewer")
            await asyncio.sleep(0.2)
            assert [m["t"] for m in late.msgs if m["t"] != "state"][:2] == ["hello_ack", "dimos"]
            await dimos.ws.close()
            await asyncio.sleep(0.3)
            assert phone.of("dimos")[-1]["status"] == "offline"
            assert phone.last_state()["dimos"] is None
            await _close(hub, srv, task, second, phone, late)
    asyncio.run(go())


def test_goal_hands_control_to_dimos_and_pilot_takes_back(cap):
    """Control rules v2: R2 goal -> DimOS in one step, R4 planner never takes control itself, R1 stick takes it back."""
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner")
            phone = await _connect(http, srv, "phone", "pilot")
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=False, guard=False)
            await phone.send(t="take_control")
            await asyncio.sleep(0.2)
            await dimos.send(t="take_control")  # R4: refused, always
            await asyncio.sleep(0.2)
            assert phone.last_state()["controller"] == "phone"
            n0 = len(dimos.of("state"))
            await phone.send(t="goal", x=1.0, y=0.0)
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] == "DimOS"  # no round trip
            i = next(k for k, m in enumerate(dimos.msgs) if m.get("t") == "goal")
            before = [m for m in dimos.msgs[:i] if m.get("t") == "state"]
            assert len(before) > n0 and before[-1]["controller"] == "DimOS"  # DimOS sees it before the goal
            await dimos.send(t="action", name="stand")  # planner gets no actions
            await phone.send(t="move", vx=0.2, vy=0, wz=0)  # the stick takes control back
            await asyncio.sleep(0.25)
            assert phone.last_state()["controller"] == "phone"
            assert dimos.of("cancel_goal")[-1]["reason"] == "pilot"
            assert not any("stand" in e for e in hub.safety.events)
            await _close(hub, srv, task, dimos, phone)
    asyncio.run(go())


def test_live_sequence_no_flapping_and_none_after_arrive(cap):
    """Live-test sequence: goal, arrive, stick, goal again. Control goes phone -> DimOS -> none -> phone, never
    flaps, and the stick works after DimOS arrives with no Take control."""
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner")
            phone = await _connect(http, srv, "phone", "pilot")
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=False, guard=False)
            await asyncio.sleep(0.2)
            seen = []
            for k in range(2):
                await phone.send(t="goal", x=1.0 + k, y=0.0)  # controller none: a pilot's goal
                await asyncio.sleep(0.05)
                seen.append(hub.health()["controller"])
                await dimos.send(t="dimos", status="planning", goal={"x": 1, "y": 0}, path=[], dry_run=False)
                await dimos.send(t="dimos", status="driving", goal={"x": 1, "y": 0}, path=[[0, 0], [1, 0]],
                                 dry_run=False)
                await dimos.send(t="move", vx=0.3, vy=0, wz=0)
                await asyncio.sleep(0.1)
                assert hub.safety.moving
                await phone.send(t="goal", x=1.5 + k, y=0.0)  # a new goal while DimOS drives: no take_control
                await asyncio.sleep(0.05)
                seen.append(hub.health()["controller"])
                await dimos.send(t="dimos", status="arrived", goal=None, path=[], dry_run=False)
                await asyncio.sleep(0.1)
                seen.append(hub.health()["controller"])
            assert seen == ["DimOS", "DimOS", None, "DimOS", "DimOS", None]
            assert not [m for m in dimos.of("cancel_goal") if m.get("reason") == "pilot"]  # no flapping
            await phone.send(t="move", vx=0.2, vy=0, wz=0)  # stick after arrive: takes the free control
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] == "phone" and hub.safety.moving
            await _close(hub, srv, task, dimos, phone)
    asyncio.run(go())


def test_cancel_stop_and_idle_fallback_release_dimos(cap):
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner")
            phone = await _connect(http, srv, "phone", "pilot")
            mac = await _connect(http, srv, "mac", "viewer")
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=False, guard=False)
            await asyncio.sleep(0.2)
            await phone.send(t="goal", x=1.0, y=0.0)
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] == "DimOS"
            await mac.send(t="cancel_goal")  # any client cancels; control -> none
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] is None
            await phone.send(t="goal", x=1.0, y=0.0)
            await asyncio.sleep(0.1)
            await mac.send(t="stop")
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] is None and hub.safety.stopped
            await phone.send(t="take_control")
            await phone.send(t="clear_estop")
            await phone.send(t="release_control")
            await asyncio.sleep(0.1)
            await phone.send(t="goal", x=1.0, y=0.0)  # DimOS never says planning: released after 3 s
            await asyncio.sleep(0.2)
            assert hub.health()["controller"] == "DimOS"
            await asyncio.sleep(3.2)
            assert hub.health()["controller"] is None
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=True, guard=False)
            await asyncio.sleep(0.1)
            await phone.send(t="goal", x=1.0, y=0.0)  # a dry-run planner never gets control
            await asyncio.sleep(0.1)
            assert hub.health()["controller"] is None and dimos.of("goal")[-1]["x"] == 1.0
            await _close(hub, srv, task, dimos, phone, mac)
    asyncio.run(go())


def test_tele_guard_round_trip_and_fallback(cap):
    async def go():
        hub, srv, task = await _hub(cap)
        sent = []
        orig = hub.safety.move
        hub.safety.move = lambda cid, vx, vy, wz: (sent.append((vx, vy, wz)), orig(cid, vx, vy, wz))[1]
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner")
            phone = await _connect(http, srv, "phone", "pilot")
            await phone.send(t="take_control")
            await dimos.send(t="dimos", status="idle", goal=None, path=[], dry_run=True, guard=True)
            await asyncio.sleep(0.2)
            await phone.send(t="move", vx=0.4, vy=0.0, wz=0.2)
            await asyncio.sleep(0.05)
            tele = dimos.of("tele")[-1]
            assert (tele["vx"], tele["wz"]) == (0.4, 0.2)
            await dimos.send(t="tele_out", seq=tele["seq"], vx=0.1, vy=0.0, wz=0.05, scale=0.25, reason="wall")
            await asyncio.sleep(0.1)
            assert sent[-1] == (0.1, 0.0, 0.2)  # pilot turn passes the guard (12-11)
            assert phone.last_state()["guard_src"] == "dimos"
            # an answer that grows the move is refused: the original (capped) move goes out under the brake
            await phone.send(t="move", vx=0.2, vy=0.0, wz=0.0)
            await asyncio.sleep(0.05)
            seq = dimos.of("tele")[-1]["seq"]
            await dimos.send(t="tele_out", seq=seq, vx=0.5, vy=0.0, wz=0.0, scale=1, reason=None)
            await asyncio.sleep(0.1)
            assert sent[-1] == (0.2, 0.0, 0.0)
            # no answer: the move goes out after 100 ms (brake route)
            n = len(sent)
            await phone.send(t="move", vx=0.3, vy=0.0, wz=0.0)
            await asyncio.sleep(0.05)
            assert len(sent) == n
            await asyncio.sleep(0.1)
            assert sent[-1] == (0.3, 0.0, 0.0)
            await asyncio.sleep(0.15)
            assert phone.last_state()["guard_src"] == "brake"
            await _close(hub, srv, task, dimos, phone)
    asyncio.run(go())


def test_planner_needs_code_when_pairing_on(cap):
    async def go():
        hub, srv, task = await _hub(cap, pair_code="123456")
        async with aiohttp.ClientSession() as http:
            bad = await _connect(http, srv, "DimOS", "planner", code="000000")
            await asyncio.sleep(0.2)
            assert bad.of("hello_ack")[0]["role"] == "viewer" and hub.planner is None
            await bad.ws.close()
            good = await _connect(http, srv, "DimOS", "planner", code="123456")
            await asyncio.sleep(0.2)
            assert good.of("hello_ack")[0]["role"] == "planner"
            await good.send(t="take_control")
            await asyncio.sleep(0.25)
            assert good.last_state()["controller"] is None  # R4: no control without a goal, even when free
            await _close(hub, srv, task, good)
    asyncio.run(go())


def test_guard_ok_and_full_frames():
    assert guard_ok((0.4, 0.0, -0.2), (0.1, 0.0, -0.05))
    assert not guard_ok((0.4, 0.0, 0.0), (0.5, 0.0, 0.0))
    assert not guard_ok((0.4, 0.0, 0.0), (-0.1, 0.0, 0.0))
    assert not guard_ok((0.4, 0.0, 0.0), (None, 0.0, 0.0))
    pts = np.zeros((lidar.MAX_POINTS + 10, 3), np.float32)
    assert lidar.unpack_frame(lidar.pack_frame(pts, 1.0))[1].shape[0] == lidar.MAX_POINTS
    assert lidar.unpack_frame(lidar.pack_frame(pts, 1.0, None))[1].shape[0] == lidar.MAX_POINTS + 10
