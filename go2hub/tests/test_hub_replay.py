"""Hub against the replay fake dog: two WS clients, state + LiDAR, safety
through the wire (lease, e-stop, handoff, link loss)."""
import asyncio
import json

import aiohttp
import pytest
from aiohttp.test_utils import TestServer

from go2hub import fakecap, lidar
from go2hub.link import ReplayLink
from go2hub.server import Hub


@pytest.fixture(scope="module")
def cap(tmp_path_factory):
    return str(fakecap.write(tmp_path_factory.mktemp("cap") / "fake.cap", seconds=4))


async def _start(cap):
    hub = Hub(mode="replay", brake=False)
    link = ReplayLink(cap, hub)
    hub.link = link
    srv = TestServer(hub.app())
    await srv.start_server()
    hub.start_loops()
    task = asyncio.create_task(link.run_forever())
    return hub, link, srv, task


async def _stop(hub, srv, task):
    task.cancel()
    await hub.stop_loops()
    await srv.close()


async def _collect(ws, seconds):
    states, frames = [], []
    end = asyncio.get_running_loop().time() + seconds
    while (left := end - asyncio.get_running_loop().time()) > 0:
        try:
            m = await ws.receive(timeout=left)
        except asyncio.TimeoutError:
            break
        if m.type == aiohttp.WSMsgType.TEXT:
            states.append(json.loads(m.data))
        elif m.type == aiohttp.WSMsgType.BINARY:
            frames.append(lidar.unpack_frame(m.data))
    return states, frames


def run(coro):
    return asyncio.run(coro)


def test_two_clients_state_lidar_video(cap):
    async def go():
        hub, link, srv, task = await _start(cap)
        try:
            async with aiohttp.ClientSession() as http:
                a = await http.ws_connect(srv.make_url("/ws"))
                b = await http.ws_connect(srv.make_url("/ws"))
                (sa, fa), (sb, fb) = await asyncio.gather(_collect(a, 2.0), _collect(b, 2.0))
                for states, frames in ((sa, fa), (sb, fb)):
                    assert 15 <= len(states) <= 25  # 10 Hz
                    assert 6 <= len(frames) <= 12  # ~5 Hz
                    s = states[-1]
                    assert s["t"] == "state" and s["link"] is True and s["battery_pct"] == 80
                    assert set(s) >= {"pose", "vel", "mode", "body_height", "battery_pct", "link", "controller", "estop", "ts"}
                    assert set(s["pose"]) == {"x", "y", "z", "yaw"} and set(s["vel"]) == {"vx", "vy", "wz"}
                    ts, pts = frames[-1]
                    assert 0 < len(pts) <= lidar.MAX_POINTS and pts.shape[1] == 3
                h = await (await http.get(srv.make_url("/health"))).json()
                assert h["clients"] == 2 and h["link"] is True and h["fps_video"] > 10
                snap = await http.get(srv.make_url("/snapshot.jpg"))
                assert snap.status == 200 and (await snap.read())[:2] == b"\xff\xd8"
                r = await http.get(srv.make_url("/video.mjpeg"))
                chunk = await r.content.read(2000)
                assert b"--go2frame" in chunk and b"image/jpeg" in chunk
                r.close()
                await a.close()
                await b.close()
        finally:
            await _stop(hub, srv, task)
    run(go())


def test_wire_safety(cap):
    async def go():
        hub, link, srv, task = await _start(cap)
        try:
            async with aiohttp.ClientSession() as http:
                phone = await http.ws_connect(srv.make_url("/ws"))
                dimos = await http.ws_connect(srv.make_url("/ws"))
                await phone.send_json({"t": "hello", "name": "phone", "role": "pilot"})
                await dimos.send_json({"t": "hello", "name": "dimos", "role": "viewer"})
                await asyncio.sleep(0.3)
                link.sent.clear()

                # dimos takes free control and moves; lease expiry stops it
                await dimos.send_json({"t": "take_control"})
                await dimos.send_json({"t": "move", "vx": 2, "vy": 0, "wz": 0})
                await asyncio.sleep(0.5)
                names = [n for _, n, _ in link.sent]
                assert names[-1] == "StopMove" and set(names[:-1]) == {"Move"}  # Move re-sent at 20 Hz under the lease
                assert link.sent[0][2]["x"] == 0.5
                gap = link.sent[-1][0] - link.sent[0][0]
                assert 0.28 <= gap <= 0.40, gap

                # phone takes control from dimos; dimos moves are ignored
                await phone.send_json({"t": "take_control"})
                await asyncio.sleep(0.1)
                assert hub.safety.controller_name() == "phone"
                link.sent.clear()
                await dimos.send_json({"t": "move", "vx": 0.1, "vy": 0, "wz": 0})
                await asyncio.sleep(0.1)
                assert link.sent == []

                # e-stop from dimos latches; phone (controller) clears it
                await dimos.send_json({"t": "estop"})
                await asyncio.sleep(0.1)
                assert [n for _, n, _ in link.sent] == ["StopMove", "Damp"]
                st, _ = await _collect(phone, 0.3)
                assert st[-1]["estop"] is True and st[-1]["controller"] == "phone"
                await phone.send_json({"t": "move", "vx": 0.1, "vy": 0, "wz": 0})
                await dimos.send_json({"t": "clear_estop"})
                await asyncio.sleep(0.1)
                assert hub.safety.estop and [n for _, n, _ in link.sent][-1] == "Damp"
                await phone.send_json({"t": "clear_estop"})
                await asyncio.sleep(0.1)
                assert not hub.safety.estop

                # link loss mid-move: motion stops, moves refused, link false in state
                await phone.send_json({"t": "move", "vx": 0.1, "vy": 0, "wz": 0})
                await asyncio.sleep(0.05)
                assert hub.safety.moving
                link.set_drop(True)
                await asyncio.sleep(0.1)
                assert not hub.safety.moving
                link.sent.clear()
                await phone.send_json({"t": "move", "vx": 0.1, "vy": 0, "wz": 0})
                st, _ = await _collect(phone, 0.3)
                assert st[-1]["link"] is False and link.sent == []
                link.set_drop(False)
                await asyncio.sleep(0.3)
                assert [n for _, n, _ in link.sent][:1] == ["StopMove"]

                # controller disconnect frees control
                await phone.close()
                await asyncio.sleep(0.1)
                assert hub.safety.controller is None
                await dimos.close()
        finally:
            await _stop(hub, srv, task)
    run(go())


def test_state_staleness_is_link_loss(cap):
    async def go():
        hub, link, srv, task = await _start(cap)
        try:
            await asyncio.sleep(0.3)
            assert hub.link_ok()
            hub.sport_t -= 2.0  # as if no sportmodestate for 2 s
            assert not hub.link_ok()
        finally:
            await _stop(hub, srv, task)
    run(go())
