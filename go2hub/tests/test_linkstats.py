"""dog_link block, ping/pong, RSSI search."""
import asyncio
import json
import time

import aiohttp
from aiohttp.test_utils import TestServer

from go2hub import fakecap
from go2hub.link import LinkStats, ReplayLink, find_rssi
from go2hub.server import Hub


def test_rtp_loss_window():
    s = LinkStats()
    s.rtp(0, 100)
    assert s.loss_pct is None  # needs two samples
    s.rtp(5, 195)
    assert s.loss_pct == 5.0
    s.rtp(5, 295)
    assert s.loss_pct == 0.0


def test_heartbeat_rtt():
    s = LinkStats()
    s.hb_answer()
    assert s.rtt_ms is None  # answer without a send
    s.hb_sent()
    time.sleep(0.02)
    s.hb_answer()
    assert 15 <= s.rtt_ms < 200


def test_find_rssi():
    assert find_rssi({"a": {"wifi_rssi": -61}}) == -61.0
    assert find_rssi(json.dumps({"x": [{"RSSI": -70}]})) == -70.0
    assert find_rssi({"volume": 5, "brightness": 2}) is None
    assert find_rssi({"rssi": True}) is None


def test_state_dog_link_and_ping(tmp_path):
    cap = str(fakecap.write(tmp_path / "f.cap", seconds=3))

    async def go():
        hub = Hub(mode="replay")
        link = ReplayLink(cap, hub)
        hub.link = link
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(link.run_forever())
        try:
            async with aiohttp.ClientSession() as http:
                ws = await http.ws_connect(srv.make_url("/ws"))
                await ws.send_json({"t": "ping", "id": 42})
                got_pong, state = False, None
                end = time.monotonic() + 2.5
                while time.monotonic() < end:
                    m = await ws.receive(timeout=1)
                    if m.type != aiohttp.WSMsgType.TEXT:
                        continue
                    j = json.loads(m.data)
                    if j["t"] == "pong":
                        assert j == {"t": "pong", "id": 42}
                        got_pong = True
                    elif j["t"] == "state":
                        state = j
                assert got_pong
                assert set(state["dog_link"]) >= {"rtt_ms", "loss_pct", "video_fps", "rssi_dbm"}
                assert state["dog_link"]["video_fps"] > 10
                await ws.close()
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()

    asyncio.run(go())
