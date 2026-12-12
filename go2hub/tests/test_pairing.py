"""Pairing: a pilot hello needs the code when the hub has one; viewers need
none; only paired pilots hold control; wrong codes lock pairing."""
import asyncio
import json
import os
import stat

import aiohttp
from aiohttp.test_utils import TestServer

from go2hub import fakecap, pairing
from go2hub.config import Caps
from go2hub.link import ReplayLink
from go2hub.safety import PAIR_FAIL_MAX, PAIR_LOCK_S, Safety
from go2hub.server import Hub


class Clock:
    t = 100.0

    def __call__(self):
        return self.t


def make(code="123456"):
    sent, clk = [], Clock()
    s = Safety(lambda n, p: sent.append((n, p)), clk, Caps(), pair_code=code)
    s.set_link(True)
    sent.clear()
    return s, sent, clk


def test_pilot_needs_code():
    s, sent, _ = make()
    s.connect("a")
    assert s.hello("a", "phone", "pilot") == {"role": "viewer", "code_ok": False, "code_required": True}
    assert not s.take_control("a")  # unpaired: no control, even when free
    assert not s.move("a", 0.1, 0, 0)
    assert s.hello("a", "phone", "pilot", "123456") == {"role": "pilot", "code_ok": True, "code_required": True}
    assert s.take_control("a") and s.move("a", 0.1, 0, 0)


def test_viewer_needs_no_code_but_cannot_drive():
    s, _, _ = make()
    s.connect("v")
    assert s.hello("v", "dbg", "viewer")["role"] == "viewer"
    assert not s.take_control("v")
    s.do_estop("v")  # e-stop stays open to everyone
    assert s.estop


def test_wrong_code_types_rejected():
    s, _, _ = make()
    s.connect("a")
    for bad in (123456, None, "", "12345", "1234567", "abcdef"):
        assert s.hello("a", "x", "pilot", bad)["code_ok"] is False


def test_lockout_after_repeated_wrong_codes():
    s, _, clk = make()
    s.connect("a")
    for _ in range(PAIR_FAIL_MAX):
        s.hello("a", "x", "pilot", "000000")
    assert s.hello("a", "x", "pilot", "123456")["code_ok"] is False  # locked, right code refused
    clk.t += PAIR_LOCK_S + 0.1
    assert s.hello("a", "x", "pilot", "123456")["code_ok"] is True


def test_rehello_without_code_drops_control():
    s, sent, _ = make()
    s.connect("a")
    s.hello("a", "p", "pilot", "123456")
    s.take_control("a")
    s.move("a", 0.1, 0, 0)
    s.hello("a", "p", "pilot", "999999")
    assert s.controller is None and [n for n, _ in sent][-2:] == ["StopMove", "ApiControl"] and sent[-1][1] == {"on": False}


def test_no_code_hub_keeps_old_rules():
    s, _, _ = make(code=None)
    s.connect("a")
    assert s.hello("a", "p", "pilot") == {"role": "pilot", "code_ok": None, "code_required": False}
    s.connect("v")
    s.hello("v", "d", "viewer")
    assert s.take_control("v")  # free control to anyone without pairing


def test_code_file(tmp_path):
    p = tmp_path / "code"
    c = pairing.load_or_create(p)
    assert len(c) == 6 and c.isdigit()
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert pairing.load_or_create(p) == c  # reused across restarts
    p.write_text("junk")
    c2 = pairing.load_or_create(p)
    assert len(c2) == 6 and c2.isdigit()


def test_wire_hello_ack(tmp_path):
    cap = str(fakecap.write(tmp_path / "f.cap", seconds=2))

    async def go():
        hub = Hub(mode="replay", pair_code="654321")
        link = ReplayLink(cap, hub)
        hub.link = link
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(link.run_forever())

        async def ack(ws):
            while True:
                m = await ws.receive(timeout=2)
                if m.type == aiohttp.WSMsgType.TEXT and json.loads(m.data)["t"] == "hello_ack":
                    return json.loads(m.data)

        try:
            async with aiohttp.ClientSession() as http:
                bad = await http.ws_connect(srv.make_url("/ws"))
                good = await http.ws_connect(srv.make_url("/ws"))
                await bad.send_json({"t": "hello", "name": "x", "role": "pilot", "code": "111111"})
                await good.send_json({"t": "hello", "name": "phone", "role": "pilot", "code": "654321"})
                assert (await ack(bad)) == {"t": "hello_ack", "role": "viewer", "code_ok": False, "code_required": True}
                assert (await ack(good))["role"] == "pilot"
                await asyncio.sleep(0.3)
                link.sent.clear()
                await bad.send_json({"t": "take_control"})
                await bad.send_json({"t": "move", "vx": 0.2, "vy": 0, "wz": 0})
                await asyncio.sleep(0.1)
                assert hub.safety.controller is None and link.sent == []
                await good.send_json({"t": "take_control"})
                await good.send_json({"t": "move", "vx": 0.2, "vy": 0, "wz": 0})
                await asyncio.sleep(0.1)
                assert hub.safety.controller_name() == "phone" and link.sent[0][1] == "Move"
                h = await (await http.get(srv.make_url("/health"))).json()
                assert h["code_required"] is True
                await bad.close()
                await good.close()
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()

    asyncio.run(go())
